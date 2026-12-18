"""FastAPI HTTP server for whisper-speaker-id integration with Obsidian plugin."""

from __future__ import annotations

import tempfile
import threading
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .analyze import analyze_whisper_file
from .audio import clear_clip_cache, clip_cache_path, get_duration, save_segment
from .cache import load_cache, save_cache
from .config import load_config
from .samples import delete_speaker_samples, extract_speaker_samples, file_sha256, load_reference_embeddings, migrate_whisper_refs
from .whisper_file import best_segment_for_playback, extract_audio, load_whisper_file, update_whisper_file

app = FastAPI(
    title="whisper-speaker-id",
    description="Voice speaker identification service for Obsidian plugin integration",
)

# ---------------------------------------------------------------------------
# Shared server state — loaded once at startup, refreshed after sample saves
# ---------------------------------------------------------------------------

_state: dict[str, Any] = {
    "inference": None,
    "cache": None,
    "reference_embeddings": {},
    "samples_dir": None,
    "auto_threshold": 0.75,
    "confirm_threshold": 0.50,
}

# Lock serialises ML operations (pyannote inference is not thread-safe)
_ml_lock = threading.Lock()
_initialized = False


def init_server(cfg=None) -> None:
    """Load model, cache, and reference embeddings. Called at startup (or in tests)."""
    global _initialized

    if cfg is None:
        cfg = load_config()

    from .embeddings import load_model

    _state["inference"] = load_model(cfg.huggingface_token)
    _state["cache"] = load_cache()
    _state["samples_dir"] = cfg.samples_dir
    _state["auto_threshold"] = cfg.thresholds.auto_assign
    _state["confirm_threshold"] = cfg.thresholds.confirm

    # Clear stale playback clips from a previous daemon run
    clear_clip_cache()

    # Migrate any pending reference files in the drop zone
    migrate_whisper_refs(cfg.drop_zone, cfg.samples_dir)

    with _ml_lock:
        _state["reference_embeddings"] = load_reference_embeddings(
            cfg.samples_dir, _state["inference"], _state["cache"]
        )
        save_cache(_state["cache"])

    _initialized = True


@app.on_event("startup")
async def startup_event() -> None:
    # Start init in a background thread so uvicorn binds the port immediately.
    # /health reports model_loaded: false until the thread completes.
    t = threading.Thread(target=init_server, daemon=True)
    t.start()


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    whisper_path: str


class SpeakerResult(BaseModel):
    speaker_uuid: str
    display_name: str
    best_match: Optional[str]
    score: float
    action: str  # "auto" | "confirm" | "skip"


class AnalyzeResponse(BaseModel):
    speakers: list[SpeakerResult]
    known_speakers: list[str]


class ApplyRequest(BaseModel):
    whisper_path: str
    name_map: dict[str, str]  # {speaker_uuid: real_name}


class ApplyResponse(BaseModel):
    updated: int


class SampleAssignment(BaseModel):
    speaker_id: str
    name: str


class SaveSamplesRequest(BaseModel):
    whisper_path: str
    assignments: list[SampleAssignment]


class SaveSamplesResponse(BaseModel):
    saved: dict[str, int]  # {speaker_name: count_saved}


class ExtractClipRequest(BaseModel):
    whisper_path: str
    speaker_id: str


class ExtractClipResponse(BaseModel):
    clip_path: str


class DeleteSpeakerResponse(BaseModel):
    deleted: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _initialized}


@app.get("/speakers")
def list_speakers() -> dict:
    return {"speakers": sorted(_state["reference_embeddings"].keys())}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    if not _initialized:
        raise HTTPException(503, "Service not yet initialized — model still loading")

    input_path = Path(req.whisper_path)
    if not input_path.exists():
        raise HTTPException(404, f"File not found: {req.whisper_path}")

    with _ml_lock:
        matches, display_names, _ = analyze_whisper_file(
            input_path=input_path,
            inference=_state["inference"],
            cache=_state["cache"],
            reference_embeddings=_state["reference_embeddings"],
            auto_threshold=_state["auto_threshold"],
            confirm_threshold=_state["confirm_threshold"],
        )

    speakers = [
        SpeakerResult(
            speaker_uuid=r.unknown_speaker_id,
            display_name=r.unknown_display_name,
            best_match=r.best_name,
            score=round(r.score, 4),
            action=r.action,
        )
        for r in matches
    ]

    return AnalyzeResponse(
        speakers=speakers,
        known_speakers=sorted(_state["reference_embeddings"].keys()),
    )


@app.post("/apply", response_model=ApplyResponse)
def apply_names(req: ApplyRequest) -> ApplyResponse:
    input_path = Path(req.whisper_path)
    if not input_path.exists():
        raise HTTPException(404, f"File not found: {req.whisper_path}")
    if not req.name_map:
        return ApplyResponse(updated=0)

    update_whisper_file(input_path, req.name_map)
    return ApplyResponse(updated=len(req.name_map))


@app.post("/save-samples", response_model=SaveSamplesResponse)
def save_samples(req: SaveSamplesRequest) -> SaveSamplesResponse:
    if not _initialized:
        raise HTTPException(503, "Service not yet initialized — model still loading")

    input_path = Path(req.whisper_path)
    if not input_path.exists():
        raise HTTPException(404, f"File not found: {req.whisper_path}")

    wfile = load_whisper_file(input_path)
    if not wfile.audio_name:
        raise HTTPException(400, "No audio entry in .whisper file")

    seg_by_speaker = defaultdict(list)
    for seg in wfile.segments:
        if seg.speaker_id:
            seg_by_speaker[seg.speaker_id].append(seg)

    result: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = extract_audio(input_path, wfile.audio_name, Path(tmpdir))
        for assignment in req.assignments:
            segs = seg_by_speaker.get(assignment.speaker_id, [])
            saved = extract_speaker_samples(
                assignment.name, segs, audio_path, _state["samples_dir"]
            )
            result[assignment.name] = len(saved)

    # Refresh reference embeddings so new speakers are immediately available
    with _ml_lock:
        _state["reference_embeddings"] = load_reference_embeddings(
            _state["samples_dir"], _state["inference"], _state["cache"]
        )
        save_cache(_state["cache"])

    return SaveSamplesResponse(saved=result)


@app.post("/extract-clip", response_model=ExtractClipResponse)
def extract_clip(req: ExtractClipRequest) -> ExtractClipResponse:
    """
    Extract (and cache) a single representative audio clip for a speaker —
    their longest segment — for playback in the Obsidian plugin's speaker
    attribution modal. Lazy: only runs ffmpeg on cache miss.
    """
    input_path = Path(req.whisper_path)
    if not input_path.exists():
        raise HTTPException(404, f"File not found: {req.whisper_path}")

    wfile = load_whisper_file(input_path)
    if not wfile.audio_name:
        raise HTTPException(400, "No audio entry in .whisper file")

    if not any(s.speaker_id == req.speaker_id for s in wfile.segments):
        raise HTTPException(404, f"No segments found for speaker: {req.speaker_id}")

    dest = clip_cache_path(file_sha256(input_path), req.speaker_id)
    if not dest.exists():
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = extract_audio(input_path, wfile.audio_name, Path(tmpdir))
            duration = get_duration(audio_path)

            # Bound segment selection to the audio's real duration — some
            # .whisper files have ambiguous timestamp units that can produce
            # a "longest" segment whose start is actually past the end of
            # the audio (see whisper_file.best_segment_for_playback).
            segment = best_segment_for_playback(wfile.segments, req.speaker_id, duration)
            if segment is None:
                raise HTTPException(
                    404, f"No valid in-bounds segment for speaker: {req.speaker_id}"
                )

            save_segment(audio_path, segment.start, min(segment.end, duration), dest)

    return ExtractClipResponse(clip_path=str(dest))


@app.delete("/speakers/{name}", response_model=DeleteSpeakerResponse)
def delete_speaker(name: str) -> DeleteSpeakerResponse:
    """
    Permanently forget a misidentified (or otherwise unwanted) speaker —
    deletes all of their stored voice samples from the reference library and
    refreshes in-memory embeddings so the daemon stops matching against them
    immediately. 404 if the speaker had no stored samples.
    """
    try:
        deleted = delete_speaker_samples(name, _state["samples_dir"])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(503, "Service not yet initialized — model still loading") from exc

    if deleted == 0:
        raise HTTPException(404, f"No stored samples found for speaker: {name}")

    with _ml_lock:
        _state["reference_embeddings"] = load_reference_embeddings(
            _state["samples_dir"], _state["inference"], _state["cache"]
        )
        save_cache(_state["cache"])

    return DeleteSpeakerResponse(deleted=deleted)
