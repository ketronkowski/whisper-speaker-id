"""Pure speaker analysis — no interactive prompts, no file writes."""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .audio import MIN_SEGMENT_DURATION, extract_segment
from .cache import get_cached_segment, save_cache, set_cached_segment
from .matcher import MatchResult, match_speakers
from .whisper_file import Segment, extract_audio, is_generic_name, load_whisper_file


def analyze_whisper_file(
    input_path: Path,
    inference,
    cache: dict,
    reference_embeddings: dict[str, np.ndarray],
    auto_threshold: float = 0.75,
    confirm_threshold: float = 0.50,
    on_progress: Optional[Callable[[str], None]] = None,
) -> tuple[list[MatchResult], dict[str, str], dict[str, list[Segment]]]:
    """
    Analyze speakers in a .whisper file using voice embeddings.

    Returns a 3-tuple:
        matches:        list[MatchResult] sorted by score descending
        display_names:  {speaker_uuid: display_name} for ALL speakers in the file
        seg_by_speaker: {speaker_uuid: [Segment, ...]} for ALL speakers
                        (timestamps only — re-open audio separately for sample extraction)

    Raises ValueError if the file has no audio entry.
    The embedding cache is saved to disk before returning.
    """
    def _progress(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    target_wfile = load_whisper_file(input_path)
    display_names = {s.id: s.name for s in target_wfile.speakers}

    # Group segments by speaker UUID — returned for later sample extraction
    seg_by_speaker: dict[str, list[Segment]] = defaultdict(list)
    for seg in target_wfile.segments:
        if seg.speaker_id:
            seg_by_speaker[seg.speaker_id].append(seg)

    generic_speakers = [s for s in target_wfile.speakers if is_generic_name(s.name)]
    if not generic_speakers:
        return [], display_names, dict(seg_by_speaker)

    if not target_wfile.audio_name:
        raise ValueError(f"No audio entry in {input_path.name}")

    _progress(f"Computing embeddings for {len(generic_speakers)} generic speaker(s)…")

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = extract_audio(input_path, target_wfile.audio_name, Path(tmpdir))

        target_embeddings: dict[str, np.ndarray] = {}
        for speaker in generic_speakers:
            seg_embeddings: list[np.ndarray] = []
            for seg in seg_by_speaker.get(speaker.id, []):
                if seg.duration < MIN_SEGMENT_DURATION:
                    continue
                cached = get_cached_segment(cache, input_path, speaker.id, seg.start)
                if cached is not None:
                    seg_embeddings.append(cached)
                    continue
                try:
                    waveform, sr = extract_segment(audio_path, seg.start, seg.end)
                    from .embeddings import compute_embedding
                    emb = compute_embedding(inference, waveform, sr)
                    set_cached_segment(cache, input_path, speaker.id, seg.start, emb)
                    seg_embeddings.append(emb)
                except Exception as exc:
                    _progress(
                        f"  Warning: could not embed {speaker.name!r}"
                        f" @{seg.start:.1f}s: {exc}"
                    )
            if seg_embeddings:
                target_embeddings[speaker.id] = np.mean(seg_embeddings, axis=0)

    save_cache(cache)

    matches = match_speakers(
        target_embeddings,
        display_names,
        reference_embeddings,
        auto_threshold=auto_threshold,
        confirm_threshold=confirm_threshold,
    )

    return matches, display_names, dict(seg_by_speaker)
