"""Read/write MacWhisper .whisper ZIP files."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

GENERIC_NAME_RE = re.compile(r"^(Speaker|SPEAKER)\s*\d+$")


def is_generic_name(name: str) -> bool:
    """Return True if the speaker name is a generic placeholder."""
    return bool(GENERIC_NAME_RE.match(name.strip()))


@dataclass
class Segment:
    speaker_id: str
    start: float  # seconds
    end: float    # seconds
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Speaker:
    id: str
    name: str


@dataclass
class WhisperFile:
    path: Path
    speakers: list[Speaker]
    segments: list[Segment]
    audio_name: str | None  # entry name inside the ZIP
    metadata: dict          # raw metadata dict for rewriting


def _parse_speaker_id(speaker_field) -> str:
    """
    Extract a speaker ID from the segment's speaker field.

    MacWhisper exports use a dict: {"id": "...", "name": "...", "color": N}
    Older/alternate formats may use a plain string ID.
    """
    if isinstance(speaker_field, dict):
        return speaker_field.get("id", "")
    return str(speaker_field) if speaker_field else ""


def _ms_to_sec(value) -> float:
    """Convert a timestamp that may be in milliseconds to seconds.

    MacWhisper stores timestamps in milliseconds (e.g. 81140 = 81.14 s).
    Values > 10000 are assumed to be ms; smaller values are treated as seconds.
    """
    v = float(value)
    return v / 1000.0 if v > 10_000 else v


def load_whisper_file(path: Path) -> WhisperFile:
    """Parse a .whisper ZIP and return a WhisperFile."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        metadata = json.loads(zf.read("metadata.json"))

    # Find the audio entry (anything that isn't metadata.json)
    audio_name = next((n for n in names if n != "metadata.json"), None)

    speakers = [
        Speaker(id=s["id"], name=s.get("name", s["id"]))
        for s in metadata.get("speakers", [])
    ]

    # MacWhisper uses "transcripts" (plural); fall back to "transcript"
    raw_segments = metadata.get("transcripts", metadata.get("transcript", []))

    segments: list[Segment] = []
    for seg in raw_segments:
        speaker_field = seg.get("speaker", "")
        speaker_id = _parse_speaker_id(speaker_field)

        start = _ms_to_sec(seg.get("start", seg.get("startTime", 0.0)))
        end = _ms_to_sec(seg.get("end", seg.get("endTime", 0.0)))
        text = seg.get("text", "")
        segments.append(Segment(speaker_id=speaker_id, start=start, end=end, text=text))

    return WhisperFile(
        path=path,
        speakers=speakers,
        segments=segments,
        audio_name=audio_name,
        metadata=metadata,
    )


def longest_segment_by_speaker(segments: list[Segment]) -> dict[str, Segment]:
    """
    Return {speaker_id: longest_segment} — the single longest-duration segment
    for each speaker present in `segments`. Used to pick a representative
    audio clip for playback/preview.
    """
    result: dict[str, Segment] = {}
    for seg in segments:
        if not seg.speaker_id:
            continue
        current = result.get(seg.speaker_id)
        if current is None or seg.duration > current.duration:
            result[seg.speaker_id] = seg
    return result


def best_segment_for_playback(
    segments: list[Segment], speaker_id: str, max_end: float
) -> Segment | None:
    """
    Return the longest segment for `speaker_id` whose start time is within
    the audio's actual duration (`max_end`, in seconds).

    Some .whisper files have ambiguous start/end timestamp units (see
    `_ms_to_sec`) that can occasionally produce a segment whose computed
    start time is far beyond the audio's real length. Falling back to the
    next-longest in-bounds segment avoids extracting a silent/garbage clip.
    Returns None if the speaker has no segment within bounds.
    """
    candidates = sorted(
        (s for s in segments if s.speaker_id == speaker_id and s.start < max_end),
        key=lambda s: s.duration,
        reverse=True,
    )
    return candidates[0] if candidates else None


def extract_audio(whisper_path: Path, audio_name: str, dest_dir: Path) -> Path:
    """Extract the audio file from the ZIP to dest_dir. Returns the extracted path."""
    with zipfile.ZipFile(whisper_path, "r") as zf:
        zf.extract(audio_name, dest_dir)
    return dest_dir / audio_name


def update_whisper_file(whisper_path: Path, name_map: dict[str, str]) -> None:
    """
    Update speaker names in a .whisper file in-place.

    name_map: {speaker_id -> new_name}
    """
    tmp_fd, tmp_name = tempfile.mkstemp(
        suffix=".whisper", dir=whisper_path.parent, prefix=".tmp_"
    )
    tmp_path = Path(tmp_name)

    try:
        with zipfile.ZipFile(whisper_path, "r") as src_zf:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as dst_zf:
                for item in src_zf.infolist():
                    if item.filename == "metadata.json":
                        metadata = json.loads(src_zf.read(item))

                        # Update speakers list
                        for speaker in metadata.get("speakers", []):
                            if speaker["id"] in name_map:
                                speaker["name"] = name_map[speaker["id"]]

                        # Also update inline speaker dicts in transcripts
                        for seg in metadata.get("transcripts", metadata.get("transcript", [])):
                            sp = seg.get("speaker")
                            if isinstance(sp, dict) and sp.get("id") in name_map:
                                sp["name"] = name_map[sp["id"]]

                        dst_zf.writestr(
                            "metadata.json",
                            json.dumps(metadata, ensure_ascii=False, indent=2),
                        )
                    else:
                        data = src_zf.read(item)
                        dst_zf.writestr(
                            zipfile.ZipInfo(item.filename),
                            data,
                            compress_type=zipfile.ZIP_STORED,
                        )

        import os
        os.close(tmp_fd)
        shutil.move(str(tmp_path), str(whisper_path))

    except Exception:
        tmp_path.unlink(missing_ok=True)
        try:
            import os
            os.close(tmp_fd)
        except OSError:
            pass
        raise
