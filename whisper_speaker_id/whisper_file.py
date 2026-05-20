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

    segments: list[Segment] = []
    for seg in metadata.get("transcript", []):
        speaker_id = seg.get("speaker", "")
        # Support both "start"/"end" and "startTime"/"endTime" key styles
        start = float(seg.get("start", seg.get("startTime", 0.0)))
        end = float(seg.get("end", seg.get("endTime", 0.0)))
        text = seg.get("text", "")
        segments.append(Segment(speaker_id=speaker_id, start=start, end=end, text=text))

    return WhisperFile(
        path=path,
        speakers=speakers,
        segments=segments,
        audio_name=audio_name,
        metadata=metadata,
    )


def extract_audio(whisper_path: Path, audio_name: str, dest_dir: Path) -> Path:
    """Extract the audio file from the ZIP to dest_dir. Returns the extracted path."""
    dest_path = dest_dir / audio_name
    with zipfile.ZipFile(whisper_path, "r") as zf:
        zf.extract(audio_name, dest_dir)
    return dest_path


def update_whisper_file(whisper_path: Path, name_map: dict[str, str]) -> None:
    """
    Update speaker names in a .whisper file in-place.

    name_map: {speaker_id -> new_name}
    """
    # Write to a temp file first, then atomically replace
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

                        dst_zf.writestr(
                            "metadata.json",
                            json.dumps(metadata, ensure_ascii=False, indent=2),
                        )
                    else:
                        # Audio file: store without re-compressing (M4A is already compressed)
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
