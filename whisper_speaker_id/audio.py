"""Audio segment extraction using ffmpeg subprocess (no pydub/audioop dependency)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

MIN_SEGMENT_DURATION = 1.0  # seconds — segments shorter than this are skipped
TARGET_SAMPLE_RATE = 16000

# Cache dir for on-demand playback clips extracted for the Obsidian plugin's
# "Play" button (distinct from the embedding cache in cache.py and the
# permanent reference samples_dir used for speaker matching). Cleared on
# every daemon startup — see server.py:init_server.
CLIP_CACHE_DIR = Path.home() / "tmp" / "wsi-audio-cache"


def clear_clip_cache() -> None:
    """Delete and recreate the playback clip cache directory."""
    shutil.rmtree(CLIP_CACHE_DIR, ignore_errors=True)
    CLIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def clip_cache_path(whisper_file_hash: str, speaker_id: str) -> Path:
    """Return the cache path for a given whisper file hash + speaker id."""
    return CLIP_CACHE_DIR / whisper_file_hash / f"{speaker_id}.m4a"


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it with: brew install ffmpeg"
        )
    return path


def _require_ffprobe() -> str:
    path = shutil.which("ffprobe")
    if not path:
        raise RuntimeError(
            "ffprobe not found on PATH. Install it with: brew install ffmpeg"
        )
    return path


def get_duration(audio_path: Path) -> float:
    """
    Return the duration (seconds) of an audio file via ffprobe.

    Used as a sanity bound when picking a segment for playback — some
    .whisper files have ambiguous start/end timestamp units (see
    whisper_file._ms_to_sec) that can occasionally produce a segment start
    time far beyond the audio's actual length; clamping against the real
    duration avoids extracting a silent/empty clip.
    """
    ffprobe = _require_ffprobe()
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, check=True, text=True)
    return float(result.stdout.strip())


def load_audio(audio_path: Path, audio_name: str) -> tuple[Path, int]:
    """
    Return (audio_path, TARGET_SAMPLE_RATE).

    Each segment is decoded on demand by extract_segment via ffmpeg.
    This tuple keeps the call-site API stable.
    """
    _ = audio_name  # unused but kept for API compatibility
    _require_ffmpeg()
    return audio_path, TARGET_SAMPLE_RATE


def load_full_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """
    Decode an entire audio file to float32 mono PCM at TARGET_SAMPLE_RATE.

    Use this for short standalone sample files (e.g. reference M4As) where
    there is no known start/end time.
    """
    ffmpeg = _require_ffmpeg()
    cmd = [
        ffmpeg,
        "-loglevel", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", str(TARGET_SAMPLE_RATE),
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    return samples, TARGET_SAMPLE_RATE


def save_segment(
    audio_path: Path,
    start_sec: float,
    end_sec: float,
    dest_path: Path,
) -> None:
    """
    Encode a time-range slice of audio_path and write it to dest_path as AAC/M4A.

    dest_path parent directories are created if needed.
    """
    ffmpeg = _require_ffmpeg()
    duration = end_sec - start_sec
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-loglevel", "error",
        "-ss", str(start_sec),
        "-t", str(duration),
        "-i", str(audio_path),
        "-c:a", "aac",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "64k",
        "-y",
        str(dest_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def extract_segment(
    audio: Path,
    start_sec: float,
    end_sec: float,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """
    Decode a time-range slice of an audio file via ffmpeg.

    Returns (waveform, sample_rate) where waveform is float32 in [-1, 1].
    audio: Path to the source audio file (as returned by load_audio).
    """
    ffmpeg = _require_ffmpeg()
    duration = end_sec - start_sec

    cmd = [
        ffmpeg,
        "-loglevel", "error",
        "-ss", str(start_sec),
        "-t", str(duration),
        "-i", str(audio),
        "-f", "f32le",          # raw float32 little-endian PCM
        "-acodec", "pcm_f32le",
        "-ac", "1",             # mono
        "-ar", str(target_sample_rate),
        "pipe:1",               # write to stdout
    ]

    result = subprocess.run(cmd, capture_output=True, check=True)
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    return samples, target_sample_rate
