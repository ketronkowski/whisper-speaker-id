"""Audio segment extraction using ffmpeg subprocess (no pydub/audioop dependency)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

MIN_SEGMENT_DURATION = 1.0  # seconds — segments shorter than this are skipped
TARGET_SAMPLE_RATE = 16000


def _require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it with: brew install ffmpeg"
        )
    return path


def load_audio(audio_path: Path, audio_name: str) -> tuple[Path, int]:
    """
    Return (audio_path, TARGET_SAMPLE_RATE).

    Each segment is decoded on demand by extract_segment via ffmpeg.
    This tuple keeps the call-site API stable.
    """
    _ = audio_name  # unused but kept for API compatibility
    _require_ffmpeg()
    return audio_path, TARGET_SAMPLE_RATE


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
