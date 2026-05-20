"""Audio segment extraction from M4A/audio files using pydub."""

from __future__ import annotations

from pathlib import Path

import numpy as np

MIN_SEGMENT_DURATION = 1.0  # seconds — segments shorter than this are skipped


def get_audio_format(audio_name: str) -> str:
    """Infer pydub format string from filename."""
    suffix = Path(audio_name).suffix.lower()
    return {
        ".m4a": "m4a",
        ".mp3": "mp3",
        ".wav": "wav",
        ".flac": "flac",
        ".ogg": "ogg",
        ".aac": "aac",
    }.get(suffix, "m4a")  # default to m4a (most common for MacWhisper)


def load_audio(audio_path: Path, audio_name: str) -> tuple:
    """
    Load an audio file using pydub.

    Returns (AudioSegment, sample_rate).
    """
    from pydub import AudioSegment

    fmt = get_audio_format(audio_name)
    audio = AudioSegment.from_file(str(audio_path), format=fmt)
    return audio, audio.frame_rate


def extract_segment(
    audio,
    start_sec: float,
    end_sec: float,
    target_sample_rate: int = 16000,
) -> tuple[np.ndarray, int]:
    """
    Slice an AudioSegment by time range and return (waveform, sample_rate).

    waveform is a float32 numpy array of shape (samples,) in [-1, 1].
    """
    start_ms = int(start_sec * 1000)
    end_ms = int(end_sec * 1000)
    segment = audio[start_ms:end_ms]

    # Normalise to mono, 16-bit PCM, target sample rate for pyannote
    segment = segment.set_channels(1).set_sample_width(2).set_frame_rate(target_sample_rate)

    samples = np.array(segment.get_array_of_samples(), dtype=np.float32) / 32768.0
    return samples, target_sample_rate
