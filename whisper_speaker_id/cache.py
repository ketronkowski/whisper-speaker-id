"""Disk-based embedding cache keyed by (file_path, mtime, speaker_id, start_time)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

CACHE_DIR = Path.home() / ".cache" / "whisper-speaker-id"
CACHE_FILE = CACHE_DIR / "embeddings.pkl"

# Cache structure:
# {
#   "segments": {
#       (abs_path_str, mtime, speaker_id, start_sec): np.ndarray,
#       ...
#   },
#   "samples": {
#       (abs_path_str, mtime): np.ndarray,   # standalone M4A reference samples
#       ...
#   }
# }


def load_cache() -> dict:
    """Load the embedding cache from disk, returning an empty dict on failure."""
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            # Corrupt cache — start fresh
            return {}
    return {}


def save_cache(cache: dict) -> None:
    """Persist the cache to disk."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(cache, f)


def _segment_key(path: Path, speaker_id: str, start_sec: float) -> tuple:
    stat = path.stat()
    return (str(path.resolve()), stat.st_mtime, speaker_id, round(start_sec, 4))


def get_cached_segment(
    cache: dict, path: Path, speaker_id: str, start_sec: float
) -> Optional[np.ndarray]:
    key = _segment_key(path, speaker_id, start_sec)
    return cache.get("segments", {}).get(key)


def set_cached_segment(
    cache: dict, path: Path, speaker_id: str, start_sec: float, embedding: np.ndarray
) -> None:
    cache.setdefault("segments", {})[_segment_key(path, speaker_id, start_sec)] = embedding


def _sample_key(path: Path) -> tuple:
    """Cache key for a standalone sample file (e.g. a reference M4A)."""
    stat = path.stat()
    return (str(path.resolve()), stat.st_mtime)


def get_cached_sample(cache: dict, path: Path) -> Optional[np.ndarray]:
    """Return a cached embedding for a sample file, or None on cache miss."""
    return cache.get("samples", {}).get(_sample_key(path))


def set_cached_sample(cache: dict, path: Path, embedding: np.ndarray) -> None:
    """Store an embedding for a sample file in the cache."""
    cache.setdefault("samples", {})[_sample_key(path)] = embedding


def clear_cache() -> None:
    """Delete the cache file."""
    CACHE_FILE.unlink(missing_ok=True)
