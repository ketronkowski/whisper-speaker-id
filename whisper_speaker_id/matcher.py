"""Cosine-similarity speaker matching with configurable confidence thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.distance import cosine


@dataclass
class MatchResult:
    unknown_speaker_id: str
    unknown_display_name: str  # the generic label from the file (e.g. "Speaker 1")
    best_name: Optional[str]
    score: float
    action: str  # "auto" | "confirm" | "skip"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity in [0, 1] (higher = more similar)."""
    if np.allclose(a, 0) or np.allclose(b, 0):
        return 0.0
    return float(1.0 - cosine(a, b))


def match_speakers(
    unknown_embeddings: dict[str, np.ndarray],
    unknown_display_names: dict[str, str],
    reference_embeddings: dict[str, np.ndarray],
    auto_threshold: float = 0.75,
    confirm_threshold: float = 0.50,
) -> list[MatchResult]:
    """
    Match each unknown speaker to the closest reference speaker.

    unknown_embeddings:    {speaker_uuid: embedding}
    unknown_display_names: {speaker_uuid: display_name}  (e.g. "Speaker 1")
    reference_embeddings:  {real_name: embedding}
    """
    results: list[MatchResult] = []

    for speaker_id, unknown_emb in unknown_embeddings.items():
        best_name: Optional[str] = None
        best_score = -1.0

        for name, ref_emb in reference_embeddings.items():
            score = cosine_similarity(unknown_emb, ref_emb)
            if score > best_score:
                best_score = score
                best_name = name

        if best_score >= auto_threshold:
            action = "auto"
        elif best_score >= confirm_threshold:
            action = "confirm"
        else:
            action = "skip"

        results.append(
            MatchResult(
                unknown_speaker_id=speaker_id,
                unknown_display_name=unknown_display_names.get(speaker_id, speaker_id),
                best_name=best_name,
                score=best_score,
                action=action,
            )
        )

    # Sort by score descending for a cleaner summary
    results.sort(key=lambda r: r.score, reverse=True)
    return results
