"""Tests for analyze.py — pure speaker analysis functions."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whisper_speaker_id.analyze import analyze_whisper_file
from whisper_speaker_id.matcher import MatchResult

FIXTURE_DIR = Path(__file__).parent / "fixtures"
TEST_WHISPER = FIXTURE_DIR / "test-meeting.whisper"

# Pre-built fake 512-dim embeddings for reference speakers
_ALICE_EMB = np.random.default_rng(0).random(512).astype(np.float32)
_BOB_EMB = np.random.default_rng(1).random(512).astype(np.float32)
_CAROL_EMB = np.random.default_rng(2).random(512).astype(np.float32)

REFERENCE_EMBEDDINGS = {
    "Alice Smith": _ALICE_EMB,
    "Bob Jones": _BOB_EMB,
    "Carol White": _CAROL_EMB,
}


def _make_inference_mock() -> MagicMock:
    """Return a mock inference object that yields a fixed embedding."""
    mock = MagicMock()
    mock.return_value = _ALICE_EMB
    return mock


def _make_cache() -> dict:
    return {"segments": {}, "samples": {}}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _PatchedAnalyze:
    """Context manager that patches audio extraction so tests don't need real audio."""

    def __enter__(self):
        # Patch extract_audio to return a dummy path (audio won't be decoded)
        self.p1 = patch(
            "whisper_speaker_id.analyze.extract_audio",
            return_value=Path("/dev/null"),
        )
        # Patch extract_segment to return a short waveform (< MIN_SEGMENT_DURATION)
        # so no actual ML inference happens for "no-match" cases.
        self.p2 = patch(
            "whisper_speaker_id.analyze.extract_segment",
            return_value=(np.zeros(100, dtype=np.float32), 16000),
        )
        self.p1.start()
        self.p2.start()
        return self

    def __exit__(self, *_):
        self.p1.stop()
        self.p2.stop()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fixture_file_exists():
    """Sanity: the test fixture .whisper file must exist and be parseable."""
    from whisper_speaker_id.whisper_file import load_whisper_file

    wfile = load_whisper_file(TEST_WHISPER)
    assert len(wfile.speakers) == 3
    assert wfile.speakers[0].name == "Speaker 1"
    assert wfile.speakers[1].name == "Speaker 2"
    assert wfile.speakers[2].name == "Speaker 3"
    assert wfile.audio_name is not None
    assert len(wfile.segments) == 3


def test_analyze_file_no_generic_speakers(tmp_path):
    """When all speakers already have real names, analyze returns empty results."""
    import copy, zipfile as zf_mod

    # Build a .whisper file with already-named speakers
    named_meta = {
        "speakers": [
            {"id": "uuid-a", "name": "Alice Smith", "color": 0},
        ],
        "transcripts": [
            {"start": 1000, "end": 5000, "text": "Hello.",
             "speaker": {"id": "uuid-a", "name": "Alice Smith", "color": 0}}
        ],
    }
    named_path = tmp_path / "named.whisper"
    with zf_mod.ZipFile(named_path, "w") as z:
        z.writestr("metadata.json", json.dumps(named_meta))
        z.writestr("originalAudio", b"\x00" * 64)

    cache = _make_cache()
    matches, display_names, seg_by_speaker = analyze_whisper_file(
        input_path=named_path,
        inference=_make_inference_mock(),
        cache=cache,
        reference_embeddings=REFERENCE_EMBEDDINGS,
    )

    assert matches == []
    assert display_names == {"uuid-a": "Alice Smith"}
    # seg_by_speaker is still populated even when there are no generic speakers
    assert "uuid-a" in seg_by_speaker


def test_analyze_file_empty_reference():
    """When reference embeddings are empty, all results should be action='skip'."""
    with _PatchedAnalyze():
        cache = _make_cache()
        matches, display_names, seg_by_speaker = analyze_whisper_file(
            input_path=TEST_WHISPER,
            inference=_make_inference_mock(),
            cache=cache,
            reference_embeddings={},  # no known speakers
        )

    # Segments in the fixture are long enough to be embedded (>= 1.0s), so matches
    # are produced — but with no reference speakers they all get action='skip' / score=-1.0
    assert all(r.action == "skip" for r in matches)
    assert all(r.best_name is None for r in matches)


def test_analyze_file_returns_correct_speaker_uuids():
    """display_names dict should map all speaker UUIDs to their display names."""
    with _PatchedAnalyze():
        cache = _make_cache()
        _matches, display_names, _segs = analyze_whisper_file(
            input_path=TEST_WHISPER,
            inference=_make_inference_mock(),
            cache=cache,
            reference_embeddings=REFERENCE_EMBEDDINGS,
        )

    assert display_names["test-uuid-001"] == "Speaker 1"
    assert display_names["test-uuid-002"] == "Speaker 2"
    assert display_names["test-uuid-003"] == "Speaker 3"


def test_analyze_file_returns_seg_by_speaker():
    """seg_by_speaker must include all three speaker UUIDs from the fixture."""
    with _PatchedAnalyze():
        cache = _make_cache()
        _matches, _display_names, seg_by_speaker = analyze_whisper_file(
            input_path=TEST_WHISPER,
            inference=_make_inference_mock(),
            cache=cache,
            reference_embeddings=REFERENCE_EMBEDDINGS,
        )

    assert set(seg_by_speaker.keys()) == {"test-uuid-001", "test-uuid-002", "test-uuid-003"}
    assert len(seg_by_speaker["test-uuid-001"]) == 1


def test_analyze_file_progress_callback():
    """on_progress callback should be called at least once."""
    progress_messages: list[str] = []

    with _PatchedAnalyze():
        cache = _make_cache()
        analyze_whisper_file(
            input_path=TEST_WHISPER,
            inference=_make_inference_mock(),
            cache=cache,
            reference_embeddings=REFERENCE_EMBEDDINGS,
            on_progress=progress_messages.append,
        )

    assert len(progress_messages) >= 1


def test_analyze_file_no_audio_raises():
    """A .whisper file with no audio entry should raise ValueError."""
    import zipfile as zf_mod

    no_audio_meta = {
        "speakers": [{"id": "x", "name": "Speaker 1", "color": 0}],
        "transcripts": [{"start": 1000, "end": 5000, "text": "hi",
                         "speaker": {"id": "x", "name": "Speaker 1", "color": 0}}],
    }

    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".whisper", delete=False) as f:
        tmp = Path(f.name)

    try:
        with zf_mod.ZipFile(tmp, "w") as z:
            z.writestr("metadata.json", json.dumps(no_audio_meta))
            # No audio entry

        cache = _make_cache()
        with pytest.raises(ValueError, match="No audio entry"):
            analyze_whisper_file(
                input_path=tmp,
                inference=_make_inference_mock(),
                cache=cache,
                reference_embeddings=REFERENCE_EMBEDDINGS,
            )
    finally:
        tmp.unlink(missing_ok=True)
