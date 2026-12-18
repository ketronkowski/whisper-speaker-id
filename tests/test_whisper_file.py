"""Tests for whisper_file.py helpers."""

from __future__ import annotations

from whisper_speaker_id.whisper_file import (
    Segment,
    best_segment_for_playback,
    longest_segment_by_speaker,
)


def test_longest_segment_by_speaker_picks_max_duration():
    segments = [
        Segment(speaker_id="uuid-1", start=0.0, end=2.0, text="short one"),
        Segment(speaker_id="uuid-1", start=10.0, end=17.0, text="longest one"),
        Segment(speaker_id="uuid-2", start=0.0, end=1.0, text="only one"),
    ]

    result = longest_segment_by_speaker(segments)

    assert result["uuid-1"].text == "longest one"
    assert result["uuid-1"].duration == 7.0
    assert result["uuid-2"].text == "only one"


def test_longest_segment_by_speaker_ignores_blank_speaker_id():
    segments = [
        Segment(speaker_id="", start=0.0, end=100.0, text="unassigned"),
        Segment(speaker_id="uuid-1", start=0.0, end=1.0, text="assigned"),
    ]

    result = longest_segment_by_speaker(segments)

    assert "" not in result
    assert list(result.keys()) == ["uuid-1"]


def test_longest_segment_by_speaker_empty_input():
    assert longest_segment_by_speaker([]) == {}


def test_best_segment_for_playback_picks_longest_in_bounds():
    segments = [
        Segment(speaker_id="uuid-1", start=0.0, end=2.0, text="short"),
        Segment(speaker_id="uuid-1", start=5.0, end=12.0, text="longest"),
    ]

    result = best_segment_for_playback(segments, "uuid-1", max_end=100.0)

    assert result is not None
    assert result.text == "longest"


def test_best_segment_for_playback_skips_out_of_bounds_segment():
    """
    Regression guard: if the "longest" segment's start is beyond the audio's
    real duration (due to _ms_to_sec timestamp-unit ambiguity for early
    segments), fall back to the next-longest in-bounds segment instead of
    silently extracting empty/garbage audio.
    """
    segments = [
        Segment(speaker_id="uuid-1", start=2320.0, end=6960.0, text="misparsed — way past audio end"),
        Segment(speaker_id="uuid-1", start=10.0, end=13.0, text="valid shorter segment"),
    ]

    result = best_segment_for_playback(segments, "uuid-1", max_end=60.0)

    assert result is not None
    assert result.text == "valid shorter segment"


def test_best_segment_for_playback_returns_none_when_all_out_of_bounds():
    segments = [
        Segment(speaker_id="uuid-1", start=2320.0, end=6960.0, text="misparsed"),
    ]

    result = best_segment_for_playback(segments, "uuid-1", max_end=60.0)

    assert result is None


def test_best_segment_for_playback_returns_none_for_unknown_speaker():
    segments = [Segment(speaker_id="uuid-1", start=0.0, end=5.0, text="hi")]

    assert best_segment_for_playback(segments, "uuid-nonexistent", max_end=60.0) is None
