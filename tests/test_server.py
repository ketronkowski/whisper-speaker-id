"""Tests for server.py — FastAPI HTTP endpoints."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from whisper_speaker_id import server as _server_module
from whisper_speaker_id.server import app

FIXTURE_DIR = Path(__file__).parent / "fixtures"
TEST_WHISPER = FIXTURE_DIR / "test-meeting.whisper"

_ALICE_EMB = np.random.default_rng(10).random(512).astype(np.float32)
_BOB_EMB = np.random.default_rng(11).random(512).astype(np.float32)

_REFERENCE_EMBEDDINGS = {
    "Alice Smith": _ALICE_EMB,
    "Bob Jones": _BOB_EMB,
}


# ---------------------------------------------------------------------------
# Fixture: pre-initialize the server state without loading the real ML model
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_server_state():
    """
    Pre-load fake server state so endpoints work without a real pyannote model.
    Resets state after each test.
    """
    original_state = dict(_server_module._state)
    original_init = _server_module._initialized

    _server_module._state.update(
        {
            "inference": MagicMock(),
            "cache": {"segments": {}, "samples": {}},
            "reference_embeddings": dict(_REFERENCE_EMBEDDINGS),
            "samples_dir": Path("/tmp/test-samples"),
            "auto_threshold": 0.75,
            "confirm_threshold": 0.50,
        }
    )
    _server_module._initialized = True

    yield

    _server_module._state.update(original_state)
    _server_module._initialized = original_init


@pytest.fixture()
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_health_when_not_initialized(client):
    _server_module._initialized = False
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_loaded"] is False
    _server_module._initialized = True


# ---------------------------------------------------------------------------
# /speakers
# ---------------------------------------------------------------------------


def test_speakers_returns_known_speakers(client):
    resp = client.get("/speakers")
    assert resp.status_code == 200
    speakers = resp.json()["speakers"]
    assert "Alice Smith" in speakers
    assert "Bob Jones" in speakers
    assert speakers == sorted(speakers)


# ---------------------------------------------------------------------------
# /analyze
# ---------------------------------------------------------------------------


def test_analyze_valid_whisper_file(client):
    with patch(
        "whisper_speaker_id.server.analyze_whisper_file",
        return_value=(
            [
                MagicMock(
                    unknown_speaker_id="test-uuid-001",
                    unknown_display_name="Speaker 1",
                    best_name="Alice Smith",
                    score=0.85,
                    action="auto",
                )
            ],
            {"test-uuid-001": "Speaker 1"},
            {},
        ),
    ):
        resp = client.post("/analyze", json={"whisper_path": str(TEST_WHISPER)})

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["speakers"]) == 1
    s = body["speakers"][0]
    assert s["speaker_uuid"] == "test-uuid-001"
    assert s["display_name"] == "Speaker 1"
    assert s["best_match"] == "Alice Smith"
    assert s["score"] == 0.85
    assert s["action"] == "auto"
    assert "Alice Smith" in body["known_speakers"]


def test_analyze_file_not_found(client):
    resp = client.post("/analyze", json={"whisper_path": "/nonexistent/path.whisper"})
    assert resp.status_code == 404


def test_analyze_when_not_initialized(client):
    _server_module._initialized = False
    resp = client.post("/analyze", json={"whisper_path": str(TEST_WHISPER)})
    assert resp.status_code == 503
    _server_module._initialized = True


# ---------------------------------------------------------------------------
# /apply
# ---------------------------------------------------------------------------


def test_apply_updates_whisper_file(client, tmp_path):
    """Verify /apply calls update_whisper_file with correct arguments."""
    # Copy fixture to a temp path so we don't mutate it
    import shutil
    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)

    with patch("whisper_speaker_id.server.update_whisper_file") as mock_update:
        resp = client.post(
            "/apply",
            json={
                "whisper_path": str(test_file),
                "name_map": {"test-uuid-001": "Alice Smith", "test-uuid-002": "Bob Jones"},
            },
        )

    assert resp.status_code == 200
    assert resp.json()["updated"] == 2
    mock_update.assert_called_once_with(
        test_file, {"test-uuid-001": "Alice Smith", "test-uuid-002": "Bob Jones"}
    )


def test_apply_empty_name_map_returns_zero(client, tmp_path):
    import shutil
    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)

    resp = client.post("/apply", json={"whisper_path": str(test_file), "name_map": {}})
    assert resp.status_code == 200
    assert resp.json()["updated"] == 0


def test_apply_file_not_found(client):
    resp = client.post(
        "/apply",
        json={"whisper_path": "/nonexistent.whisper", "name_map": {"x": "y"}},
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /save-samples
# ---------------------------------------------------------------------------


def test_save_samples_calls_extract_and_refresh(client, tmp_path):
    import shutil
    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)
    _server_module._state["samples_dir"] = tmp_path / "samples"

    with (
        patch("whisper_speaker_id.server.extract_audio", return_value=Path("/dev/null")),
        patch(
            "whisper_speaker_id.server.extract_speaker_samples", return_value=[Path("/tmp/s.m4a")]
        ) as mock_extract,
        patch(
            "whisper_speaker_id.server.load_reference_embeddings",
            return_value=_REFERENCE_EMBEDDINGS,
        ),
    ):
        resp = client.post(
            "/save-samples",
            json={
                "whisper_path": str(test_file),
                "assignments": [{"speaker_id": "test-uuid-001", "name": "Alice Smith"}],
            },
        )

    assert resp.status_code == 200
    assert resp.json()["saved"]["Alice Smith"] == 1
    mock_extract.assert_called_once()
    # Verify the name passed to extract_speaker_samples
    call_args = mock_extract.call_args
    assert call_args.args[0] == "Alice Smith"


def test_save_samples_file_not_found(client):
    resp = client.post(
        "/save-samples",
        json={
            "whisper_path": "/nonexistent.whisper",
            "assignments": [{"speaker_id": "x", "name": "Test"}],
        },
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# /extract-clip
# ---------------------------------------------------------------------------


def test_extract_clip_extracts_and_caches(client, tmp_path, monkeypatch):
    import shutil

    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)

    cache_root = tmp_path / "clip-cache"
    monkeypatch.setattr(_server_module, "clip_cache_path", lambda h, sid: cache_root / h / f"{sid}.m4a")

    with (
        patch("whisper_speaker_id.server.extract_audio", return_value=Path("/dev/null")),
        patch("whisper_speaker_id.server.get_duration", return_value=99_999.0),
        patch("whisper_speaker_id.server.save_segment") as mock_save_segment,
    ):
        resp = client.post(
            "/extract-clip",
            json={"whisper_path": str(test_file), "speaker_id": "test-uuid-001"},
        )

    assert resp.status_code == 200
    clip_path = resp.json()["clip_path"]
    assert clip_path.endswith("test-uuid-001.m4a")
    mock_save_segment.assert_called_once()


def test_extract_clip_reuses_cached_file(client, tmp_path, monkeypatch):
    import shutil

    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)

    cached = tmp_path / "cached.m4a"
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b"fake-audio")
    monkeypatch.setattr(_server_module, "clip_cache_path", lambda h, sid: cached)

    with patch("whisper_speaker_id.server.save_segment") as mock_save_segment:
        resp = client.post(
            "/extract-clip",
            json={"whisper_path": str(test_file), "speaker_id": "test-uuid-001"},
        )

    assert resp.status_code == 200
    assert resp.json()["clip_path"] == str(cached)
    mock_save_segment.assert_not_called()


def test_extract_clip_file_not_found(client):
    resp = client.post(
        "/extract-clip",
        json={"whisper_path": "/nonexistent.whisper", "speaker_id": "x"},
    )
    assert resp.status_code == 404


def test_extract_clip_unknown_speaker(client, tmp_path):
    import shutil

    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)

    resp = client.post(
        "/extract-clip",
        json={"whisper_path": str(test_file), "speaker_id": "no-such-speaker"},
    )
    assert resp.status_code == 404


def test_extract_clip_all_segments_out_of_bounds_returns_404(client, tmp_path, monkeypatch):
    """
    Guards against the whisper_file._ms_to_sec timestamp-unit ambiguity: if a
    speaker's only segment(s) start beyond the audio's actual duration, the
    endpoint should 404 rather than extract a silent/garbage clip.
    """
    import shutil

    test_file = tmp_path / "test.whisper"
    shutil.copy(TEST_WHISPER, test_file)

    cache_root = tmp_path / "clip-cache"
    monkeypatch.setattr(_server_module, "clip_cache_path", lambda h, sid: cache_root / h / f"{sid}.m4a")

    with (
        patch("whisper_speaker_id.server.extract_audio", return_value=Path("/dev/null")),
        patch("whisper_speaker_id.server.get_duration", return_value=0.01),  # shorter than any fixture segment
        patch("whisper_speaker_id.server.save_segment") as mock_save_segment,
    ):
        resp = client.post(
            "/extract-clip",
            json={"whisper_path": str(test_file), "speaker_id": "test-uuid-001"},
        )

    assert resp.status_code == 404
    mock_save_segment.assert_not_called()


# ---------------------------------------------------------------------------
# DELETE /speakers/{name}
# ---------------------------------------------------------------------------


def test_delete_speaker_removes_samples_and_refreshes_embeddings(client, tmp_path):
    samples_dir = tmp_path / "samples"
    speaker_dir = samples_dir / "Shaji Mohammed"
    speaker_dir.mkdir(parents=True)
    (speaker_dir / "sample_001.m4a").write_bytes(b"fake")
    (speaker_dir / "sample_002.m4a").write_bytes(b"fake")
    _server_module._state["samples_dir"] = samples_dir

    remaining = {"Alice Smith": _ALICE_EMB}
    with patch(
        "whisper_speaker_id.server.load_reference_embeddings", return_value=remaining
    ) as mock_refresh:
        resp = client.delete("/speakers/Shaji Mohammed")

    assert resp.status_code == 200
    assert resp.json()["deleted"] == 2
    assert not speaker_dir.exists()
    mock_refresh.assert_called_once()
    assert _server_module._state["reference_embeddings"] == remaining


def test_delete_speaker_not_found_returns_404(client, tmp_path):
    _server_module._state["samples_dir"] = tmp_path / "samples"

    resp = client.delete("/speakers/Nobody%20Here")

    assert resp.status_code == 404


def test_delete_speaker_rejects_path_traversal(client, tmp_path):
    from whisper_speaker_id.samples import delete_speaker_samples

    with pytest.raises(ValueError):
        delete_speaker_samples("../etc", tmp_path / "samples")
