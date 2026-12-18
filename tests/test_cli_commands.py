"""Tests for the new CLI commands: analyze, apply, serve."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from click.testing import CliRunner

from whisper_speaker_id.cli import main

FIXTURE_DIR = Path(__file__).parent / "fixtures"
TEST_WHISPER = FIXTURE_DIR / "test-meeting.whisper"

_ALICE_EMB = np.random.default_rng(20).random(512).astype(np.float32)
_BOB_EMB = np.random.default_rng(21).random(512).astype(np.float32)

_REFERENCE_EMBEDDINGS = {
    "Alice Smith": _ALICE_EMB,
    "Bob Jones": _BOB_EMB,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_match(uuid, display, best_match, score, action):
    m = MagicMock()
    m.unknown_speaker_id = uuid
    m.unknown_display_name = display
    m.best_name = best_match
    m.score = score
    m.action = action
    return m


# ---------------------------------------------------------------------------
# analyze --json
# ---------------------------------------------------------------------------


def test_analyze_command_outputs_valid_json(tmp_path):
    import shutil as _shutil
    test_file = tmp_path / "test.whisper"
    _shutil.copy(TEST_WHISPER, test_file)

    fake_matches = [
        _make_match("test-uuid-001", "Speaker 1", "Alice Smith", 0.85, "auto"),
        _make_match("test-uuid-002", "Speaker 2", "Bob Jones", 0.62, "confirm"),
    ]

    runner = CliRunner()
    with (
        patch("whisper_speaker_id.cli.load_config") as mock_cfg,
        patch("whisper_speaker_id.embeddings.load_model", return_value=MagicMock()),
        patch("whisper_speaker_id.cli.load_cache", return_value={"segments": {}, "samples": {}}),
        patch(
            "whisper_speaker_id.samples.load_reference_embeddings",
            return_value=_REFERENCE_EMBEDDINGS,
        ),
        patch(
            "whisper_speaker_id.cli.analyze_whisper_file",
            return_value=(fake_matches, {"test-uuid-001": "Speaker 1"}, {}),
        ),
        patch("whisper_speaker_id.samples.migrate_whisper_refs"),
    ):
        cfg_mock = MagicMock()
        cfg_mock.huggingface_token = "hf_test"
        cfg_mock.drop_zone = tmp_path / "dropzone"
        cfg_mock.drop_zone.mkdir()
        cfg_mock.thresholds.auto_assign = 0.75
        cfg_mock.thresholds.confirm = 0.50
        mock_cfg.return_value = cfg_mock

        result = runner.invoke(main, ["analyze", "--input", str(test_file)])

    assert result.exit_code == 0, result.output
    parsed = json.loads(result.output)
    assert "speakers" in parsed
    assert "known_speakers" in parsed
    assert len(parsed["speakers"]) == 2
    assert parsed["speakers"][0]["speaker_uuid"] == "test-uuid-001"
    assert parsed["speakers"][0]["best_match"] == "Alice Smith"
    assert parsed["speakers"][0]["action"] == "auto"
    assert "Alice Smith" in parsed["known_speakers"]


def test_analyze_command_json_schema_fields():
    """Every speaker entry must have all required fields."""
    runner = CliRunner()
    fake_match = _make_match("uuid-x", "Speaker 1", "Alice Smith", 0.9, "auto")

    with (
        patch("whisper_speaker_id.cli.load_config") as mock_cfg,
        patch("whisper_speaker_id.embeddings.load_model", return_value=MagicMock()),
        patch("whisper_speaker_id.cli.load_cache", return_value={"segments": {}, "samples": {}}),
        patch(
            "whisper_speaker_id.samples.load_reference_embeddings",
            return_value=_REFERENCE_EMBEDDINGS,
        ),
        patch(
            "whisper_speaker_id.cli.analyze_whisper_file",
            return_value=([fake_match], {}, {}),
        ),
        patch("whisper_speaker_id.samples.migrate_whisper_refs"),
    ):
        import tempfile

        cfg_mock = MagicMock()
        cfg_mock.huggingface_token = "hf_test"
        with tempfile.TemporaryDirectory() as td:
            cfg_mock.drop_zone = Path(td)
            cfg_mock.thresholds.auto_assign = 0.75
            cfg_mock.thresholds.confirm = 0.50
            mock_cfg.return_value = cfg_mock

            result = runner.invoke(main, ["analyze", "--input", str(TEST_WHISPER)])

    assert result.exit_code == 0
    parsed = json.loads(result.output)
    speaker = parsed["speakers"][0]
    for field in ("speaker_uuid", "display_name", "best_match", "score", "action"):
        assert field in speaker, f"Missing field: {field}"


# ---------------------------------------------------------------------------
# apply
# ---------------------------------------------------------------------------


def test_apply_command_calls_update_whisper_file(tmp_path):
    import shutil as _shutil
    test_file = tmp_path / "test.whisper"
    _shutil.copy(TEST_WHISPER, test_file)

    name_map = {"test-uuid-001": "Alice Smith", "test-uuid-002": "Bob Jones"}

    runner = CliRunner()
    with patch("whisper_speaker_id.cli.update_whisper_file") as mock_update:
        result = runner.invoke(
            main,
            ["apply", "--input", str(test_file), "--name-map", json.dumps(name_map)],
        )

    assert result.exit_code == 0, result.output
    mock_update.assert_called_once_with(test_file, name_map)
    assert "Updated 2 speaker(s)" in result.output


def test_apply_command_invalid_json():
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["apply", "--input", str(TEST_WHISPER), "--name-map", "not-json"],
    )
    assert result.exit_code != 0
    assert "invalid json" in result.output.lower()


def test_apply_command_empty_map(tmp_path):
    import shutil as _shutil
    test_file = tmp_path / "test.whisper"
    _shutil.copy(TEST_WHISPER, test_file)

    runner = CliRunner()
    with patch("whisper_speaker_id.cli.update_whisper_file") as mock_update:
        result = runner.invoke(
            main,
            ["apply", "--input", str(test_file), "--name-map", "{}"],
        )

    assert result.exit_code == 0
    mock_update.assert_not_called()
    assert "nothing to do" in result.output.lower()


# ---------------------------------------------------------------------------
# forget-speaker
# ---------------------------------------------------------------------------


def test_forget_speaker_command_deletes_samples(tmp_path):
    samples_dir = tmp_path / "samples"
    speaker_dir = samples_dir / "Shaji Mohammed"
    speaker_dir.mkdir(parents=True)
    (speaker_dir / "sample_001.m4a").write_bytes(b"fake")

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["forget-speaker", "--name", "Shaji Mohammed", "--samples-dir", str(samples_dir)],
    )

    assert result.exit_code == 0, result.output
    assert "Deleted 1 sample(s)" in result.output
    assert not speaker_dir.exists()


def test_forget_speaker_command_not_found(tmp_path):
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()

    runner = CliRunner()
    result = runner.invoke(
        main,
        ["forget-speaker", "--name", "Nobody", "--samples-dir", str(samples_dir)],
    )

    assert result.exit_code != 0
    assert "no stored samples" in result.output.lower()


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


def test_serve_command_requires_uvicorn():
    """If uvicorn is not importable, serve exits with an error message."""
    runner = CliRunner()
    with patch.dict("sys.modules", {"uvicorn": None}):
        result = runner.invoke(main, ["serve"])
    assert result.exit_code != 0 or "uvicorn" in result.output.lower()


def test_serve_command_calls_uvicorn_run():
    runner = CliRunner()
    with patch("uvicorn.run") as mock_run:
        mock_run.return_value = None
        result = runner.invoke(main, ["serve", "--port", "9999", "--host", "0.0.0.0"])

    mock_run.assert_called_once()
    call_kwargs = mock_run.call_args
    # port should be passed as keyword arg or positional
    all_args = str(call_kwargs)
    assert "9999" in all_args
    assert "0.0.0.0" in all_args
