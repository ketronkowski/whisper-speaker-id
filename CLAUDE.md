# whisper-speaker-id

Names the generic speakers in MacWhisper `.whisper` files by comparing voice embeddings. It runs as a CLI and as an HTTP
daemon that the `obsidean-meeting` Obsidian plugin calls.

## Commands

- Install: `python3 -m venv .venv && .venv/bin/pip install -e . pytest httpx`
- All tests (a few seconds): `.venv/bin/python -m pytest -q`
- One file: `.venv/bin/python -m pytest -q tests/test_server.py`

The tests mock the model, so they need no HuggingFace token, model download or recording. They don't prove that real
matching works. Say so when a change touches `embeddings.py` or `audio.py`.

Module details, the file format and the API: `docs/DEVELOPER-NOTES.md`. User documentation: `README.md`.

## The `.whisper` format

- It is a ZIP. `metadata.json` uses `transcripts` (plural).
- Segment times are **milliseconds**. `_ms_to_sec()` treats values over 10,000 as ms and smaller ones as seconds, so
  bound segments by the real audio length before cutting audio.
- `segment["speaker"]` is a dict with `id` and `name`, not a string.
- Renaming must update both the top-level `speakers` list and the copy inside every segment.
- One person can appear under two speaker IDs.

## Rules

- pyannote is not thread-safe. Any model call in `server.py` goes inside `_ml_lock`.
- `analyze.py` stays free of prompts and file writes. The CLI and the daemon share it.
- The HTTP API and the `analyze --json` output are a contract with `obsidean-meeting`. Change both repos together.
- Audio goes through `ffmpeg`. Don't bring back `pydub`: it breaks on Python 3.13.
- Keep `omegaconf` in `pyproject.toml`. pyannote needs it but doesn't declare it.
- Call `.copy()` after `np.frombuffer()`, which returns a read-only array.
- `.whisper` files are rewritten in place, and deleting a speaker's samples is permanent. Never test either on Kevin's
  real recordings or `~/.whisper-speaker-id/`.
- When you add an endpoint or command, update `README.md` and `docs/DEVELOPER-NOTES.md`.
