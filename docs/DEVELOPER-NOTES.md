# Developer notes — whisper-speaker-id

Module details, file format, HTTP API and troubleshooting. This was CLAUDE.md until December 2026. Read the section you
need; [`CLAUDE.md`](../CLAUDE.md) holds the rules that apply to every change.

---

## Project overview

**Purpose:** CLI tool that identifies generic speakers ("Speaker 1") in MacWhisper `.whisper` transcript files by comparing voice embeddings against a reference library, then writes real names back in-place.

**Version:** 0.3.0  
**Language:** Python 3.11+  
**Install method:** `pipx install <local-path>` — binary at `~/.local/bin/whisper-speaker-id`  
**Entry point:** `whisper_speaker_id/cli.py` → `main()` (Click group)

The tool can run in two modes:
- **CLI mode** — one-shot analysis and interactive terminal prompts (original mode)
- **HTTP daemon mode** — long-running FastAPI server (`serve` command) that keeps the ML model loaded for fast repeated calls from the Obsidian plugin

---

## Repository layout

```
whisper_speaker_id/
    __init__.py          — empty
    cli.py               — Click CLI: identify, build-cache, cache, config, analyze, apply, serve commands
    config.py            — TOML config loader + Config dataclass
    audio.py             — ffmpeg-based audio I/O (no pydub)
    embeddings.py        — pyannote/embedding model loader + compute_embedding()
    cache.py             — disk cache (pickle) for embeddings
    matcher.py           — cosine similarity matching + MatchResult dataclass
    samples.py           — sample extraction, migration, reference loading
    whisper_file.py      — MacWhisper .whisper ZIP reader/writer
    analyze.py           — pure analyze_whisper_file() function (no side effects)
    server.py            — FastAPI HTTP daemon (keeps ML model loaded)

automator/
    Identify Whisper Speakers.workflow/   — Finder Quick Action (Automator)

pyproject.toml           — build config, dependencies, entry points
README.md                — user-facing documentation
CLAUDE.md                — commands and rules for every change
docs/DEVELOPER-NOTES.md  — this file
```

---

## Module details

### `whisper_file.py`

Reads and writes MacWhisper `.whisper` files. **Critical format notes:**

**File format:** A ZIP archive containing:
- `metadata.json` — all transcript and speaker data
- `originalAudio` (or similar name) — the audio file (usually M4A/AAC)

**`metadata.json` structure:**
```json
{
  "transcripts": [...],        // NOTE: "transcripts" (plural), NOT "transcript"
  "speakers": [
    {"id": "UUID-string", "name": "Speaker 1", "color": 0}
  ],
  "startTimeOffset": 0,
  "dateCreated": "..."
}
```

**Transcript segment structure:**
```json
{
  "start": 81140,              // MILLISECONDS (not seconds!) — divide by 1000
  "end": 84560,                // MILLISECONDS
  "text": "Hello everyone",
  "speaker": {                 // dict, NOT a plain string ID
    "id": "UUID-string",
    "name": "Speaker 1",
    "color": 0
  },
  "words": [...]
}
```

**Timestamp heuristic:** Values > 10,000 are treated as milliseconds (divided by 1000). Values ≤ 10,000 are treated as seconds as-is. This handles both formats gracefully.

**Key functions:**
- `load_whisper_file(path)` → `WhisperFile` dataclass
- `extract_audio(whisper_path, audio_name, dest_dir)` → extracted `Path`
- `update_whisper_file(path, name_map: dict[speaker_id, new_name])` — in-place rewrite via temp file
- `is_generic_name(name)` — matches `^(Speaker|SPEAKER)\s*\d+$`
- `longest_segment_by_speaker(segments)` → `{speaker_id: Segment}` — each speaker's single longest-duration segment
- `best_segment_for_playback(segments, speaker_id, max_end)` → `Segment | None` — like above, but skips any segment whose `start` is ≥ `max_end` (the audio's real duration), falling back to the next-longest in-bounds segment. Used by `/extract-clip` to avoid extracting a silent/garbage clip when `_ms_to_sec` misclassifies an early segment's timestamp units.

**`update_whisper_file` updates two places in metadata.json:**
1. The `speakers` list (top-level)
2. The inline `speaker` dict in every transcript segment

### `analyze.py`

Pure function, no side effects, no user interaction. Used by both the `analyze` CLI command and the HTTP server's `/analyze` endpoint.

```python
def analyze_whisper_file(
    whisper_path: str | Path,
    cfg: Config | None = None,
) -> tuple[list[MatchResult], dict[str, str], dict[str, list]]:
    """
    Returns: (matches, display_names, seg_by_speaker)
    - matches:          list[MatchResult] sorted by score descending
    - display_names:    {speaker_uuid: "Speaker 1"}
    - seg_by_speaker:   {speaker_uuid: [segment, ...]}
    """
```

The function follows the same flow as `identify` but skips all interactive prompts and file writes. The caller decides what to do with the results.

### `server.py`

FastAPI HTTP daemon. Start with `whisper-speaker-id serve [--port 8765]`.

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Returns `{"status":"ok","model_loaded":true}` when ready |
| `POST` | `/analyze` | Run voice analysis on a `.whisper` file |
| `POST` | `/apply` | Write name assignments back to a `.whisper` file |
| `POST` | `/save-samples` | Save voice samples to the reference library |
| `GET` | `/speakers` | List all known speaker names in the reference library |
| `POST` | `/extract-clip` | Lazily extract (and cache) a speaker's longest utterance for playback |
| `DELETE` | `/speakers/{name}` | Permanently delete a speaker's stored voice samples |

**`/analyze` request/response:**
```json
// Request
{ "whisper_path": "/abs/path/to/file.whisper" }

// Response
{
  "speakers": [
    {
      "speaker_uuid": "UUID-string",
      "display_name": "Speaker 1",
      "best_match": "Kevin Tronkowski",
      "score": 0.83,
      "action": "auto"   // "auto" | "confirm" | "skip"
    }
  ],
  "known_speakers": ["Alice Smith", "Bob Jones"]
}
```

**`/apply` request:**
```json
{ "whisper_path": "/abs/path/to/file.whisper", "name_map": {"UUID": "Real Name"} }
```

**`/save-samples` request:**
```json
{
  "whisper_path": "/abs/path/to/file.whisper",
  "assignments": [{"speaker_id": "UUID", "name": "Real Name"}]
}
```

**`/extract-clip` request/response:**
```json
// Request
{ "whisper_path": "/abs/path/to/file.whisper", "speaker_id": "UUID" }

// Response
{ "clip_path": "/Users/you/tmp/wsi-audio-cache/{sha256}/{speaker_id}.m4a" }
```
Used by the Obsidian plugin's `VoiceSpeakerAttributionModal` ▶ Play button —
lazily extracts (via `ffmpeg`) the speaker's single longest utterance and
caches it under `~/tmp/wsi-audio-cache/`. The cache is cleared on every
daemon startup (`init_server()` calls `audio.clear_clip_cache()`). Segment
selection is bounded by the audio's real duration (`whisper_file.
best_segment_for_playback`) to guard against the `_ms_to_sec` timestamp-unit
ambiguity picking a segment that starts past the end of the audio (see
Known issues #3 below) — returns `404` if no in-bounds segment exists for
that speaker.

**State management:**
- `_state` dict holds `inference` (pyannote model) and `cfg` (Config) after `init_server()` runs
- `_ml_lock` (`threading.Lock`) serialises ML operations — pyannote is not thread-safe
- `_initialized` bool — `/analyze` and `/save-samples` return HTTP 503 if `False`
- The startup event calls `init_server()` which loads the model (takes 10–30 s)
- `init_server(cfg=None)` can be called from tests with a mock config to bypass model loading

**Note:** `@app.on_event("startup")` is deprecated in newer FastAPI; should eventually be migrated to a lifespan context manager. The warning is cosmetic and non-breaking.



All audio I/O via `ffmpeg` subprocess. **No pydub dependency** — `pydub` was removed because `audioop` was dropped from Python 3.13+.

**Key functions:**
- `extract_segment(audio_path, start_sec, end_sec)` → `(np.ndarray[float32], 16000)` — decodes time slice to raw PCM via ffmpeg pipe
- `load_full_audio(audio_path)` → `(np.ndarray[float32], 16000)` — decodes entire file (used for reference sample M4As)
- `save_segment(audio_path, start_sec, end_sec, dest_path)` — encodes time slice to AAC M4A at 16kHz mono 64kbps
- `load_audio(path, name)` → `(path, 16000)` — compatibility shim, no-op decode
- `get_duration(audio_path)` → `float` seconds, via `ffprobe` — used to bound segment selection for `/extract-clip`
- `clip_cache_path(file_hash, speaker_id)` → `Path` under `~/tmp/wsi-audio-cache/{file_hash}/{speaker_id}.m4a`
- `clear_clip_cache()` — deletes `~/tmp/wsi-audio-cache/` entirely; called once from `server.init_server()` on every daemon startup

**ffmpeg decode pattern (to raw PCM):**
```
ffmpeg -loglevel error -ss {start} -t {duration} -i {input} \
  -f f32le -acodec pcm_f32le -ac 1 -ar 16000 pipe:1
```

**ffmpeg encode pattern (to M4A):**
```
ffmpeg -loglevel error -ss {start} -t {duration} -i {input} \
  -c:a aac -ar 16000 -ac 1 -b:a 64k -y {output}
```

**Important:** `np.frombuffer()` returns a read-only array; always call `.copy()` on it.

### `embeddings.py`

Thin wrapper around `pyannote.audio`.

```python
inference = load_model(hf_token)           # loads pyannote/embedding from HuggingFace
emb = compute_embedding(inference, waveform, sr)  # returns 512-dim np.ndarray
```

**`compute_embedding` input:** `waveform` must be a float32 numpy array of shape `(samples,)`. It is unsqueezed to `(1, T)` for pyannote's dict input format:
```python
tensor = torch.from_numpy(waveform).unsqueeze(0)
embedding = inference({"waveform": tensor, "sample_rate": sr})
```

**Known dependency quirk:** `pyannote.audio` has an undeclared transitive dependency on `omegaconf` (needed to unpickle its PyTorch Lightning checkpoints). Must be listed explicitly in `pyproject.toml` and injected via `pipx inject`.

**pyannote v4 API note:** The model loading parameter is `token=` not `use_auth_token=` (deprecated).

### `cache.py`

Pickle-based disk cache at `~/.cache/whisper-speaker-id/embeddings.pkl`.

**Cache structure:**
```python
{
    "segments": {
        (abs_path_str, mtime, speaker_id, start_sec_rounded): np.ndarray,
        ...
    },
    "samples": {
        (abs_path_str, mtime): np.ndarray,
        ...
    }
}
```

- **Segments cache:** Used for target `.whisper` files during `identify`. Key includes file mtime so a modified file invalidates its own entries without affecting others.
- **Samples cache:** Used for standalone M4A reference clips in the samples store. Simpler key — just path + mtime.
- Stale entries (from deleted files) are harmless cache misses.

### `matcher.py`

Pure numpy/scipy cosine similarity matching. No side effects.

```python
results = match_speakers(
    unknown_embeddings,     # {speaker_uuid: np.ndarray}
    unknown_display_names,  # {speaker_uuid: "Speaker 1"}
    reference_embeddings,   # {real_name: np.ndarray}
    auto_threshold=0.75,
    confirm_threshold=0.50,
)
# Returns list[MatchResult], sorted by score descending
```

`MatchResult.action` values: `"auto"` | `"confirm"` | `"skip"`

### `config.py`

TOML config at `~/.config/whisper-speaker-id/config.toml`.

**`Config` dataclass fields:**
| Field | Default | Description |
|---|---|---|
| `huggingface_token` | `""` | HF access token (also from `HUGGINGFACE_TOKEN` env var) |
| `drop_zone` | `~/Documents/Mac Whisper/Speaker References` | Folder scanned for incoming `.whisper` reference files |
| `samples_dir` | `~/.whisper-speaker-id` | Permanent store for speaker subdirs + M4A clips |
| `thresholds.auto_assign` | `0.75` | Score threshold for automatic assignment |
| `thresholds.confirm` | `0.50` | Lower bound for confirm-prompt zone |

**Backwards compatibility:** The old `default_references` key triggers a printed warning and is mapped to `drop_zone`. Run `whisper-speaker-id config init` to migrate — it backs up the old file to `config.toml.bak` before writing the new format.

**Priority:** env var `HUGGINGFACE_TOKEN` > config file > defaults.

### `samples.py`

Core of the reference management system. Three responsibilities:

**1. Hash-tracked migration (`migrate_whisper_refs`):**
- Scans `drop_zone` for `.whisper` files
- Computes SHA-256 hash; skips if already in `{samples_dir}/.processed.json`
- Extracts top 10 segments ≥ 2s per named speaker → saves as `{samples_dir}/{name}/sample_NNN.m4a`
- Keeps `.whisper` file in place; records hash in `.processed.json`
- Also auto-moves any speaker subdirs found in `drop_zone` to `samples_dir` (handles the v0.1→v0.2 migration)

**2. Reference embedding loading (`load_reference_embeddings`):**
- Scans `{samples_dir}/*/` subdirectories (skips `.`-prefixed entries)
- Each subdir name = speaker name; each `*.m4a` = one sample to embed
- Uses samples cache; averages all sample embeddings per speaker
- Returns `{speaker_name: np.ndarray}`

**3. Auto-adding new samples (`extract_speaker_samples`):**
- Called after a speaker is identified in `identify`
- Appends up to 10 new samples to `{samples_dir}/{speaker_name}/`
- Numbers continue from existing count (e.g. if 10 exist, starts at 011)

**Constants:**
- `SAMPLE_MIN_DURATION = 2.0` seconds — minimum segment to qualify
- `SAMPLE_MAX_COUNT = 10` — max new samples extracted per speaker per source file

---

## CLI command flow

### `analyze` command (new)

```
whisper-speaker-id analyze --input <path.whisper> [--json]
```
- Calls `analyze_whisper_file()` (pure, no writes)
- `--json` flag outputs machine-readable JSON matching the `/analyze` HTTP response schema
- Without `--json`, prints human-readable match summary (same format as `identify` but no prompts)

### `apply` command (new)

```
whisper-speaker-id apply --input <path.whisper> --name-map '{"UUID":"Name"}'
```
- Calls `update_whisper_file(path, name_map)` directly
- Used as the CLI fallback when the HTTP daemon is unavailable

### `serve` command (new)

```
whisper-speaker-id serve [--port 8765] [--host 127.0.0.1]
```
- Starts the FastAPI server via `uvicorn.run()`
- Loads the embedding model on startup (10–30 s)
- Intended to be run as a background daemon; the Obsidian plugin auto-starts it if not running

### `identify` command

```
1. load_config()
2. migrate_whisper_refs(drop_zone, samples_dir)       # process any new .whisper drop zone files
3. load_model(hf_token)                               # downloads pyannote/embedding if not cached
4. load_cache()
5. load_reference_embeddings(samples_dir, inference, cache)   # embed all M4A samples
6. load_whisper_file(input_path)                      # parse target .whisper ZIP
7. filter generic speakers (is_generic_name)
8. extract_audio(input_path, ..., tmpdir)             # unzip audio to temp dir
9. for each generic speaker:
     for each segment ≥ MIN_SEGMENT_DURATION:
       check cache → if miss: extract_segment() → compute_embedding() → store in cache
     average segment embeddings → target_embeddings[speaker_id]
10. save_cache()
11. match_speakers(target_embeddings, ..., reference_embeddings)
12. for each result:
      "auto"    → auto-assign, print ✓
      "confirm" → _prompt_confirm() with fuzzy autocomplete
      "skip"    → _prompt_no_match() with fuzzy autocomplete
13. if not dry_run:
      extract_speaker_samples() for each assigned speaker → save to samples_dir
      update_whisper_file(input_path, name_map)        # rewrite ZIP in-place
```

### `build-cache` command

```
1. migrate_whisper_refs(drop_zone, samples_dir)
2. load_model(hf_token)
3. load_cache()
4. load_reference_embeddings(samples_dir, inference, cache)   # warms cache for all samples
5. save_cache()
```

---

## Interactive prompts

Uses `prompt_toolkit` for fuzzy autocomplete if available, plain `input()` as fallback.

```python
# Confirm prompt (borderline match, score 0.50–0.74)
# Pre-fills with suggested name; user can accept, change, or clear to skip
result = _prompt_confirm(display, suggestion, score, known_names)

# No-match prompt (score < 0.50)
# Empty input; 'u' = Unknown, empty = skip, type to fuzzy-filter
result = _prompt_no_match(display, score, known_names)
```

If a typed name is not in `known_names`, a "New speaker X — confirm? [y/n]" gate prevents accidental typos from creating new speaker directories.

After any speaker is named, they are appended to `known_names` for the rest of the session.

---

## Dependencies

| Package | Why |
|---|---|
| `click>=8.0` | CLI framework |
| `numpy>=1.24` | Embedding arrays |
| `scipy>=1.11` | Cosine distance (`scipy.spatial.distance.cosine`) |
| `pyannote.audio>=3.1` | Speaker embedding model |
| `huggingface_hub>=0.20` | Model downloads |
| `omegaconf>=2.1` | Undeclared transitive dep of pyannote (needed to load PyTorch checkpoint) |
| `prompt_toolkit>=3.0` | Fuzzy autocomplete in interactive prompts |
| `fastapi>=0.100` | HTTP API server for daemon mode |
| `uvicorn>=0.22` | ASGI server for FastAPI |
| `ffmpeg` (binary) | Audio decode/encode — NOT a Python package, must be on PATH |

**Python version constraint:** `>=3.11`. `audioop` was removed in Python 3.13 — this is why `pydub` was replaced with direct `ffmpeg` subprocess calls.

---

## Build and development

```bash
# Install locally for development
cd ~/git/ketronkowski/whisper-speaker-id
pip install -e .

# Install globally via pipx (preferred for day-to-day use)
pipx install ~/git/ketronkowski/whisper-speaker-id

# After code changes, pick up new version
pipx reinstall whisper-speaker-id

# Add an undeclared dep (shouldn't be needed; add to pyproject.toml instead)
pipx inject whisper-speaker-id <package>
```

### Running the daemon

```bash
# Start daemon (keeps ML model loaded for fast repeated calls)
cd ~/git/ketronkowski/whisper-speaker-id
.venv/bin/whisper-speaker-id serve --port 8765

# Or in background (logs to /tmp/wsi-daemon.log)
nohup .venv/bin/whisper-speaker-id serve --port 8765 > /tmp/wsi-daemon.log 2>&1 &

# Check health
curl http://127.0.0.1:8765/health
```

**Important:** Use the full venv path (`.venv/bin/whisper-speaker-id`) — the binary is not on the system PATH when started from Obsidian.

### Running tests

```bash
cd ~/git/ketronkowski/whisper-speaker-id
.venv/bin/pytest tests/ -v
```

---

## Data paths summary

| Path | Contents |
|---|---|
| `~/.config/whisper-speaker-id/config.toml` | Configuration file |
| `~/.config/whisper-speaker-id/config.toml.bak` | Backup of previous config (after `config init`) |
| `~/.cache/whisper-speaker-id/embeddings.pkl` | Embedding cache (pickle) |
| `~/.whisper-speaker-id/` | Samples store — speaker subdirectories |
| `~/.whisper-speaker-id/.processed.json` | SHA-256 hashes of processed reference .whisper files |
| `~/.whisper-speaker-id/{Name}/sample_NNN.m4a` | Individual speaker voice clips |
| `~/Documents/Mac Whisper/Speaker References/` | Drop zone for reference .whisper files |
| `~/Library/Services/Identify Whisper Speakers.workflow` | Finder Quick Action (if installed) |

---

## Known issues and quirks

1. **`omegaconf` is an undeclared dependency of `pyannote.audio`** — it must be explicitly listed in `pyproject.toml`. Without it, loading the pyannote model checkpoint raises `ModuleNotFoundError: No module named 'omegaconf'`.

2. **`audioop` was removed in Python 3.13** — `pydub` depends on it and fails silently at decode time. `audio.py` uses direct `ffmpeg` subprocess calls instead. Do not re-introduce `pydub`.

3. **MacWhisper timestamps are milliseconds** — the `start`/`end` fields in transcript segments are integer milliseconds (e.g. `81140` = 81.14 s), not seconds. The heuristic in `_ms_to_sec()`: divide by 1000 if value > 10,000.

4. **Speaker field is a dict, not a string** — `segment["speaker"]` is `{"id": "...", "name": "...", "color": 0}`, not a plain UUID string.

5. **The key is `transcripts` (plural)** — not `transcript`. The code falls back to `transcript` for compatibility.

6. **`np.frombuffer` returns a read-only array** — always call `.copy()` after `frombuffer` before passing to torch/pyannote.

7. **Lightning checkpoint upgrade warnings** — pyannote prints harmless warnings about Lightning checkpoint format upgrades. These are cosmetic and do not affect results.

8. **Duplicate speaker entries in MacWhisper** — a single person can appear as two separate `Speaker` entries with different UUIDs (e.g. if they were re-identified at some point). Both will contribute samples to the same named directory, but the second will be skipped if the directory already has `SAMPLE_MAX_COUNT` samples.

9. **Moving the clone breaks `.venv` and `pipx reinstall`** — venv scripts have the clone's absolute path baked into their shebangs, and pipx records the source path it was installed from. After moving the clone, recreate `.venv` (`rm -rf .venv && python3 -m venv .venv && .venv/bin/pip install -e .`) and re-point pipx with `pipx install --force <new path>`. The pipx-installed binary itself (`~/.local/bin/whisper-speaker-id`) is a non-editable copy and keeps working.
