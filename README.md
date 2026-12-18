# whisper-speaker-id

Automatically identify speakers in [MacWhisper](https://goodsnooze.gumroad.com/l/macwhisper) transcripts using voice embeddings.

MacWhisper diarizes recordings but labels speakers generically ("Speaker 1", "Speaker 2", etc.).
`whisper-speaker-id` compares each unknown speaker's voice against a reference library of labeled M4A clips
and writes real names back into the `.whisper` file — in place, without re-transcribing.

It can run in two modes:
- **Interactive CLI** — one-shot analysis with a fuzzy-autocomplete terminal prompt for manual review
- **HTTP daemon** — long-running background server that keeps the ML model warm for fast repeated calls (used by the [obsidean-meeting](https://github.com/ketronkowski/obsidean-meeting) Obsidian plugin)

---

## How it works

1. **Drop zone** — place labeled `.whisper` reference files in a watched folder
2. **Migration** — new reference files are unpacked: top voice segments per speaker are saved as M4A clips in the samples store
3. **Embeddings** — [pyannote/embedding](https://huggingface.co/pyannote/embedding) computes a 512-dim voice fingerprint for every speaker segment in the target file
4. **Matching** — cosine similarity finds the closest reference speaker for each unknown voice
5. **Thresholds** — high-confidence matches are applied automatically; borderline matches prompt for confirmation; poor matches can be typed manually or marked Unknown

---

## Directory layout

```
~/.whisper-speaker-id/           ← samples store (configurable: samples_dir)
    Kevin Tronkowski/
        sample_001.m4a           ← isolated voice clip, ~2–30 s
        sample_002.m4a
        …
    Alice Smith/
        sample_001.m4a
    .processed.json              ← SHA-256 hashes of already-migrated .whisper files

~/Documents/Mac Whisper/
  Speaker References/            ← drop zone (configurable: drop_zone)
    2024-01-standup.whisper      ← drop labeled files here; they stay after processing
    …
  Meeting Transcripts/           ← target files to process
    2025-05-20 standup.whisper
```

---

## Prerequisites

| Requirement | Notes |
|---|---|
| Python ≥ 3.11 | 3.14 tested |
| [ffmpeg](https://ffmpeg.org) on `PATH` | `brew install ffmpeg` |
| HuggingFace account | Free |
| pyannote/embedding model access | Accept license at https://huggingface.co/pyannote/embedding |

---

## Installation

### Recommended: pipx (global install)

```bash
brew install ffmpeg
pipx install git+https://github.com/ketronkowski/whisper-speaker-id.git
```

### Local development

```bash
git clone https://github.com/ketronkowski/whisper-speaker-id.git
cd whisper-speaker-id
python -m venv .venv
.venv/bin/pip install -e .
```

---

## Initial setup

### 1. Get a HuggingFace token

1. Visit <https://huggingface.co/pyannote/embedding> and accept the user conditions
2. Create a read-only access token at <https://huggingface.co/settings/tokens>

### 2. Create the config file

```bash
whisper-speaker-id config init
```

Edit `~/.config/whisper-speaker-id/config.toml`:

```toml
huggingface_token = "hf_YOUR_TOKEN_HERE"

# Drop zone: place .whisper files here to have speaker samples extracted automatically.
drop_zone = "~/Documents/Mac Whisper/Speaker References"

# Samples store: speaker subdirectories with M4A reference clips live here.
samples_dir = "~/.whisper-speaker-id"

[thresholds]
auto_assign = 0.75   # score ≥ this → apply automatically
confirm     = 0.50   # score in [confirm, auto_assign) → ask for confirmation
                     # score < confirm → prompt for manual entry
```

Token can also be set via environment variable (overrides the config file):

```bash
export HUGGINGFACE_TOKEN=hf_...
```

### 3. Add reference material

Copy any `.whisper` file where you have **already labeled all speakers with their real names** into your drop zone folder. On first run, the tool extracts up to 10 voice clips per speaker and saves them to `~/.whisper-speaker-id/`.

---

## Usage

### Interactive CLI — identify speakers in a recording

```bash
whisper-speaker-id identify \
  --input "/Users/kevin/Documents/Mac Whisper/Meeting Transcripts/2025-05-20 standup.whisper"
```

Sample session:

```
Migrating 1 new reference file(s) to speaker directories…
  Processing: 2024-01-standup.whisper
    Alice Smith: saved 10 sample(s)
    Bob Jones: saved 8 sample(s)

Loading embedding model…

  ✓ 'Speaker 1'  →  'Alice Smith'  (score=0.831)
  ✓ 'Speaker 2'  →  'Bob Jones'    (score=0.779)
  ? 'Speaker 3'  →  'Alice Smith'  (score=0.612)
    Accept, change, or clear to skip: _     ← fuzzy autocomplete
```

| Situation | Behavior |
|---|---|
| Score ≥ 0.75 | Auto-assigned — no prompt |
| Score 0.50–0.74 | Prompt pre-fills the suggestion; Enter to accept, delete+Enter to skip |
| Score < 0.50 | Empty prompt; type to fuzzy-filter; `u` = Unknown; Enter = skip |

---

## Daemon mode

Running as an HTTP daemon keeps the ML model loaded in memory, reducing analysis time from ~30 s (cold model load) to ~2–5 s per file.

### Start the daemon

```bash
# Foreground (useful for debugging)
whisper-speaker-id serve --port 8765

# Background (with log file)
nohup whisper-speaker-id serve --port 8765 > /tmp/wsi-daemon.log 2>&1 &

# Using the local venv (required if not installed globally via pipx)
~/git/ketronkowski/whisper-speaker-id/.venv/bin/whisper-speaker-id serve --port 8765
```

The daemon logs startup progress to stdout. Wait for:
```
INFO:     Application startup complete.
```
before sending requests. The first startup takes 10–30 s while the pyannote model loads.

### Check health

```bash
curl http://127.0.0.1:8765/health
# {"status":"ok","model_loaded":true}
```

### HTTP API

#### `GET /health`

Returns daemon status.

```json
{"status": "ok", "model_loaded": true}
```

Returns `{"status": "starting", "model_loaded": false}` while the model is still loading, or HTTP 503 if not yet initialized.

---

#### `POST /analyze`

Run voice analysis on a `.whisper` file. Returns match results and suggestions for each generic speaker — **does not modify the file**.

```bash
curl -X POST http://127.0.0.1:8765/analyze \
  -H "Content-Type: application/json" \
  -d '{"whisper_path": "/abs/path/to/file.whisper"}'
```

Response:

```json
{
  "speakers": [
    {
      "speaker_uuid": "3F2A1B...",
      "display_name": "Speaker 1",
      "best_match": "Alice Smith",
      "score": 0.831,
      "action": "auto"
    },
    {
      "speaker_uuid": "7C4D2E...",
      "display_name": "Speaker 2",
      "best_match": "Bob Jones",
      "score": 0.612,
      "action": "confirm"
    }
  ],
  "known_speakers": ["Alice Smith", "Bob Jones", "Kevin Tronkowski"]
}
```

`action` values:
| Value | Meaning |
|---|---|
| `auto` | Score ≥ auto_assign threshold — safe to apply without user review |
| `confirm` | Score in confirm range — present to user for confirmation |
| `skip` | Score below confirm threshold — no reliable match found |

---

#### `POST /apply`

Write speaker name assignments back to a `.whisper` file. Modifies the file in-place.

```bash
curl -X POST http://127.0.0.1:8765/apply \
  -H "Content-Type: application/json" \
  -d '{
    "whisper_path": "/abs/path/to/file.whisper",
    "name_map": {
      "3F2A1B...": "Alice Smith",
      "7C4D2E...": "Bob Jones"
    }
  }'
```

Response: `{"status": "ok", "updated": 2}`

---

#### `POST /save-samples`

Save new voice samples to the reference library after speaker assignment. Updates the samples store so the model gets better over time.

```bash
curl -X POST http://127.0.0.1:8765/save-samples \
  -H "Content-Type: application/json" \
  -d '{
    "whisper_path": "/abs/path/to/file.whisper",
    "assignments": [
      {"speaker_id": "3F2A1B...", "name": "Alice Smith"},
      {"speaker_id": "7C4D2E...", "name": "Bob Jones"}
    ]
  }'
```

---

#### `GET /speakers`

List all known speakers in the reference library.

```bash
curl http://127.0.0.1:8765/speakers
# {"speakers": ["Alice Smith", "Bob Jones", "Kevin Tronkowski"]}
```

---

### Typical daemon workflow

```
1. POST /analyze          → get match suggestions
2. User reviews results   → accepts autos, confirms borderlines, fills in unknowns
3. POST /apply            → write assignments to .whisper file
4. POST /save-samples     → update reference library with new voice data
```

---

## All CLI commands

```bash
# Interactive speaker identification (core workflow)
whisper-speaker-id identify --input "path/to/file.whisper"
whisper-speaker-id identify --input file.whisper --dry-run        # preview only

# Non-interactive analysis (outputs JSON matching /analyze response)
whisper-speaker-id analyze --input "path/to/file.whisper"
whisper-speaker-id analyze --input "path/to/file.whisper" --json  # machine-readable

# Write name assignments without interactive prompts (CLI fallback for daemon)
whisper-speaker-id apply --input "path/to/file.whisper" \
  --name-map '{"UUID1": "Alice Smith", "UUID2": "Bob Jones"}'

# HTTP daemon server
whisper-speaker-id serve                    # default port 8765
whisper-speaker-id serve --port 9000        # custom port
whisper-speaker-id serve --host 0.0.0.0    # bind to all interfaces

# Warm the embedding cache (speeds up future runs)
whisper-speaker-id build-cache

# Cache management
whisper-speaker-id cache info               # entry counts and size
whisper-speaker-id cache clear              # delete the cache file

# Config
whisper-speaker-id config show              # print effective configuration
whisper-speaker-id config init              # (re)write example config, backs up existing
```

---

## Finder Quick Action

Install the bundled workflow to right-click any `.whisper` file in Finder:

1. Open `automator/Identify Whisper Speakers.workflow` in Finder
2. Double-click to install (copies to `~/Library/Services/`)
3. Right-click a `.whisper` file → **Quick Actions → Identify Whisper Speakers**

---

## Embedding cache

Embeddings are cached at `~/.cache/whisper-speaker-id/embeddings.pkl`.

| Cache type | Key | Invalidation |
|---|---|---|
| **Segments** | `(file_path, mtime, speaker_id, start_sec)` | File modification |
| **Samples** | `(file_path, mtime)` | File modification |

Run `whisper-speaker-id cache clear` to reclaim space from stale entries.

---

## Thresholds

| Score | Action |
|---|---|
| ≥ 0.75 | Auto-assign |
| 0.50 – 0.74 | Confirm prompt |
| < 0.50 | Manual entry prompt |

Scores in practice: correct auto-assigns range 0.77–0.92; genuine non-matches fall below 0.50.

---

## Obsidian plugin integration

The [obsidean-meeting](https://github.com/ketronkowski/obsidean-meeting) Obsidian plugin uses the daemon mode to perform voice-based speaker identification automatically when processing meeting notes with `.whisper` embeds.

**Setup:**

1. Install the plugin in Obsidian
2. Start the daemon: `~/git/ketronkowski/whisper-speaker-id/.venv/bin/whisper-speaker-id serve`
3. In Obsidian plugin settings → Voice Service, set the binary path to the full venv path:
   ```
   ~/git/ketronkowski/whisper-speaker-id/.venv/bin/whisper-speaker-id
   ```
4. The plugin auto-detects if the daemon is running (health check on port 8765)

The plugin calls `/analyze`, presents a speaker attribution modal for user review, then calls `/apply` and `/save-samples`.

---

## License

MIT
