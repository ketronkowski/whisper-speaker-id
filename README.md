# whisper-speaker-id

Automatically identify speakers in [MacWhisper](https://goodsnooze.gumroad.com/l/macwhisper) transcripts using voice embeddings.

MacWhisper diarizes recordings but labels speakers generically ("Speaker 1", "Speaker 2", etc.).
`whisper-speaker-id` compares each unknown speaker's voice against a reference library of labeled M4A clips
and writes real names back into the `.whisper` file — in place, without re-transcribing.

---

## How it works

1. **Drop zone** — you place labeled `.whisper` reference files in a watched folder
2. **Migration** — on every run, new reference files are unpacked: top voice segments per speaker are saved as standalone M4A clips in the samples store
3. **Embeddings** — [pyannote/embedding](https://huggingface.co/pyannote/embedding) computes a 512-dim voice fingerprint for every speaker segment in the target file
4. **Matching** — cosine similarity finds the closest reference speaker for each unknown voice
5. **Thresholds** — high-confidence matches are applied automatically; borderline matches prompt for confirmation with fuzzy autocomplete; poor matches can be typed manually or marked Unknown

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
pipx install git+https://github.com/kevin-tronkowski_hpeprod/whisper-speaker-id.git
```

### Local development

```bash
git clone https://github.com/kevin-tronkowski_hpeprod/whisper-speaker-id.git
cd whisper-speaker-id
pip install -e .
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

Copy any `.whisper` file where you have **already labeled all speakers with their real names** into your drop zone folder:

```
~/Documents/Mac Whisper/Speaker References/
    2024-01-team-standup.whisper    ← must have real names set in MacWhisper
```

On first run, the tool extracts up to 10 voice clips per speaker and saves them to `~/.whisper-speaker-id/`. The `.whisper` file stays in the drop zone (its SHA-256 hash is recorded so it won't be re-processed).

---

## Usage

### Identify speakers in a recording

```bash
whisper-speaker-id identify \
  --input "/Users/kevin/Documents/Mac Whisper/Meeting Transcripts/2025-05-20 standup.whisper"
```

Sample session output:

```
Migrating 1 new reference file(s) to speaker directories…
  Processing: 2024-01-standup.whisper
    Alice Smith: saved 10 sample(s)
    Bob Jones: saved 8 sample(s)
  ✓ Processed (kept in drop zone)

Loading embedding model…
Loading reference embeddings…
Known speakers (2): Alice Smith, Bob Jones

Embedding unknown speakers in 2025-05-20 standup.whisper…

  ✓ 'Speaker 1'  →  'Alice Smith'  (score=0.831)
  ✓ 'Speaker 2'  →  'Bob Jones'    (score=0.779)
  ? 'Speaker 3'  →  'Alice Smith'  (score=0.612)
    Accept, change, or clear to skip: _     ← fuzzy autocomplete dropdown

Saving speaker samples to references…
  'Alice Smith': saved 10 sample(s)
  'Bob Jones': saved 10 sample(s)

Updating 3 speaker(s) in 2025-05-20 standup.whisper…
Done.
```

### Interactive prompts

| Situation | Behavior |
|---|---|
| Score ≥ 0.75 | Auto-assigned — no prompt |
| Score 0.50–0.74 | Prompt pre-fills the suggestion; press Enter to accept, delete and Enter to skip |
| Score < 0.50 | Empty prompt; type to fuzzy-filter known names, `u` = Unknown, Enter = skip |
| Any typed name not in known list | "New speaker X — confirm? [y/n]" before creating a directory |

The fuzzy autocomplete uses `prompt_toolkit` and shows a live dropdown as you type. Falls back to plain `input()` if `prompt_toolkit` is unavailable.

### All commands

```bash
# Identify speakers (core workflow)
whisper-speaker-id identify --input "path/to/file.whisper"

# Override defaults for this run
whisper-speaker-id identify --input file.whisper \
  --drop-zone ~/other-refs/ \
  --samples-dir ~/other-samples/

# Preview changes without writing
whisper-speaker-id identify --input file.whisper --dry-run

# Pre-build the embedding cache (warms cache for all known speakers)
whisper-speaker-id build-cache
whisper-speaker-id build-cache --drop-zone ~/refs/ --samples-dir ~/.wsi/

# Cache management
whisper-speaker-id cache info    # show entry counts and size
whisper-speaker-id cache clear   # delete the cache file

# Config
whisper-speaker-id config show   # print effective configuration
whisper-speaker-id config init   # (re)write example config, backs up existing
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

Stale entries (e.g. from deleted reference files) are harmless but waste space. Run `whisper-speaker-id cache clear` to reclaim it.

---

## Thresholds

| Score | Action |
|---|---|
| ≥ 0.75 | Auto-assign |
| 0.50 – 0.74 | Confirm prompt |
| < 0.50 | Manual entry prompt |

Scores observed in practice: correct auto-assigns range 0.77–0.92; genuine non-matches fall below 0.50.

---

## License

MIT

