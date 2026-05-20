# whisper-speaker-id

Automatically identify speakers in [MacWhisper](https://goodsnooze.gumroad.com/l/macwhisper) transcripts.

MacWhisper diarizes recordings but labels speakers generically ("Speaker 1", "Speaker 2", etc.).
This tool compares each unknown speaker's voice against a reference corpus of already-identified
`.whisper` files and writes the real names back into the file.

---

## How it works

1. **Reference corpus** — a folder of `.whisper` files you've already labeled with real names.
2. **Embeddings** — [pyannote/embedding](https://huggingface.co/pyannote/embedding) computes a
   512-dim voice fingerprint for every speaker segment.
3. **Matching** — cosine similarity finds the closest reference speaker.
4. **Thresholds** — high-confidence matches are applied automatically; borderline matches ask for
   confirmation; poor matches are left alone.

---

## Prerequisites

- Python ≥ 3.11
- [ffmpeg](https://ffmpeg.org) on your `PATH` (required by pydub for M4A decoding)
- A free HuggingFace account with access to the pyannote/embedding model

### Accept the model license

1. Log in at <https://huggingface.co>
2. Visit <https://huggingface.co/pyannote/embedding> and accept the user conditions
3. Create an access token at <https://huggingface.co/settings/tokens>

---

## Installation

```bash
# Install ffmpeg (once)
brew install ffmpeg

# Install whisper-speaker-id
pip install git+https://github.com/ktronkowski/whisper-speaker-id.git
# or, for local development:
cd ~/git/whisper-speaker-id && pip install -e .
```

---

## Configuration

```bash
# Create an example config file
whisper-speaker-id config init
```

Edit `~/.config/whisper-speaker-id/config.toml`:

```toml
huggingface_token = "hf_YOUR_TOKEN_HERE"
default_references = "~/Documents/Mac Whisper/Speaker References"

[thresholds]
auto_assign = 0.75   # score ≥ this → apply automatically
confirm    = 0.50    # score in [confirm, auto_assign) → ask for confirmation
```

You can also set the token via environment variable (overrides the config file):

```bash
export HUGGINGFACE_TOKEN=hf_...
```

---

## Usage

### Set up the reference corpus

Copy (or symlink) a handful of `.whisper` files where you have already labeled all speakers with
their real names into the references folder:

```
~/Documents/Mac Whisper/Speaker References/
  meeting-2024-01.whisper   (Alice, Bob, Charlie)
  podcast-ep42.whisper      (Alice, Dave)
  ...
```

The more reference material per person, the better the match quality.

### Identify speakers in a new recording

```bash
whisper-speaker-id identify --input "Meeting 2025-05-20.whisper"
```

The tool will print each match and its confidence score, apply auto-assigned names, and prompt for
borderline matches:

```
Known speakers: Alice, Bob, Charlie, Dave

  ✓ 'Speaker 1'  →  'Alice'  (score=0.831)
  ? 'Speaker 2'  →  'Bob'    (score=0.612) — accept? [y/N]:
  ✗ 'Speaker 3'  →  (no match, score=0.341)

Updating 1 speaker(s) in Meeting 2025-05-20.whisper…
Done.
```

### Other commands

```bash
# Explicit references folder
whisper-speaker-id identify --input "Meeting.whisper" --references ~/my-refs/

# Preview changes without writing
whisper-speaker-id identify --input "Meeting.whisper" --dry-run

# Pre-build the embedding cache (speeds up subsequent runs)
whisper-speaker-id build-cache

# Cache management
whisper-speaker-id cache info
whisper-speaker-id cache clear

# Config
whisper-speaker-id config show
whisper-speaker-id config init
```

---

## Finder Quick Action (Automator)

Install the bundled workflow to right-click any `.whisper` file in Finder and run identification
directly:

1. Open `automator/Identify Whisper Speakers.workflow` in Finder
2. Double-click to install (or copy to `~/Library/Services/`)
3. Right-click a `.whisper` file → **Quick Actions → Identify Whisper Speakers**

---

## Embedding cache

Segment-level embeddings are cached at `~/.cache/whisper-speaker-id/embeddings.pkl`, keyed by
`(file_path, mtime, speaker_id, start_time)`.  A changed file invalidates only its own entries.

---

## Thresholds

| Score | Action |
|---|---|
| ≥ 0.75 | Auto-assign name |
| 0.50 – 0.74 | Ask for confirmation |
| < 0.50 | Leave unchanged |

Thresholds are configurable in `~/.config/whisper-speaker-id/config.toml`.

---

## License

MIT
