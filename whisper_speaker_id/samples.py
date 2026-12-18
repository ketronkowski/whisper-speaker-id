"""
Speaker sample management — extraction, migration, and directory-based reference loading.

Speaker sample structure (samples_dir):
    ~/.whisper-speaker-id/
        Kevin Tronkowski/
            sample_001.m4a
            sample_002.m4a
        Alice Smith/
            sample_001.m4a
        .processed.json          ← SHA-256 hashes of migrated .whisper files

Drop zone (drop_zone):
    ~/Documents/Mac Whisper/Speaker References/
        meeting.whisper          ← drop files here; they stay but are marked processed
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .audio import MIN_SEGMENT_DURATION, extract_segment, load_full_audio, save_segment
from .cache import get_cached_sample, set_cached_sample
from .whisper_file import Segment, extract_audio, is_generic_name, load_whisper_file

SAMPLE_MIN_DURATION = 2.0   # seconds — minimum segment length to qualify as a sample
SAMPLE_MAX_COUNT = 10        # maximum samples to extract per speaker per source file

_PROCESSED_FILE = ".processed.json"


# ---------------------------------------------------------------------------
# Hash tracking for processed .whisper files
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_processed_hashes(samples_dir: Path) -> set[str]:
    """Load the set of SHA-256 hashes of already-processed .whisper files."""
    hashes_file = samples_dir / _PROCESSED_FILE
    if hashes_file.exists():
        try:
            return set(json.loads(hashes_file.read_text()))
        except Exception:
            return set()
    return set()


def save_processed_hashes(samples_dir: Path, hashes: set[str]) -> None:
    """Persist the set of processed-file hashes to disk."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / _PROCESSED_FILE).write_text(json.dumps(sorted(hashes), indent=2))


# ---------------------------------------------------------------------------
# Sample extraction
# ---------------------------------------------------------------------------


def extract_speaker_samples(
    speaker_name: str,
    segments: list[Segment],
    audio_path: Path,
    samples_dir: Path,
) -> list[Path]:
    """
    Extract audio samples for a speaker and save them to {samples_dir}/{speaker_name}/.

    Chooses the top SAMPLE_MAX_COUNT segments by duration (≥ SAMPLE_MIN_DURATION).
    Appends to any existing samples in the directory rather than replacing them.

    Returns the list of newly-saved file paths.
    """
    eligible = sorted(
        [s for s in segments if s.duration >= SAMPLE_MIN_DURATION],
        key=lambda s: s.duration,
        reverse=True,
    )[:SAMPLE_MAX_COUNT]

    if not eligible:
        return []

    speaker_dir = samples_dir / speaker_name
    speaker_dir.mkdir(parents=True, exist_ok=True)

    # Continue numbering from whatever is already there
    existing_count = len(list(speaker_dir.glob("sample_*.m4a")))
    saved: list[Path] = []

    for i, seg in enumerate(eligible):
        dest = speaker_dir / f"sample_{existing_count + i + 1:03d}.m4a"
        try:
            save_segment(audio_path, seg.start, seg.end, dest)
            saved.append(dest)
        except Exception as exc:
            import click
            click.echo(
                f"  Warning: could not save sample {dest.name} for {speaker_name!r}: {exc}",
                err=True,
            )

    return saved


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------


def _move_speaker_subdirs(drop_zone: Path, samples_dir: Path) -> None:
    """
    Move any speaker subdirectories from drop_zone to samples_dir.

    A directory is treated as a speaker dir if it contains at least one *.m4a file.
    Called once at migration time so the drop zone only contains .whisper files.
    """
    import click

    moved_any = False
    for entry in sorted(drop_zone.iterdir()):
        if not entry.is_dir():
            continue
        if not any(entry.glob("*.m4a")):
            continue

        dest = samples_dir / entry.name
        if dest.exists():
            # Merge: move individual samples that don't already exist at dest
            existing_count = len(list(dest.glob("sample_*.m4a")))
            for src_sample in sorted(entry.glob("sample_*.m4a")):
                existing_count += 1
                new_dest = dest / f"sample_{existing_count:03d}.m4a"
                shutil.move(str(src_sample), new_dest)
            entry.rmdir()  # remove now-empty dir
        else:
            samples_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(entry), dest)

        click.echo(f"  Moved speaker dir: {entry.name!r} → {dest}")
        moved_any = True

    if moved_any:
        click.echo()


def migrate_whisper_refs(drop_zone: Path, samples_dir: Path) -> None:
    """
    Auto-migrate .whisper reference files from the drop zone to the samples store.

    On each call:
    1. Any speaker subdirectories in drop_zone are moved to samples_dir first.
    2. For each .whisper file in drop_zone whose SHA-256 is NOT in .processed.json:
       - Named (non-generic) speakers → top segments extracted as M4A clips
       - File is kept in drop_zone; its hash is recorded in {samples_dir}/.processed.json
    3. Already-processed files (hash match) are silently skipped.

    No-ops if there are no unprocessed .whisper files.
    """
    import click

    if not drop_zone.exists():
        return

    # Phase 1: move any speaker subdirs that ended up in the drop zone
    _move_speaker_subdirs(drop_zone, samples_dir)

    whisper_files = sorted(drop_zone.glob("*.whisper"))
    if not whisper_files:
        return

    processed = load_processed_hashes(samples_dir)
    new_hashes: set[str] = set()
    files_to_process = []

    for wpath in whisper_files:
        h = file_sha256(wpath)
        if h in processed:
            continue
        files_to_process.append((wpath, h))

    if not files_to_process:
        return

    click.echo(f"\nMigrating {len(files_to_process)} new reference file(s) to speaker directories…")

    for wpath, h in files_to_process:
        click.echo(f"  Processing: {wpath.name}")
        try:
            wfile = load_whisper_file(wpath)
        except Exception as exc:
            click.echo(f"    Warning: could not read {wpath.name}: {exc}", err=True)
            continue

        named_speakers = [s for s in wfile.speakers if not is_generic_name(s.name)]
        if not named_speakers:
            click.echo(f"    No named speakers — marking as processed")
            new_hashes.add(h)
            continue

        if not wfile.audio_name:
            click.echo(f"    Warning: no audio entry in {wpath.name} — skipping", err=True)
            continue

        seg_by_speaker: dict[str, list[Segment]] = defaultdict(list)
        for seg in wfile.segments:
            if seg.speaker_id:
                seg_by_speaker[seg.speaker_id].append(seg)

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = extract_audio(wpath, wfile.audio_name, Path(tmpdir))

            for speaker in named_speakers:
                speaker_dir = samples_dir / speaker.name
                existing = len(list(speaker_dir.glob("sample_*.m4a"))) if speaker_dir.exists() else 0
                if existing >= SAMPLE_MAX_COUNT:
                    click.echo(f"    {speaker.name}: already has {existing} samples, skipping")
                    continue

                segs = seg_by_speaker.get(speaker.id, [])
                saved = extract_speaker_samples(speaker.name, segs, audio_path, samples_dir)
                click.echo(f"    {speaker.name}: saved {len(saved)} sample(s)")

        new_hashes.add(h)
        click.echo(f"  ✓ Processed {wpath.name} (kept in drop zone)")

    if new_hashes:
        save_processed_hashes(samples_dir, processed | new_hashes)


# ---------------------------------------------------------------------------
# Deletion — "forget" a misidentified speaker's reference profile
# ---------------------------------------------------------------------------


def delete_speaker_samples(speaker_name: str, samples_dir: Path) -> int:
    """
    Permanently delete all stored voice samples for `speaker_name` from
    {samples_dir}/{speaker_name}/, forgetting the reference profile entirely
    (it will be re-learned from scratch the next time it's confirmed).

    Returns the number of .m4a sample files that were deleted (0 if the
    speaker had no samples directory — not an error, just a no-op).

    Raises ValueError if `speaker_name` looks like a path-traversal attempt
    (contains "/", "\\", or "..") rather than a plain speaker name.
    """
    if not speaker_name or "/" in speaker_name or "\\" in speaker_name or ".." in speaker_name:
        raise ValueError(f"Invalid speaker name: {speaker_name!r}")

    speaker_dir = samples_dir / speaker_name
    if not speaker_dir.exists() or not speaker_dir.is_dir():
        return 0

    deleted = len(list(speaker_dir.glob("*.m4a")))
    shutil.rmtree(speaker_dir)
    return deleted


# ---------------------------------------------------------------------------
# Reference embedding loading
# ---------------------------------------------------------------------------


def load_reference_embeddings(
    samples_dir: Path,
    inference,
    cache: dict,
) -> dict[str, np.ndarray]:
    """
    Load speaker embeddings from the speaker subdirectory structure under samples_dir.

    Each subdirectory name = speaker name.
    Each .m4a file in the subdirectory = one sample to embed independently.
    Returns {speaker_name: average_embedding}.
    """
    import click
    from .embeddings import compute_embedding

    if not samples_dir.exists():
        return {}

    speaker_dirs = sorted(
        d for d in samples_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    if not speaker_dirs:
        return {}

    result: dict[str, np.ndarray] = {}

    for speaker_dir in speaker_dirs:
        speaker_name = speaker_dir.name
        samples = sorted(speaker_dir.glob("*.m4a"))
        if not samples:
            continue

        embeddings: list[np.ndarray] = []
        for sample_path in samples:
            cached = get_cached_sample(cache, sample_path)
            if cached is not None:
                embeddings.append(cached)
                continue

            try:
                waveform, sr = load_full_audio(sample_path)
                emb = compute_embedding(inference, waveform, sr)
                set_cached_sample(cache, sample_path, emb)
                embeddings.append(emb)
            except Exception as exc:
                click.echo(
                    f"  Warning: could not embed {sample_path.name} "
                    f"for {speaker_name!r}: {exc}",
                    err=True,
                )

        if embeddings:
            result[speaker_name] = np.mean(embeddings, axis=0)

    return result


