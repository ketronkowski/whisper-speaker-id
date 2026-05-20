"""
Speaker sample management — extraction, migration, and directory-based reference loading.

Speaker reference structure:
    {refs_dir}/
        Kevin Tronkowski/
            sample_001.m4a
            sample_002.m4a
        Alice Smith/
            sample_001.m4a
"""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .audio import MIN_SEGMENT_DURATION, extract_segment, load_full_audio, save_segment
from .cache import get_cached_sample, set_cached_sample
from .whisper_file import Segment, extract_audio, is_generic_name, load_whisper_file

SAMPLE_MIN_DURATION = 2.0   # seconds — minimum segment length to qualify as a sample
SAMPLE_MAX_COUNT = 10        # maximum samples to extract per speaker per source file


def extract_speaker_samples(
    speaker_name: str,
    segments: list[Segment],
    audio_path: Path,
    refs_dir: Path,
) -> list[Path]:
    """
    Extract audio samples for a speaker and save them to {refs_dir}/{speaker_name}/.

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

    speaker_dir = refs_dir / speaker_name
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


def migrate_whisper_refs(refs_dir: Path) -> None:
    """
    Auto-migrate any .whisper reference files in refs_dir to the speaker directory structure.

    For each .whisper file found:
    - Named (non-generic) speakers → top segments extracted and saved as M4A clips
    - The .whisper file is deleted once its speakers are processed

    No-ops if there are no .whisper files.
    """
    import click

    whisper_files = sorted(refs_dir.glob("*.whisper"))
    if not whisper_files:
        return

    click.echo(f"\nMigrating {len(whisper_files)} reference file(s) to speaker directories…")

    for wpath in whisper_files:
        click.echo(f"  Migrating: {wpath.name}")
        try:
            wfile = load_whisper_file(wpath)
        except Exception as exc:
            click.echo(f"    Warning: could not read {wpath.name}: {exc}", err=True)
            continue

        named_speakers = [s for s in wfile.speakers if not is_generic_name(s.name)]
        if not named_speakers:
            click.echo(f"    No named speakers — skipping (file kept)")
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
                speaker_dir = refs_dir / speaker.name
                existing = len(list(speaker_dir.glob("sample_*.m4a"))) if speaker_dir.exists() else 0
                if existing >= SAMPLE_MAX_COUNT:
                    click.echo(f"    {speaker.name}: already has {existing} samples, skipping")
                    continue

                segs = seg_by_speaker.get(speaker.id, [])
                saved = extract_speaker_samples(speaker.name, segs, audio_path, refs_dir)
                click.echo(f"    {speaker.name}: saved {len(saved)} sample(s)")

        wpath.unlink()
        click.echo(f"  ✓ Migrated and removed {wpath.name}")


def load_reference_embeddings(
    refs_dir: Path,
    inference,
    cache: dict,
) -> dict[str, np.ndarray]:
    """
    Load speaker embeddings from the directory structure under refs_dir.

    Each subdirectory name = speaker name.
    Each .m4a file inside = one sample to embed independently.
    Returns {speaker_name: average_embedding}.
    """
    import click
    from .embeddings import compute_embedding

    speaker_dirs = sorted(d for d in refs_dir.iterdir() if d.is_dir())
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
