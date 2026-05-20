"""Click CLI entrypoint for whisper-speaker-id."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Optional

import click
import numpy as np

from .audio import MIN_SEGMENT_DURATION, extract_segment, load_audio
from .cache import (
    get_cached_segment,
    load_cache,
    save_cache,
    set_cached_segment,
    clear_cache,
    CACHE_FILE,
)
from .config import CONFIG_FILE, load_config, write_example_config
from .matcher import match_speakers
from .whisper_file import (
    WhisperFile,
    extract_audio,
    is_generic_name,
    load_whisper_file,
    update_whisper_file,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_token(cfg) -> str:
    """Exit with a helpful message if no HuggingFace token is configured."""
    if not cfg.huggingface_token:
        click.echo(
            "Error: HuggingFace token not set.\n"
            "Set it via:\n"
            "  export HUGGINGFACE_TOKEN=hf_...\n"
            f"  or add it to {CONFIG_FILE}\n\n"
            "You also need to accept the model license at:\n"
            "  https://huggingface.co/pyannote/embedding",
            err=True,
        )
        sys.exit(1)
    return cfg.huggingface_token


def _build_speaker_embeddings(
    whisper_files: list[Path],
    inference,
    cache: dict,
    *,
    named_only: bool = True,
    progress_label: str = "Processing",
) -> dict[str, list[np.ndarray]]:
    """
    Compute per-speaker embeddings across a list of .whisper files.

    Returns {speaker_name_or_id: [embedding, ...]} (list of per-file averages).
    When named_only=True, skip speakers with generic names.
    """
    accumulated: dict[str, list[np.ndarray]] = {}

    for wpath in whisper_files:
        click.echo(f"  {progress_label}: {wpath.name}")
        try:
            wfile = load_whisper_file(wpath)
        except Exception as exc:
            click.echo(f"    Warning: could not read {wpath.name}: {exc}", err=True)
            continue

        if not wfile.audio_name:
            click.echo(f"    Warning: no audio in {wpath.name}, skipping", err=True)
            continue

        # Group segments by speaker_id
        from collections import defaultdict
        seg_by_speaker: dict[str, list] = defaultdict(list)
        for seg in wfile.segments:
            if seg.speaker_id:
                seg_by_speaker[seg.speaker_id].append(seg)

        with tempfile.TemporaryDirectory() as tmpdir:
            audio_path = extract_audio(wpath, wfile.audio_name, Path(tmpdir))
            audio, sample_rate = load_audio(audio_path, wfile.audio_name)

            for speaker in wfile.speakers:
                label = speaker.name if named_only else speaker.id
                if named_only and is_generic_name(speaker.name):
                    continue

                segments = seg_by_speaker.get(speaker.id, [])
                seg_embeddings: list[np.ndarray] = []

                for seg in segments:
                    if seg.duration < MIN_SEGMENT_DURATION:
                        continue

                    cached = get_cached_segment(cache, wpath, speaker.id, seg.start)
                    if cached is not None:
                        seg_embeddings.append(cached)
                        continue

                    try:
                        waveform, sr = extract_segment(audio, seg.start, seg.end)
                        from .embeddings import compute_embedding
                        emb = compute_embedding(inference, waveform, sr)
                        set_cached_segment(cache, wpath, speaker.id, seg.start, emb)
                        seg_embeddings.append(emb)
                    except Exception as exc:
                        click.echo(
                            f"    Warning: embedding failed for {speaker.name} "
                            f"@{seg.start:.1f}s: {exc}",
                            err=True,
                        )

                if seg_embeddings:
                    file_avg = np.mean(seg_embeddings, axis=0)
                    accumulated.setdefault(label, []).append(file_avg)

    return accumulated


def _average_embeddings(accumulated: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    return {name: np.mean(embs, axis=0) for name, embs in accumulated.items() if embs}


# ---------------------------------------------------------------------------
# CLI groups
# ---------------------------------------------------------------------------


def _prompt_confirm(display: str, suggestion: str, score: float) -> str | None:
    """
    For borderline matches: accept suggestion, reject, or type a custom name.

    Returns the name to assign, or None to skip.
    """
    click.echo(
        f"  ? {display!r}  →  {suggestion!r}  (score={score:.3f})"
        f"  [y]es / [n]o / type a name: ",
        nl=False,
    )
    response = input().strip()
    if response.lower() == "y":
        return suggestion
    if response.lower() in ("n", ""):
        return None
    return response  # custom name entered


def _prompt_no_match(display: str, score: float) -> str | None:
    """
    For poor matches: assign 'Unknown', type a custom name, or skip.

    Returns the name to assign, or None to skip.
    """
    click.echo(
        f"  ✗ {display!r}  (no match, score={score:.3f})"
        f"  [u]nknown / type a name / [s]kip: ",
        nl=False,
    )
    response = input().strip()
    if response.lower() == "u":
        return "Unknown"
    if response.lower() in ("s", ""):
        return None
    return response  # custom name entered


@click.group()
@click.version_option()
def main():
    """Identify speakers in MacWhisper .whisper files using voice embeddings."""


# ---------------------------------------------------------------------------
# identify command
# ---------------------------------------------------------------------------


@main.command()
@click.option(
    "--input", "input_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to the target .whisper file.",
)
@click.option(
    "--references",
    "references_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder of already-identified .whisper files (uses config default if omitted).",
)
@click.option("--dry-run", is_flag=True, help="Show what would change without writing.")
def identify(input_path: Path, references_path: Optional[Path], dry_run: bool):
    """Identify generic speakers in a .whisper file and write real names back."""
    cfg = load_config()
    hf_token = _require_token(cfg)

    refs_dir = references_path or cfg.default_references
    if not refs_dir.exists():
        click.echo(f"Error: references folder not found: {refs_dir}", err=True)
        sys.exit(1)

    ref_files = sorted(refs_dir.glob("*.whisper"))
    if not ref_files:
        click.echo(f"Error: no .whisper files found in {refs_dir}", err=True)
        sys.exit(1)

    click.echo(f"Loading embedding model…")
    from .embeddings import load_model
    inference = load_model(hf_token)

    cache = load_cache()

    # --- Phase 1: reference embeddings ---
    click.echo(f"\nBuilding reference embeddings from {len(ref_files)} file(s)…")
    ref_accumulated = _build_speaker_embeddings(
        ref_files, inference, cache, named_only=True, progress_label="reference"
    )
    reference_embeddings = _average_embeddings(ref_accumulated)

    if not reference_embeddings:
        click.echo("Error: no named speakers found in reference files.", err=True)
        sys.exit(1)

    click.echo(f"Known speakers: {', '.join(sorted(reference_embeddings))}")

    # --- Phase 2: target embeddings ---
    click.echo(f"\nEmbedding unknown speakers in {input_path.name}…")
    target_wfile = load_whisper_file(input_path)

    # Only process generic-named speakers
    generic_speakers = [s for s in target_wfile.speakers if is_generic_name(s.name)]
    if not generic_speakers:
        click.echo("No generic speakers found — nothing to do.")
        save_cache(cache)
        return

    target_accumulated = _build_speaker_embeddings(
        [input_path],
        inference,
        cache,
        named_only=False,
        progress_label="target",
    )
    # Filter to only the generic speakers
    generic_ids = {s.id for s in generic_speakers}
    target_embeddings = {
        sid: np.mean(embs, axis=0)
        for sid, embs in target_accumulated.items()
        if sid in generic_ids and embs
    }

    save_cache(cache)

    if not target_embeddings:
        click.echo("Warning: could not compute embeddings for any speaker.", err=True)
        return

    # --- Phase 3: match and assign ---
    display_names = {s.id: s.name for s in target_wfile.speakers}
    results = match_speakers(
        target_embeddings,
        display_names,
        reference_embeddings,
        auto_threshold=cfg.thresholds.auto_assign,
        confirm_threshold=cfg.thresholds.confirm,
    )

    name_map: dict[str, str] = {}

    click.echo()
    for result in results:
        if result.action == "skip" or result.best_name is None:
            chosen = _prompt_no_match(result.unknown_display_name, result.score)
            if chosen:
                name_map[result.unknown_speaker_id] = chosen
            continue

        if result.action == "auto":
            click.echo(
                f"  ✓ {result.unknown_display_name!r}  →  {result.best_name!r}"
                f"  (score={result.score:.3f})"
            )
            name_map[result.unknown_speaker_id] = result.best_name

        elif result.action == "confirm":
            chosen = _prompt_confirm(
                result.unknown_display_name, result.best_name, result.score
            )
            if chosen:
                name_map[result.unknown_speaker_id] = chosen

    if not name_map:
        click.echo("\nNo speakers updated.")
        return

    click.echo(f"\nUpdating {len(name_map)} speaker(s) in {input_path.name}…")
    if not dry_run:
        update_whisper_file(input_path, name_map)
        click.echo("Done.")
    else:
        click.echo("(dry-run: no changes written)")


# ---------------------------------------------------------------------------
# build-cache command
# ---------------------------------------------------------------------------


@main.command("build-cache")
@click.option(
    "--references",
    "references_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder of already-identified .whisper reference files.",
)
def build_cache(references_path: Optional[Path]):
    """Pre-build (or refresh) the embedding cache for all reference files."""
    cfg = load_config()
    hf_token = _require_token(cfg)

    refs_dir = references_path or cfg.default_references
    if not refs_dir.exists():
        click.echo(f"Error: references folder not found: {refs_dir}", err=True)
        sys.exit(1)

    ref_files = sorted(refs_dir.glob("*.whisper"))
    if not ref_files:
        click.echo(f"No .whisper files found in {refs_dir}.")
        return

    click.echo(f"Loading embedding model…")
    from .embeddings import load_model
    inference = load_model(hf_token)

    cache = load_cache()

    click.echo(f"\nBuilding cache for {len(ref_files)} file(s)…")
    _build_speaker_embeddings(ref_files, inference, cache, named_only=True)
    save_cache(cache)
    click.echo(f"Cache saved to {CACHE_FILE}")


# ---------------------------------------------------------------------------
# cache sub-commands
# ---------------------------------------------------------------------------


@main.group()
def cache():
    """Manage the embedding cache."""


@cache.command("clear")
def cache_clear():
    """Delete the embedding cache."""
    clear_cache()
    click.echo("Cache cleared.")


@cache.command("info")
def cache_info():
    """Show cache statistics."""
    data = load_cache()
    segments = data.get("segments", {})
    click.echo(f"Cache file : {CACHE_FILE}")
    click.echo(f"Entries    : {len(segments)}")
    if CACHE_FILE.exists():
        size_mb = CACHE_FILE.stat().st_size / 1_048_576
        click.echo(f"Size       : {size_mb:.1f} MB")


# ---------------------------------------------------------------------------
# config sub-commands
# ---------------------------------------------------------------------------


@main.group()
def config():
    """Manage configuration."""


@config.command("show")
def config_show():
    """Print the current effective configuration."""
    cfg = load_config()
    token_display = "***" if cfg.huggingface_token else "(not set)"
    click.echo(f"Config file        : {CONFIG_FILE}")
    click.echo(f"HuggingFace token  : {token_display}")
    click.echo(f"Default references : {cfg.default_references}")
    click.echo(f"Auto-assign ≥      : {cfg.thresholds.auto_assign}")
    click.echo(f"Confirm ≥          : {cfg.thresholds.confirm}")


@config.command("init")
def config_init():
    """Create an example config file (if none exists)."""
    created = write_example_config()
    if created:
        click.echo(f"Created example config at {CONFIG_FILE}")
        click.echo("Edit it to add your HuggingFace token.")
    else:
        click.echo(f"Config already exists at {CONFIG_FILE}")
