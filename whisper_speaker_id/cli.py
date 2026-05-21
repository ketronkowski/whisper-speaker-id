"""Click CLI entrypoint for whisper-speaker-id."""

from __future__ import annotations

import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import click
import numpy as np

from .audio import MIN_SEGMENT_DURATION, extract_segment, load_audio
from .cache import (
    CACHE_FILE,
    clear_cache,
    get_cached_segment,
    load_cache,
    save_cache,
    set_cached_segment,
)
from .config import CONFIG_FILE, load_config, write_example_config
from .matcher import match_speakers
from .whisper_file import (
    extract_audio,
    is_generic_name,
    load_whisper_file,
    update_whisper_file,
)

# ---------------------------------------------------------------------------
# Optional prompt_toolkit — fall back to plain input() if not installed
# ---------------------------------------------------------------------------

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import FuzzyCompleter, WordCompleter
    _PROMPT_TOOLKIT = True
except ImportError:
    _PROMPT_TOOLKIT = False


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


def _fuzzy_prompt(prompt_text: str, choices: list[str], default: str = "") -> str:
    """
    Show an interactive prompt with fuzzy autocomplete for the given choices.

    Returns the entered text (may be empty string if the user cleared the input).
    Falls back to plain input() if prompt_toolkit is not available.
    """
    if _PROMPT_TOOLKIT:
        completer = FuzzyCompleter(WordCompleter(choices, sentence=True))
        session = PromptSession()
        try:
            return session.prompt(prompt_text + ": ", completer=completer, default=default)
        except (KeyboardInterrupt, EOFError):
            return ""
    else:
        raw = input(prompt_text + (f" [{default}]" if default else "") + ": ").strip()
        return raw if raw else default


def _confirm_new_speaker(name: str) -> bool:
    """Ask the user to confirm creating a new speaker directory."""
    click.echo(f"    → New speaker {name!r}. Create? [y/n]: ", nl=False)
    return input().strip().lower() == "y"


def _prompt_confirm(
    display: str,
    suggestion: str,
    score: float,
    known_names: list[str],
) -> str | None:
    """
    Borderline match: accept the suggestion, change it, or skip.

    The prompt pre-fills the suggestion. Clearing it and pressing Enter skips.
    Returns the name to assign, or None to skip.
    """
    click.echo(f"  ? {display!r}  →  {suggestion!r}  (score={score:.3f})")
    result = _fuzzy_prompt("    Accept, change, or clear to skip", known_names, default=suggestion)
    result = result.strip()
    if not result:
        return None
    if result not in known_names and result not in ("Unknown",):
        if not _confirm_new_speaker(result):
            return None
    return result


def _prompt_no_match(
    display: str,
    score: float,
    known_names: list[str],
) -> str | None:
    """
    No match: type a name, 'u' for Unknown, or leave empty to skip.

    Returns the name to assign, or None to skip.
    """
    choices = known_names + ["Unknown"]
    click.echo(f"  ✗ {display!r}  (no match, score={score:.3f})")
    result = _fuzzy_prompt("    Type name, u=Unknown, or empty to skip", choices, default="")
    result = result.strip()
    if not result:
        return None
    if result.lower() == "u":
        return "Unknown"
    if result not in known_names:
        if not _confirm_new_speaker(result):
            return None
    return result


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
    "--drop-zone", "drop_zone_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder to scan for incoming .whisper reference files (uses config default if omitted).",
)
@click.option(
    "--samples-dir", "samples_dir_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder where speaker sample M4As are stored (uses config default if omitted).",
)
@click.option("--dry-run", is_flag=True, help="Show what would change without writing.")
def identify(input_path: Path, drop_zone_path: Optional[Path], samples_dir_path: Optional[Path], dry_run: bool):
    """Identify generic speakers in a .whisper file and write real names back."""
    cfg = load_config()
    hf_token = _require_token(cfg)

    drop_zone = drop_zone_path or cfg.drop_zone
    samples_dir = samples_dir_path or cfg.samples_dir

    if not drop_zone.exists():
        click.echo(f"Warning: drop zone folder not found: {drop_zone}", err=True)

    # Auto-migrate any new .whisper reference files and move stray speaker subdirs
    from .samples import extract_speaker_samples, load_reference_embeddings, migrate_whisper_refs
    migrate_whisper_refs(drop_zone, samples_dir)

    click.echo("Loading embedding model…")
    from .embeddings import load_model
    inference = load_model(hf_token)

    cache = load_cache()

    # Load reference embeddings from speaker directories
    click.echo("\nLoading reference embeddings…")
    reference_embeddings = load_reference_embeddings(samples_dir, inference, cache)

    if not reference_embeddings:
        click.echo(
            f"Error: no speaker directories with .m4a samples found in {samples_dir}.\n"
            "Run 'whisper-speaker-id build-cache' after placing reference files.",
            err=True,
        )
        sys.exit(1)

    click.echo(f"Known speakers ({len(reference_embeddings)}): {', '.join(sorted(reference_embeddings))}")

    # Target file
    click.echo(f"\nEmbedding unknown speakers in {input_path.name}…")
    target_wfile = load_whisper_file(input_path)

    generic_speakers = [s for s in target_wfile.speakers if is_generic_name(s.name)]
    if not generic_speakers:
        click.echo("No generic speakers found — nothing to do.")
        save_cache(cache)
        return

    if not target_wfile.audio_name:
        click.echo(f"Error: no audio entry in {input_path.name}", err=True)
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = extract_audio(input_path, target_wfile.audio_name, Path(tmpdir))

        # Group segments by speaker
        seg_by_speaker: dict[str, list] = defaultdict(list)
        for seg in target_wfile.segments:
            if seg.speaker_id:
                seg_by_speaker[seg.speaker_id].append(seg)

        # Embed each generic speaker
        target_embeddings: dict[str, np.ndarray] = {}
        for speaker in generic_speakers:
            seg_embeddings: list[np.ndarray] = []
            for seg in seg_by_speaker.get(speaker.id, []):
                if seg.duration < MIN_SEGMENT_DURATION:
                    continue
                cached = get_cached_segment(cache, input_path, speaker.id, seg.start)
                if cached is not None:
                    seg_embeddings.append(cached)
                    continue
                try:
                    waveform, sr = extract_segment(audio_path, seg.start, seg.end)
                    from .embeddings import compute_embedding
                    emb = compute_embedding(inference, waveform, sr)
                    set_cached_segment(cache, input_path, speaker.id, seg.start, emb)
                    seg_embeddings.append(emb)
                except Exception as exc:
                    click.echo(
                        f"  Warning: embedding {speaker.name} @{seg.start:.1f}s: {exc}",
                        err=True,
                    )
            if seg_embeddings:
                target_embeddings[speaker.id] = np.mean(seg_embeddings, axis=0)

        save_cache(cache)

        if not target_embeddings:
            click.echo("Warning: could not compute embeddings for any speaker.", err=True)
            return

        # Match and assign
        display_names = {s.id: s.name for s in target_wfile.speakers}
        results = match_speakers(
            target_embeddings,
            display_names,
            reference_embeddings,
            auto_threshold=cfg.thresholds.auto_assign,
            confirm_threshold=cfg.thresholds.confirm,
        )

        known_names = sorted(reference_embeddings.keys())
        name_map: dict[str, str] = {}

        click.echo()
        for result in results:
            if result.action == "skip" or result.best_name is None:
                chosen = _prompt_no_match(result.unknown_display_name, result.score, known_names)
            elif result.action == "auto":
                click.echo(
                    f"  ✓ {result.unknown_display_name!r}  →  {result.best_name!r}"
                    f"  (score={result.score:.3f})"
                )
                chosen = result.best_name
            elif result.action == "confirm":
                chosen = _prompt_confirm(
                    result.unknown_display_name, result.best_name, result.score, known_names
                )
            else:
                chosen = None

            if chosen:
                name_map[result.unknown_speaker_id] = chosen
                # Add newly-named speakers to the completion list for subsequent prompts
                if chosen not in known_names:
                    known_names.append(chosen)

        if not name_map:
            click.echo("\nNo speakers updated.")
            return

        # Save samples for each assigned speaker (before writing the file)
        if not dry_run:
            click.echo(f"\nSaving speaker samples to references…")
            for speaker_id, assigned_name in name_map.items():
                segs = seg_by_speaker.get(speaker_id, [])
                saved = extract_speaker_samples(assigned_name, segs, audio_path, samples_dir)
                if saved:
                    click.echo(f"  {assigned_name!r}: saved {len(saved)} sample(s)")

        # Write names back to the .whisper file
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
    "--drop-zone", "drop_zone_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder to scan for incoming .whisper reference files.",
)
@click.option(
    "--samples-dir", "samples_dir_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder where speaker sample M4As are stored.",
)
def build_cache(drop_zone_path: Optional[Path], samples_dir_path: Optional[Path]):
    """Pre-build (or refresh) the embedding cache for all reference speaker samples."""
    cfg = load_config()
    hf_token = _require_token(cfg)

    drop_zone = drop_zone_path or cfg.drop_zone
    samples_dir = samples_dir_path or cfg.samples_dir

    if not drop_zone.exists():
        click.echo(f"Warning: drop zone folder not found: {drop_zone}", err=True)

    from .samples import load_reference_embeddings, migrate_whisper_refs
    migrate_whisper_refs(drop_zone, samples_dir)

    click.echo("Loading embedding model…")
    from .embeddings import load_model
    inference = load_model(hf_token)

    cache = load_cache()

    click.echo("\nBuilding cache for speaker directories…")
    ref_embeddings = load_reference_embeddings(samples_dir, inference, cache)
    save_cache(cache)

    if ref_embeddings:
        click.echo(
            f"Cache saved ({len(ref_embeddings)} speaker(s)) to {CACHE_FILE}\n"
            f"Speakers: {', '.join(sorted(ref_embeddings))}"
        )
    else:
        click.echo(f"No speaker directories found in {samples_dir}.")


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
    samples = data.get("samples", {})
    click.echo(f"Cache file : {CACHE_FILE}")
    click.echo(f"Segments   : {len(segments)}")
    click.echo(f"Samples    : {len(samples)}")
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
    click.echo(f"Config file   : {CONFIG_FILE}")
    click.echo(f"HF token      : {token_display}")
    click.echo(f"Drop zone     : {cfg.drop_zone}")
    click.echo(f"Samples dir   : {cfg.samples_dir}")
    click.echo(f"Auto-assign ≥ : {cfg.thresholds.auto_assign}")
    click.echo(f"Confirm ≥     : {cfg.thresholds.confirm}")


@config.command("init")
def config_init():
    """Write a fresh example config file (backs up any existing config to config.toml.bak)."""
    from .config import CONFIG_FILE as _cf
    backup = _cf.with_suffix(".toml.bak")
    had_existing = _cf.exists()
    write_example_config()
    if had_existing:
        click.echo(f"Backed up old config to {backup}")
    click.echo(f"Written new config to {CONFIG_FILE}")
    click.echo("Edit it to add your HuggingFace token.")
