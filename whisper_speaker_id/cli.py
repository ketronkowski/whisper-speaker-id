"""Click CLI entrypoint for whisper-speaker-id."""

from __future__ import annotations

import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Optional

import click
import numpy as np

from .analyze import analyze_whisper_file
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

        # Analyze the target file
        click.echo(f"\nEmbedding unknown speakers in {input_path.name}…")

        def _on_progress(msg: str) -> None:
            click.echo(msg)

        matches, display_names, seg_by_speaker = analyze_whisper_file(
            input_path=input_path,
            inference=inference,
            cache=cache,
            reference_embeddings=reference_embeddings,
            auto_threshold=cfg.thresholds.auto_assign,
            confirm_threshold=cfg.thresholds.confirm,
            on_progress=_on_progress,
        )

        if not matches:
            click.echo("No generic speakers found — nothing to do.")
            return

        known_names = sorted(reference_embeddings.keys())
        name_map: dict[str, str] = {}

        click.echo()
        for result in matches:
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
            with tempfile.TemporaryDirectory() as tmpdir:
                target_wfile = load_whisper_file(input_path)
                if target_wfile.audio_name:
                    audio_path = extract_audio(input_path, target_wfile.audio_name, Path(tmpdir))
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


# ---------------------------------------------------------------------------
# analyze command — non-interactive, JSON output (for Obsidian plugin integration)
# ---------------------------------------------------------------------------


@main.command("analyze")
@click.option(
    "--input", "input_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to the target .whisper file.",
)
@click.option(
    "--samples-dir", "samples_dir_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder where speaker sample M4As are stored (uses config default if omitted).",
)
def analyze_cmd(input_path: Path, samples_dir_path: Optional[Path]):
    """Analyze speakers in a .whisper file and output results as JSON (stdout).

    Non-interactive — no prompts. Suitable for scripted integration.
    Output format matches the HTTP API /analyze endpoint.
    """
    cfg = load_config()
    hf_token = _require_token(cfg)

    samples_dir = samples_dir_path or cfg.samples_dir

    from .samples import load_reference_embeddings, migrate_whisper_refs
    from .embeddings import load_model

    migrate_whisper_refs(cfg.drop_zone, samples_dir)

    inference = load_model(hf_token)
    cache = load_cache()
    reference_embeddings = load_reference_embeddings(samples_dir, inference, cache)

    matches, _display_names, _segs = analyze_whisper_file(
        input_path=input_path,
        inference=inference,
        cache=cache,
        reference_embeddings=reference_embeddings,
        auto_threshold=cfg.thresholds.auto_assign,
        confirm_threshold=cfg.thresholds.confirm,
        on_progress=lambda msg: click.echo(msg, err=True),
    )

    output = {
        "speakers": [
            {
                "speaker_uuid": r.unknown_speaker_id,
                "display_name": r.unknown_display_name,
                "best_match": r.best_name,
                "score": round(r.score, 4),
                "action": r.action,
            }
            for r in matches
        ],
        "known_speakers": sorted(reference_embeddings.keys()),
    }

    click.echo(json.dumps(output, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# apply command — write name mappings back to a .whisper file (no ML)
# ---------------------------------------------------------------------------


@main.command("apply")
@click.option(
    "--input", "input_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to the target .whisper file.",
)
@click.option(
    "--name-map", "name_map_json",
    required=True,
    help='JSON object mapping speaker UUIDs to real names, e.g. \'{"uuid1": "Alice", "uuid2": "Bob"}\'',
)
def apply_cmd(input_path: Path, name_map_json: str):
    """Apply speaker name mappings to a .whisper file (no ML — fast).

    name_map is a JSON object: {speaker_uuid: real_name, ...}
    """
    try:
        name_map = json.loads(name_map_json)
    except json.JSONDecodeError as exc:
        click.echo(f"Error: invalid JSON in --name-map: {exc}", err=True)
        sys.exit(1)

    if not isinstance(name_map, dict):
        click.echo("Error: --name-map must be a JSON object", err=True)
        sys.exit(1)

    if not name_map:
        click.echo("No mappings provided — nothing to do.")
        return

    update_whisper_file(input_path, name_map)
    click.echo(f"Updated {len(name_map)} speaker(s) in {input_path.name}.")


# ---------------------------------------------------------------------------
# forget-speaker command — delete a speaker's reference voice samples (no ML)
# ---------------------------------------------------------------------------


@main.command("forget-speaker")
@click.option(
    "--name", "speaker_name",
    required=True,
    help="Reference speaker name whose stored voice samples should be deleted.",
)
@click.option(
    "--samples-dir", "samples_dir_path",
    default=None,
    type=click.Path(path_type=Path),
    help="Folder where speaker sample M4As are stored (uses config default if omitted).",
)
def forget_speaker_cmd(speaker_name: str, samples_dir_path: Optional[Path]):
    """Permanently delete all stored voice samples for a speaker (no ML — fast).

    Fallback for the HTTP DELETE /speakers/{name} endpoint, used by the
    Obsidian plugin's "wipe cache" action when the daemon isn't reachable.
    """
    from .samples import delete_speaker_samples

    cfg = load_config()
    samples_dir = samples_dir_path or cfg.samples_dir

    try:
        deleted = delete_speaker_samples(speaker_name, samples_dir)
    except ValueError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    if deleted == 0:
        click.echo(f"No stored samples found for speaker: {speaker_name}", err=True)
        sys.exit(1)

    click.echo(f"Deleted {deleted} sample(s) for speaker: {speaker_name}")


# ---------------------------------------------------------------------------
# serve command — start the HTTP integration server
# ---------------------------------------------------------------------------


@main.command("serve")
@click.option("--port", default=8765, show_default=True, help="TCP port to listen on.")
@click.option("--host", default="127.0.0.1", show_default=True, help="Host address to bind.")
def serve_cmd(port: int, host: str):
    """Start the HTTP speaker-identification server (for Obsidian plugin integration).

    The server loads the embedding model once at startup and keeps it in memory,
    making repeated analyses fast. Listens on http://{host}:{port}.

    Endpoints:
      GET  /health           — liveness check
      GET  /speakers         — list known reference speakers
      POST /analyze          — identify speakers in a .whisper file
      POST /apply            — write name mappings to a .whisper file
      POST /save-samples     — save voice samples to the reference library
    """
    try:
        import uvicorn
    except ImportError:
        click.echo(
            "Error: uvicorn is required for the serve command.\n"
            "Install it with: pip install uvicorn",
            err=True,
        )
        sys.exit(1)

    click.echo(f"Starting whisper-speaker-id server on http://{host}:{port} …")
    click.echo("Loading embedding model — this may take 10–30 s on first run.")

    uvicorn.run(
        "whisper_speaker_id.server:app",
        host=host,
        port=port,
        log_level="info",
    )

