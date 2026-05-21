"""TOML config file handling."""

from __future__ import annotations

import os
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "whisper-speaker-id"
CONFIG_FILE = CONFIG_DIR / "config.toml"

DEFAULT_DROP_ZONE = Path.home() / "Documents" / "Mac Whisper" / "Speaker References"
DEFAULT_SAMPLES_DIR = Path.home() / ".whisper-speaker-id"


@dataclass
class Thresholds:
    auto_assign: float = 0.75
    confirm: float = 0.50


@dataclass
class Config:
    huggingface_token: str = ""
    drop_zone: Path = field(default_factory=lambda: DEFAULT_DROP_ZONE)
    samples_dir: Path = field(default_factory=lambda: DEFAULT_SAMPLES_DIR)
    thresholds: Thresholds = field(default_factory=Thresholds)


def load_config() -> Config:
    """Load config from TOML file and environment variables."""
    config = Config()

    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "rb") as f:
            data = tomllib.load(f)

        config.huggingface_token = data.get("huggingface_token", "")

        if "drop_zone" in data:
            config.drop_zone = Path(data["drop_zone"]).expanduser()

        if "samples_dir" in data:
            config.samples_dir = Path(data["samples_dir"]).expanduser()

        # Backwards compatibility: old 'default_references' key
        if "default_references" in data:
            import click
            click.echo(
                "Warning: config key 'default_references' is deprecated.\n"
                "  Rename it to 'drop_zone' in your config.toml.\n"
                f"  Using it as 'drop_zone' for now. Config: {CONFIG_FILE}",
                err=True,
            )
            if "drop_zone" not in data:
                config.drop_zone = Path(data["default_references"]).expanduser()

        if "thresholds" in data:
            t = data["thresholds"]
            config.thresholds = Thresholds(
                auto_assign=t.get("auto_assign", 0.75),
                confirm=t.get("confirm", 0.50),
            )

    # Environment variable overrides config file
    env_token = os.environ.get("HUGGINGFACE_TOKEN", "")
    if env_token:
        config.huggingface_token = env_token

    return config


EXAMPLE_CONFIG = """\
huggingface_token = "hf_YOUR_TOKEN_HERE"

# Drop zone: place .whisper files here to have speaker samples extracted automatically.
drop_zone = "~/Documents/Mac Whisper/Speaker References"

# Samples store: speaker subdirectories with M4A reference clips live here.
samples_dir = "~/.whisper-speaker-id"

[thresholds]
auto_assign = 0.75
confirm = 0.50
"""


def write_example_config() -> bool:
    """
    Write an example config file.

    If a config already exists it is backed up to config.toml.bak and replaced.
    Returns True if a file was written, False if write was skipped.
    """
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_FILE.exists():
        backup = CONFIG_FILE.with_suffix(".toml.bak")
        shutil.copy2(CONFIG_FILE, backup)
        CONFIG_FILE.write_text(EXAMPLE_CONFIG)
        return True
    CONFIG_FILE.write_text(EXAMPLE_CONFIG)
    return True
