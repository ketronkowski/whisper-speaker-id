"""TOML config file handling."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "whisper-speaker-id"
CONFIG_FILE = CONFIG_DIR / "config.toml"

DEFAULT_REFERENCES = Path.home() / "Documents" / "Mac Whisper" / "Speaker References"


@dataclass
class Thresholds:
    auto_assign: float = 0.75
    confirm: float = 0.50


@dataclass
class Config:
    huggingface_token: str = ""
    default_references: Path = field(default_factory=lambda: DEFAULT_REFERENCES)
    thresholds: Thresholds = field(default_factory=Thresholds)


def load_config() -> Config:
    """Load config from TOML file and environment variables."""
    config = Config()

    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "rb") as f:
            data = tomllib.load(f)

        config.huggingface_token = data.get("huggingface_token", "")

        if "default_references" in data:
            config.default_references = Path(data["default_references"]).expanduser()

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
default_references = "~/Documents/Mac Whisper/Speaker References"

[thresholds]
auto_assign = 0.75
confirm = 0.50
"""


def write_example_config():
    """Write an example config file if none exists."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_FILE.exists():
        CONFIG_FILE.write_text(EXAMPLE_CONFIG)
        return True
    return False
