"""Dataclass-based configuration for TorchHarness."""

from __future__ import annotations

import argparse
import json
import yaml
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TrainerConfig:
    """Complete configuration for the Trainer.

    All hyperparameters and settings are defined here with sensible defaults.
    Configs can be loaded from / saved to YAML or JSON, and can generate
    CLI argument parsers automatically.
    """

    # --- Training ---
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"  # adam, adamw, sgd, rmsprop

    # --- Gradient handling ---
    grad_clip_norm: Optional[float] = None
    grad_clip_value: Optional[float] = None
    gradient_accumulation_steps: int = 1

    # --- Mixed precision ---
    mixed_precision: bool = False

    # --- Learning rate scheduling ---
    lr_scheduler: Optional[str] = None  # cosine, linear_warmup, step, cyclic
    lr_warmup_steps: int = 0
    lr_step_size: int = 30
    lr_gamma: float = 0.1
    lr_min: float = 1e-6
    lr_cyclic_base: float = 1e-4
    lr_cyclic_max: float = 1e-2
    lr_cyclic_step_up: int = 2000

    # --- Early stopping ---
    early_stopping: bool = False
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val_loss"
    early_stopping_min_delta: float = 0.0
    early_stopping_mode: str = "min"  # min or max

    # --- Checkpointing ---
    checkpoint_dir: str = "checkpoints"
    save_best: bool = True
    save_every_n_epochs: int = 0  # 0 = disabled
    best_metric: str = "val_loss"
    best_metric_mode: str = "min"  # min or max
    resume_from: Optional[str] = None

    # --- Device / reproducibility ---
    device: str = "auto"  # auto, cuda, mps, cpu
    seed: Optional[int] = 42

    # --- Logging ---
    log_every_n_steps: int = 10
    progress_bar: bool = True

    # --- Data ---
    num_workers: int = 0
    pin_memory: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to a plain dictionary."""
        return asdict(self)

    def save_yaml(self, path: str) -> None:
        """Save config to a YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    def save_json(self, path: str) -> None:
        """Save config to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_yaml(cls, path: str) -> "TrainerConfig":
        """Load config from a YAML file."""
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**{k: v for k, v in data.items() if k in _field_names(cls)})

    @classmethod
    def from_json(cls, path: str) -> "TrainerConfig":
        """Load config from a JSON file."""
        with open(path, "r") as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in _field_names(cls)})

    @classmethod
    def from_cli(cls, args: Optional[List[str]] = None) -> "TrainerConfig":
        """Parse config from command-line arguments.

        Args:
            args: List of CLI args (defaults to sys.argv if None).

        Returns:
            TrainerConfig populated from CLI arguments.
        """
        parser = cls.add_argparse_args(argparse.ArgumentParser())
        parsed = parser.parse_args(args)
        return cls(**{k: v for k, v in vars(parsed).items() if v is not None})

    @classmethod
    def add_argparse_args(
        cls, parser: argparse.ArgumentParser
    ) -> argparse.ArgumentParser:
        """Add all config fields as CLI arguments to an ArgumentParser."""
        for f in fields(cls):
            arg_name = f"--{f.name.replace('_', '-')}"
            if f.type is bool:
                parser.add_argument(arg_name, action="store_true", default=None)
            elif f.type == Optional[float] or f.type == Optional[str]:
                parser.add_argument(arg_name, type=str, default=None)
            elif f.type is int:
                parser.add_argument(arg_name, type=int, default=None)
            elif f.type is float:
                parser.add_argument(arg_name, type=float, default=None)
            else:
                parser.add_argument(arg_name, type=str, default=None)
        return parser

    def __repr__(self) -> str:
        lines = ["TrainerConfig("]
        for f in fields(self):
            lines.append(f"  {f.name}={getattr(self, f.name)!r},")
        lines.append(")")
        return "\n".join(lines)


def _field_names(cls) -> set:
    return {f.name for f in fields(cls)}
