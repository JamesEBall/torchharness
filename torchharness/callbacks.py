"""Callback system for TorchHarness.

Callbacks hook into the training loop at well-defined points. Implement any
subset of the hook methods you need.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch


class Callback:
    """Base callback — override any method you need.

    All hook methods receive a ``state`` dict that is shared across the
    training loop. Keys always present:

    - ``epoch`` (int): current epoch (0-indexed)
    - ``global_step`` (int): total optimizer steps so far
    - ``model`` (nn.Module)
    - ``optimizer``
    - ``config`` (TrainerConfig)
    - ``metrics`` (dict): accumulated metrics for the current epoch

    Additional keys are added by specific hooks (e.g. ``batch``, ``loss``).
    """

    def on_train_start(self, state: Dict[str, Any]) -> None:
        """Called once before the first epoch."""

    def on_train_end(self, state: Dict[str, Any]) -> None:
        """Called once after the last epoch (or early stop)."""

    def on_epoch_start(self, state: Dict[str, Any]) -> None:
        """Called at the beginning of each epoch."""

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        """Called at the end of each epoch after validation."""

    def on_batch_start(self, state: Dict[str, Any]) -> None:
        """Called before each training batch."""

    def on_batch_end(self, state: Dict[str, Any]) -> None:
        """Called after each training batch (after optimizer step)."""

    def on_validation_start(self, state: Dict[str, Any]) -> None:
        """Called before the validation loop."""

    def on_validation_end(self, state: Dict[str, Any]) -> None:
        """Called after the validation loop."""


# ---------------------------------------------------------------------------
# Built-in callbacks
# ---------------------------------------------------------------------------


class ProgressCallback(Callback):
    """Display a tqdm progress bar for training and validation."""

    def __init__(self):
        self._epoch_bar = None
        self._batch_bar = None

    def on_train_start(self, state: Dict[str, Any]) -> None:
        from tqdm import tqdm

        self._tqdm = tqdm
        total_epochs = state["config"].epochs
        self._epoch_bar = self._tqdm(
            total=total_epochs, desc="Training", unit="epoch", position=0
        )

    def on_epoch_start(self, state: Dict[str, Any]) -> None:
        total_batches = state.get("num_train_batches", None)
        self._batch_bar = self._tqdm(
            total=total_batches,
            desc=f"Epoch {state['epoch'] + 1}",
            unit="batch",
            leave=False,
            position=1,
        )

    def on_batch_end(self, state: Dict[str, Any]) -> None:
        if self._batch_bar is not None:
            loss_val = state.get("loss", None)
            postfix = {}
            if loss_val is not None:
                postfix["loss"] = f"{loss_val:.4f}"
            self._batch_bar.set_postfix(postfix)
            self._batch_bar.update(1)

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        if self._batch_bar is not None:
            self._batch_bar.close()
        if self._epoch_bar is not None:
            metrics = state.get("metrics", {})
            postfix = {k: f"{v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))}
            self._epoch_bar.set_postfix(postfix)
            self._epoch_bar.update(1)

    def on_train_end(self, state: Dict[str, Any]) -> None:
        if self._epoch_bar is not None:
            self._epoch_bar.close()


class EarlyStoppingCallback(Callback):
    """Stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        metric: Metric name to monitor (default: 'val_loss').
        min_delta: Minimum change to qualify as an improvement.
        mode: 'min' or 'max'.
    """

    def __init__(
        self,
        patience: int = 10,
        metric: str = "val_loss",
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        self.patience = patience
        self.metric = metric
        self.min_delta = min_delta
        self.mode = mode
        self.best: Optional[float] = None
        self.counter = 0

    def _is_better(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return current < self.best - self.min_delta
        return current > self.best + self.min_delta

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        metrics = state.get("metrics", {})
        current = metrics.get(self.metric)
        if current is None:
            return
        if self._is_better(current):
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                state["stop_training"] = True


class CheckpointCallback(Callback):
    """Save model checkpoints.

    Args:
        dirpath: Directory for checkpoints.
        save_best: Save whenever the monitored metric improves.
        save_every_n_epochs: Save periodically (0 = disabled).
        metric: Metric to monitor for best-model saving.
        mode: 'min' or 'max'.
    """

    def __init__(
        self,
        dirpath: str = "checkpoints",
        save_best: bool = True,
        save_every_n_epochs: int = 0,
        metric: str = "val_loss",
        mode: str = "min",
    ):
        self.dirpath = Path(dirpath)
        self.save_best = save_best
        self.save_every_n_epochs = save_every_n_epochs
        self.metric = metric
        self.mode = mode
        self.best: Optional[float] = None

    def _is_better(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "min":
            return current < self.best
        return current > self.best

    def _save(self, state: Dict[str, Any], filename: str) -> None:
        self.dirpath.mkdir(parents=True, exist_ok=True)
        path = self.dirpath / filename
        checkpoint = {
            "epoch": state["epoch"],
            "global_step": state["global_step"],
            "model_state_dict": state["model"].state_dict(),
            "optimizer_state_dict": state["optimizer"].state_dict(),
            "metrics": state.get("metrics", {}),
        }
        scheduler = state.get("scheduler")
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        torch.save(checkpoint, path)

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        epoch = state["epoch"]
        metrics = state.get("metrics", {})

        # Periodic saving
        if self.save_every_n_epochs > 0 and (epoch + 1) % self.save_every_n_epochs == 0:
            self._save(state, f"checkpoint_epoch_{epoch + 1}.pt")

        # Best-model saving
        if self.save_best:
            current = metrics.get(self.metric)
            if current is not None and self._is_better(current):
                self.best = current
                self._save(state, "best_model.pt")


class LRSchedulerCallback(Callback):
    """Manage a learning rate scheduler.

    This callback is created automatically by the Trainer when a scheduler
    is configured; you normally don't need to instantiate it yourself.
    """

    def __init__(self, scheduler: Any, step_on_batch: bool = False):
        self.scheduler = scheduler
        self.step_on_batch = step_on_batch

    def on_batch_end(self, state: Dict[str, Any]) -> None:
        if self.step_on_batch:
            self.scheduler.step()

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        if not self.step_on_batch:
            self.scheduler.step()


class WandbCallback(Callback):
    """Log metrics and config to Weights & Biases.

    Args:
        project: W&B project name.
        run_name: Optional run name.
        config: Optional config dict to log.
        log_every_n_steps: Log training loss every N optimizer steps.
        kwargs: Extra arguments passed to ``wandb.init()``.
    """

    def __init__(
        self,
        project: str = "torchharness",
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        log_every_n_steps: int = 10,
        **kwargs: Any,
    ):
        self.project = project
        self.run_name = run_name
        self.config = config
        self.log_every_n_steps = log_every_n_steps
        self.kwargs = kwargs
        self._run = None

    def on_train_start(self, state: Dict[str, Any]) -> None:
        try:
            import wandb
        except ImportError:
            raise ImportError(
                "WandbCallback requires wandb. Install with: pip install wandb"
            )
        cfg = self.config or state["config"].to_dict()
        self._run = wandb.init(
            project=self.project,
            name=self.run_name,
            config=cfg,
            **self.kwargs,
        )

    def on_batch_end(self, state: Dict[str, Any]) -> None:
        step = state["global_step"]
        if step % self.log_every_n_steps == 0:
            import wandb

            log_data = {"train/loss": state.get("loss", 0), "global_step": step}
            lr = state.get("lr")
            if lr is not None:
                log_data["lr"] = lr
            wandb.log(log_data, step=step)

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        import wandb

        metrics = state.get("metrics", {})
        wandb.log(
            {f"epoch/{k}": v for k, v in metrics.items()},
            step=state["global_step"],
        )

    def on_train_end(self, state: Dict[str, Any]) -> None:
        if self._run is not None:
            import wandb

            wandb.finish()


class TensorBoardCallback(Callback):
    """Log metrics to TensorBoard.

    Args:
        log_dir: Directory for TensorBoard event files.
        log_every_n_steps: Log training loss every N optimizer steps.
    """

    def __init__(self, log_dir: str = "runs", log_every_n_steps: int = 10):
        self.log_dir = log_dir
        self.log_every_n_steps = log_every_n_steps
        self._writer = None

    def on_train_start(self, state: Dict[str, Any]) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise ImportError(
                "TensorBoardCallback requires tensorboard. "
                "Install with: pip install tensorboard"
            )
        self._writer = SummaryWriter(log_dir=self.log_dir)

    def on_batch_end(self, state: Dict[str, Any]) -> None:
        step = state["global_step"]
        if self._writer and step % self.log_every_n_steps == 0:
            self._writer.add_scalar("train/loss", state.get("loss", 0), step)
            lr = state.get("lr")
            if lr is not None:
                self._writer.add_scalar("lr", lr, step)

    def on_epoch_end(self, state: Dict[str, Any]) -> None:
        if self._writer:
            metrics = state.get("metrics", {})
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self._writer.add_scalar(f"epoch/{k}", v, state["epoch"])

    def on_train_end(self, state: Dict[str, Any]) -> None:
        if self._writer:
            self._writer.close()
