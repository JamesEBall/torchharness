"""Core Trainer class for TorchHarness.

The Trainer orchestrates the training loop, validation, checkpointing,
scheduling, and callbacks.  It is deliberately model- and task-agnostic:
pass any ``nn.Module``, any ``DataLoader``, and any loss function.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torchharness.callbacks import (
    Callback,
    CheckpointCallback,
    EarlyStoppingCallback,
    LRSchedulerCallback,
    ProgressCallback,
)
from torchharness.config import TrainerConfig
from torchharness.metrics import Metric
from torchharness.utils import compute_grad_norm, count_parameters, detect_device, seed_everything


class Trainer:
    """General-purpose PyTorch training harness.

    Args:
        model: Any ``nn.Module``.
        config: A ``TrainerConfig`` instance (uses defaults if omitted).
        train_loader: Training DataLoader.
        val_loader: Optional validation DataLoader.
        loss_fn: Loss function ``(model_output, target) -> scalar``.
            Can also accept ``(model, batch, device) -> (loss, preds)``
            if ``custom_step=True``.
        optimizer: A PyTorch optimizer. Built automatically if ``None``.
        metrics: Optional list of ``Metric`` instances for validation.
        callbacks: Optional list of ``Callback`` instances.
        custom_step: If True, ``loss_fn`` is called as
            ``loss_fn(model, batch, device)`` and must return
            ``(loss, preds_or_None)``.  This gives full control over
            the forward pass (useful for generative models, multi-loss
            setups, etc.).
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainerConfig] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        loss_fn: Optional[Callable] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        metrics: Optional[List[Metric]] = None,
        callbacks: Optional[List[Callback]] = None,
        custom_step: bool = False,
    ):
        self.config = config or TrainerConfig()
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.metrics = metrics or []
        self.custom_step = custom_step

        # Device
        self.device = detect_device(self.config.device)
        self.model.to(self.device)

        # Reproducibility
        if self.config.seed is not None:
            seed_everything(self.config.seed)

        # Optimizer
        self.optimizer = optimizer or self._build_optimizer()

        # Scheduler
        self.scheduler = self._build_scheduler()

        # Callbacks — assemble final list
        self.callbacks: List[Callback] = []
        self._setup_callbacks(callbacks or [])

        # AMP scaler
        self.scaler: Optional[torch.cuda.amp.GradScaler] = None
        if self.config.mixed_precision and self.device.type == "cuda":
            self.scaler = torch.cuda.amp.GradScaler()

        # State
        self.global_step = 0
        self.current_epoch = 0
        self.stop_training = False
        self.history: List[Dict[str, float]] = []

        # Resume
        if self.config.resume_from is not None:
            self._resume_checkpoint(self.config.resume_from)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
    ) -> List[Dict[str, float]]:
        """Run the full training loop.

        Args:
            train_loader: Override the training DataLoader.
            val_loader: Override the validation DataLoader.

        Returns:
            List of per-epoch metric dicts.
        """
        train_loader = train_loader or self.train_loader
        val_loader = val_loader or self.val_loader
        if train_loader is None:
            raise ValueError("train_loader must be provided either in __init__ or fit()")

        state = self._make_state()
        state["num_train_batches"] = len(train_loader)
        self._fire("on_train_start", state)

        print(
            f"Training on {self.device} | "
            f"{count_parameters(self.model):,} trainable params | "
            f"{self.config.epochs} epochs"
        )

        for epoch in range(self.current_epoch, self.config.epochs):
            if self.stop_training:
                break

            self.current_epoch = epoch
            state["epoch"] = epoch
            self._fire("on_epoch_start", state)

            # --- Train ---
            train_loss = self._train_one_epoch(train_loader, state)
            state["metrics"]["train_loss"] = train_loss

            # --- Validate ---
            if val_loader is not None:
                val_metrics = self._validate(val_loader, state)
                state["metrics"].update(val_metrics)

            self._fire("on_epoch_end", state)
            self.history.append(dict(state["metrics"]))

            if state.get("stop_training", False):
                self.stop_training = True
                print(f"Early stopping triggered at epoch {epoch + 1}")

        self._fire("on_train_end", state)
        return self.history

    def evaluate(
        self,
        dataloader: DataLoader,
        metrics: Optional[List[Metric]] = None,
    ) -> Dict[str, float]:
        """Run evaluation on a DataLoader.

        Args:
            dataloader: DataLoader to evaluate on.
            metrics: Optional metrics (uses self.metrics if None).

        Returns:
            Dict of metric name -> value.
        """
        metrics = metrics or self.metrics
        state = self._make_state()
        return self._validate(dataloader, state, metrics=metrics)

    def predict(self, dataloader: DataLoader) -> torch.Tensor:
        """Run inference and collect predictions.

        Args:
            dataloader: DataLoader to predict on.

        Returns:
            Concatenated model outputs.
        """
        self.model.eval()
        all_preds = []
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (list, tuple)):
                    inputs = batch[0].to(self.device)
                else:
                    inputs = batch.to(self.device)
                outputs = self.model(inputs)
                all_preds.append(outputs.cpu())
        return torch.cat(all_preds, dim=0)

    def save_checkpoint(self, path: str) -> None:
        """Manually save a checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> None:
        """Manually load a checkpoint."""
        self._resume_checkpoint(path)

    # ------------------------------------------------------------------
    # Internal — training loop
    # ------------------------------------------------------------------

    def _train_one_epoch(self, loader: DataLoader, state: Dict[str, Any]) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(loader):
            state["batch"] = batch
            state["batch_idx"] = batch_idx
            self._fire("on_batch_start", state)

            loss = self._training_step(batch, batch_idx)
            total_loss += loss
            num_batches += 1

            state["loss"] = loss
            state["lr"] = self.optimizer.param_groups[0]["lr"]
            state["global_step"] = self.global_step
            self._fire("on_batch_end", state)

        return total_loss / max(num_batches, 1)

    def _training_step(self, batch: Any, batch_idx: int) -> float:
        accum_steps = self.config.gradient_accumulation_steps
        use_amp = self.config.mixed_precision and self.device.type == "cuda"

        if self.custom_step:
            # Custom step: user controls the forward pass
            if use_amp:
                with torch.cuda.amp.autocast():
                    loss, _ = self.loss_fn(self.model, batch, self.device)
            else:
                loss, _ = self.loss_fn(self.model, batch, self.device)
        else:
            # Standard step: unpack batch -> forward -> loss
            inputs, targets = self._unpack_batch(batch)
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(inputs)
                    loss = self.loss_fn(outputs, targets)
            else:
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)

        loss_scaled = loss / accum_steps

        if self.scaler is not None:
            self.scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
            # Gradient clipping
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)

            if self.config.grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip_norm
                )
            if self.config.grad_clip_value is not None:
                nn.utils.clip_grad_value_(
                    self.model.parameters(), self.config.grad_clip_value
                )

            # Optimizer step
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.optimizer.zero_grad()
            self.global_step += 1

        return loss.item()

    def _validate(
        self,
        loader: DataLoader,
        state: Dict[str, Any],
        metrics: Optional[List[Metric]] = None,
    ) -> Dict[str, float]:
        metrics = metrics or self.metrics
        self._fire("on_validation_start", state)
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        # Reset metrics
        for m in metrics:
            m.reset()

        with torch.no_grad():
            for batch in loader:
                if self.custom_step:
                    loss, preds = self.loss_fn(self.model, batch, self.device)
                    total_loss += loss.item()
                    # If custom_step returns preds=None, skip metric update
                    if preds is not None and metrics:
                        _, targets = self._unpack_batch(batch)
                        for m in metrics:
                            m.update(preds, targets)
                else:
                    inputs, targets = self._unpack_batch(batch)
                    outputs = self.model(inputs)
                    if self.loss_fn is not None:
                        loss = self.loss_fn(outputs, targets)
                        total_loss += loss.item()
                    for m in metrics:
                        m.update(outputs, targets)
                num_batches += 1

        result: Dict[str, float] = {"val_loss": total_loss / max(num_batches, 1)}
        for m in metrics:
            result[m.name] = m.compute()

        state["metrics"].update(result)
        self._fire("on_validation_end", state)
        return result

    # ------------------------------------------------------------------
    # Internal — helpers
    # ------------------------------------------------------------------

    def _unpack_batch(self, batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """Move a (inputs, targets) batch to the device."""
        if isinstance(batch, (list, tuple)):
            inputs = batch[0].to(self.device)
            targets = batch[1].to(self.device)
        elif isinstance(batch, dict):
            inputs = batch["input"].to(self.device)
            targets = batch["target"].to(self.device)
        else:
            raise ValueError(
                f"Unsupported batch type {type(batch)}. "
                "Expected (inputs, targets) tuple, list, or dict with 'input'/'target' keys. "
                "For complex batches use custom_step=True."
            )
        return inputs, targets

    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config
        params = self.model.parameters()
        name = cfg.optimizer.lower()
        if name == "adam":
            return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        elif name == "adamw":
            return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        elif name == "sgd":
            return torch.optim.SGD(
                params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9
            )
        elif name == "rmsprop":
            return torch.optim.RMSprop(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {name}. Use adam, adamw, sgd, or rmsprop.")

    def _build_scheduler(self) -> Optional[Any]:
        name = self.config.lr_scheduler
        if name is None:
            return None

        cfg = self.config
        name = name.lower()

        if name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=cfg.epochs, eta_min=cfg.lr_min
            )
        elif name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma
            )
        elif name == "cyclic":
            scheduler = torch.optim.lr_scheduler.CyclicLR(
                self.optimizer,
                base_lr=cfg.lr_cyclic_base,
                max_lr=cfg.lr_cyclic_max,
                step_size_up=cfg.lr_cyclic_step_up,
                mode="triangular2",
            )
        elif name == "linear_warmup":
            def warmup_lambda(step):
                if step < cfg.lr_warmup_steps:
                    return float(step) / max(cfg.lr_warmup_steps, 1)
                return 1.0

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=warmup_lambda
            )
        else:
            raise ValueError(
                f"Unknown scheduler: {name}. Use cosine, step, cyclic, or linear_warmup."
            )
        return scheduler

    def _setup_callbacks(self, user_callbacks: List[Callback]) -> None:
        """Build the final callbacks list from config + user-supplied."""
        cfg = self.config

        # Progress bar
        if cfg.progress_bar:
            self.callbacks.append(ProgressCallback())

        # Early stopping
        if cfg.early_stopping:
            self.callbacks.append(
                EarlyStoppingCallback(
                    patience=cfg.early_stopping_patience,
                    metric=cfg.early_stopping_metric,
                    min_delta=cfg.early_stopping_min_delta,
                    mode=cfg.early_stopping_mode,
                )
            )

        # Checkpointing
        if cfg.save_best or cfg.save_every_n_epochs > 0:
            self.callbacks.append(
                CheckpointCallback(
                    dirpath=cfg.checkpoint_dir,
                    save_best=cfg.save_best,
                    save_every_n_epochs=cfg.save_every_n_epochs,
                    metric=cfg.best_metric,
                    mode=cfg.best_metric_mode,
                )
            )

        # LR scheduler
        if self.scheduler is not None:
            step_on_batch = cfg.lr_scheduler in ("cyclic", "linear_warmup")
            self.callbacks.append(
                LRSchedulerCallback(self.scheduler, step_on_batch=step_on_batch)
            )

        # User callbacks last (so they see final state)
        self.callbacks.extend(user_callbacks)

    def _fire(self, hook: str, state: Dict[str, Any]) -> None:
        for cb in self.callbacks:
            getattr(cb, hook)(state)

    def _make_state(self) -> Dict[str, Any]:
        return {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model": self.model,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "config": self.config,
            "device": self.device,
            "metrics": {},
            "stop_training": False,
        }

    def _resume_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0) + 1
        self.global_step = checkpoint.get("global_step", 0)
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(f"Resumed from checkpoint: {path} (epoch {self.current_epoch})")
