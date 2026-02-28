"""Data utilities for TorchHarness."""

from __future__ import annotations

import platform
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, random_split


def create_dataloaders(
    dataset: Dataset,
    val_split: float = 0.1,
    test_split: float = 0.0,
    batch_size: int = 32,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    seed: int = 42,
    val_dataset: Optional[Dataset] = None,
    test_dataset: Optional[Dataset] = None,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, ...]:
    """Create train / val / test DataLoaders from a single dataset or
    pre-split datasets.

    When ``val_dataset`` or ``test_dataset`` are provided, the corresponding
    split fraction is ignored and the given dataset is used directly.

    Args:
        dataset: The full training dataset (or train-only if val/test given).
        val_split: Fraction of ``dataset`` for validation (ignored if
            ``val_dataset`` is provided).
        test_split: Fraction of ``dataset`` for test (ignored if
            ``test_dataset`` is provided).
        batch_size: Batch size for all loaders.
        num_workers: DataLoader workers. Auto-detected if None.
        pin_memory: Pin memory for CUDA. Auto-detected if None.
        seed: Random seed for the split.
        val_dataset: Optional pre-split validation dataset.
        test_dataset: Optional pre-split test dataset.
        shuffle_train: Whether to shuffle the training DataLoader.

    Returns:
        Tuple of (train_loader,) or (train_loader, val_loader) or
        (train_loader, val_loader, test_loader) depending on splits.
    """
    if num_workers is None:
        num_workers = _auto_num_workers()
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # --- Split if needed ---
    train_ds = dataset
    val_ds = val_dataset
    test_ds = test_dataset

    need_val_split = val_ds is None and val_split > 0
    need_test_split = test_ds is None and test_split > 0

    if need_val_split or need_test_split:
        total = len(dataset)  # type: ignore[arg-type]
        test_len = int(total * test_split) if need_test_split else 0
        val_len = int(total * val_split) if need_val_split else 0
        train_len = total - val_len - test_len

        generator = torch.Generator().manual_seed(seed)
        splits = random_split(
            dataset,
            [train_len, val_len, test_len] if test_len > 0 else [train_len, val_len],
            generator=generator,
        )
        train_ds = splits[0]
        if need_val_split:
            val_ds = splits[1]
        if need_test_split:
            test_ds = splits[-1]

    train_loader = DataLoader(train_ds, shuffle=shuffle_train, **loader_kwargs)

    result = [train_loader]

    if val_ds is not None:
        result.append(DataLoader(val_ds, shuffle=False, **loader_kwargs))

    if test_ds is not None:
        result.append(DataLoader(test_ds, shuffle=False, **loader_kwargs))

    return tuple(result)


def _auto_num_workers() -> int:
    """Pick a reasonable number of DataLoader workers for this platform."""
    system = platform.system()
    if system == "Darwin":
        # macOS: forking issues are common; keep it conservative
        return 0
    try:
        import os
        cpus = os.cpu_count() or 1
        return min(cpus, 4)
    except Exception:
        return 0
