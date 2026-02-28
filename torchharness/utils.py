"""Utility functions for TorchHarness."""

import random
import torch
import numpy as np


def seed_everything(seed: int = 42) -> None:
    """Set random seed for reproducibility across all libraries.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def detect_device(preference: str = "auto") -> torch.device:
    """Detect the best available device.

    Priority: cuda > mps > cpu (when preference is 'auto').

    Args:
        preference: One of 'auto', 'cuda', 'mps', 'cpu'.

    Returns:
        torch.device for the selected device.
    """
    if preference != "auto":
        return torch.device(preference)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters.

    Args:
        model: PyTorch model.
        trainable_only: If True, count only parameters that require gradients.

    Returns:
        Total number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def compute_grad_norm(model: torch.nn.Module, norm_type: float = 2.0) -> float:
    """Compute the total gradient norm across all model parameters.

    Args:
        model: PyTorch model.
        norm_type: Type of norm (default: L2).

    Returns:
        Total gradient norm as a float.
    """
    params = [p for p in model.parameters() if p.grad is not None]
    if len(params) == 0:
        return 0.0
    total_norm = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), norm_type) for p in params]),
        norm_type,
    )
    return total_norm.item()
