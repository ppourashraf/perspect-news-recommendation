"""Small helpers: seeding, device choice and number conversion."""

from __future__ import annotations

import random

import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("Requested CUDA but CUDA is not available. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def safe_float(x):
    if isinstance(x, np.generic):
        return x.item()
    return float(x)
