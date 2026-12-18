"""Compute device selection."""
import torch


def pick_device(name="auto"):
    """CUDA, then Apple MPS, then CPU, unless a device is named."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
