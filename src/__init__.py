"""Scaled-down Aurora reproduction that runs on a single device (CUDA, MPS or CPU)."""

from src.device import configure_env, get_device, get_dtype

__all__ = ["configure_env", "get_device", "get_dtype"]
