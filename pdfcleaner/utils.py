"""Shared utilities for pdfcleaner."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image
from rich.logging import RichHandler


def setup_logging(debug: bool = False) -> logging.Logger:
    """Configure Rich-based logging and return the root logger."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
        force=True,
    )
    return logging.getLogger("pdfcleaner")


def pil_to_np(img: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a BGR numpy array (OpenCV convention)."""
    rgb = np.array(img.convert("RGB"))
    return rgb[:, :, ::-1].copy()


def np_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert a BGR numpy array to a PIL Image."""
    rgb = arr[:, :, ::-1]
    return Image.fromarray(rgb)


def ensure_parent(path: Path) -> Path:
    """Create parent directories for *path* if they don't exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
