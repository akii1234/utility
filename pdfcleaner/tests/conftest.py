"""Shared pytest fixtures for pdfcleaner tests."""

from __future__ import annotations

import pytest
from PIL import Image


@pytest.fixture()
def white_page() -> Image.Image:
    """A blank white A4-ish image at 300 DPI."""
    return Image.new("RGB", (2480, 3508), "white")
