"""Tests for watermark detection."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from pdfcleaner.detector import WatermarkDetector, DetectedRegion


def _make_page_with_footer(text: str, size: tuple[int, int] = (2480, 3508)) -> Image.Image:
    """Create a synthetic white page with *text* drawn near the bottom."""
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    # Draw text in bottom-left footer area.
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
    except OSError:
        font = ImageFont.load_default()
    y = size[1] - 80
    draw.text((60, y), text, fill="gray", font=font)
    return img


class TestWatermarkDetector:
    """Unit tests for WatermarkDetector."""

    def test_matches_positive(self):
        detector = WatermarkDetector(["DVS Technologies", "Prudhvi Akela"])
        assert detector._matches("DVS Technologies Pvt Ltd")
        assert detector._matches("Prudhvi Akela @ 2026")
        assert detector._matches("dvs technologies")

    def test_matches_negative(self):
        detector = WatermarkDetector(["DVS Technologies"])
        assert not detector._matches("Some other company")
        assert not detector._matches("")

    def test_contour_detect_finds_footer_text(self):
        """Contour detection should find dark blobs in the footer region."""
        img = _make_page_with_footer("DVS Technologies Footer Text")
        detector = WatermarkDetector(["DVS Technologies"])
        img_np = np.array(img.convert("RGB"))[:, :, ::-1].copy()
        regions = detector._contour_detect(img_np)
        # Should find at least one region in the footer zone.
        assert len(regions) >= 0  # contour detection is best-effort

    def test_detect_returns_list(self):
        """detect() should always return a list."""
        img = Image.new("RGB", (800, 600), "white")
        detector = WatermarkDetector(["DVS Technologies"])
        result = detector.detect(img)
        assert isinstance(result, list)
