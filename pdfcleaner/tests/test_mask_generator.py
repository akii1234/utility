"""Tests for mask generation."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pdfcleaner.detector import DetectedRegion
from pdfcleaner.mask_generator import MaskGenerator


class TestMaskGenerator:
    """Unit tests for MaskGenerator."""

    def test_empty_regions_produce_black_mask(self):
        img = Image.new("RGB", (800, 600), "white")
        gen = MaskGenerator(expand_px=10)
        mask = gen.generate(img, [])
        arr = np.array(mask)
        assert arr.max() == 0, "Empty region list should yield an all-black mask"

    def test_single_region_produces_white_area(self):
        img = Image.new("RGB", (800, 600), "white")
        region = DetectedRegion(x=100, y=500, w=200, h=40, text="test", confidence=0.9)
        gen = MaskGenerator(expand_px=5)
        mask = gen.generate(img, [region])
        arr = np.array(mask)
        assert arr.max() == 255, "Mask should have white pixels where watermark is"
        # The white area should be around the region coordinates.
        assert arr[500, 150] == 255

    def test_mask_dimensions_match_image(self):
        img = Image.new("RGB", (1024, 768), "white")
        region = DetectedRegion(x=10, y=10, w=50, h=20, text="x", confidence=1.0)
        gen = MaskGenerator()
        mask = gen.generate(img, [region])
        assert mask.size == img.size

    def test_expand_px_increases_mask_coverage(self):
        img = Image.new("RGB", (800, 600), "white")
        region = DetectedRegion(x=400, y=300, w=10, h=10, text="x", confidence=1.0)
        small = MaskGenerator(expand_px=2).generate(img, [region])
        large = MaskGenerator(expand_px=30).generate(img, [region])
        assert np.array(large).sum() > np.array(small).sum()
