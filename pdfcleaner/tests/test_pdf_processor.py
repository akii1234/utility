"""Tests for PDF processing (extraction and assembly)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from PIL import Image

from pdfcleaner.pdf_processor import assemble_pdf, page_count


@pytest.fixture()
def sample_images() -> list[Image.Image]:
    """Return a list of simple test images."""
    return [
        Image.new("RGB", (612, 792), color)
        for color in ["white", "lightgray", "lightyellow"]
    ]


class TestAssemblePdf:
    """Tests for PDF assembly."""

    def test_assemble_creates_file(self, sample_images: list[Image.Image], tmp_path: Path):
        out = tmp_path / "out.pdf"
        result = assemble_pdf(sample_images, out)
        assert result.exists()
        assert result.stat().st_size > 0

    def test_assemble_page_count(self, sample_images: list[Image.Image], tmp_path: Path):
        out = tmp_path / "out.pdf"
        assemble_pdf(sample_images, out)
        assert page_count(out) == len(sample_images)

    def test_assemble_empty_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="No images"):
            assemble_pdf([], tmp_path / "empty.pdf")


class TestPageCount:
    """Tests for page_count utility."""

    def test_single_page(self, tmp_path: Path):
        out = tmp_path / "single.pdf"
        img = Image.new("RGB", (100, 100), "white")
        img.save(out, "PDF")
        assert page_count(out) == 1
