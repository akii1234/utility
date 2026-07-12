"""PDF extraction and reassembly using PyMuPDF."""

from __future__ import annotations

import logging
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

logger = logging.getLogger("pdfcleaner")


def extract_pages(pdf_path: Path, dpi: int = 300) -> list[Image.Image]:
    """Yield one high-resolution PIL Image per page of *pdf_path*."""
    doc = fitz.open(pdf_path)
    images: list[Image.Image] = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        images.append(img)
        logger.debug("Extracted page %d (%dx%d)", page_num + 1, pix.width, pix.height)
    doc.close()
    return images


def page_count(pdf_path: Path) -> int:
    """Return the number of pages without loading pixel data."""
    doc = fitz.open(pdf_path)
    count = len(doc)
    doc.close()
    return count


def extract_page(pdf_path: Path, page_num: int, dpi: int = 300) -> Image.Image:
    """Extract a single page as a PIL Image (0-indexed)."""
    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    page = doc.load_page(page_num)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img


def assemble_pdf(images: list[Image.Image], output_path: Path, quality: int = 95) -> Path:
    """Combine a list of PIL Images into a single PDF."""
    if not images:
        raise ValueError("No images to assemble")

    first, *rest = [img.convert("RGB") for img in images]
    first.save(
        output_path,
        "PDF",
        save_all=True,
        append_images=rest,
        quality=quality,
        optimize=True,
    )
    logger.info("Assembled %d pages → %s", len(images), output_path)
    return output_path
