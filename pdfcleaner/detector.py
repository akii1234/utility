"""Watermark / branding text detector using OCR + OpenCV."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .utils import pil_to_np

logger = logging.getLogger("pdfcleaner")


@dataclass
class DetectedRegion:
    """A bounding box around detected watermark text."""

    x: int
    y: int
    w: int
    h: int
    text: str
    confidence: float


class WatermarkDetector:
    """Detect watermark text regions via EasyOCR + contour analysis."""

    def __init__(self, patterns: list[str], device: str = "cpu") -> None:
        self.patterns = [p.lower() for p in patterns]
        self._reader: object | None = None
        self._device = device

    @property
    def reader(self):
        """Lazy-init EasyOCR reader so import cost is deferred."""
        if self._reader is None:
            import easyocr

            gpu = self._device in ("cuda", "mps")
            self._reader = easyocr.Reader(["en"], gpu=gpu)
        return self._reader

    def detect(self, image: Image.Image) -> list[DetectedRegion]:
        """Return bounding boxes of watermark text found in *image*."""
        img_np = pil_to_np(image)
        regions = self._ocr_detect(img_np)
        contour_regions = self._contour_detect(img_np)
        regions.extend(contour_regions)
        return regions

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _ocr_detect(self, img_bgr: np.ndarray) -> list[DetectedRegion]:
        """Use EasyOCR to find text matching watermark patterns."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        results = self.reader.readtext(rgb)
        found: list[DetectedRegion] = []
        for bbox, text, conf in results:
            if self._matches(text):
                xs = [int(p[0]) for p in bbox]
                ys = [int(p[1]) for p in bbox]
                x, y = min(xs), min(ys)
                w, h = max(xs) - x, max(ys) - y
                found.append(DetectedRegion(x, y, w, h, text, conf))
                logger.debug("OCR hit: '%s' (%.2f) at (%d,%d,%d,%d)", text, conf, x, y, w, h)
        return found

    def _contour_detect(self, img_bgr: np.ndarray) -> list[DetectedRegion]:
        """Fallback: detect light-gray watermark glyphs via contour analysis.

        This catches semi-transparent background watermarks that OCR may miss.
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h_img, w_img = gray.shape[:2]

        # Focus on bottom 20 % of the page (footer region).
        footer_y = int(h_img * 0.80)
        footer = gray[footer_y:, :]

        # Threshold to isolate light-gray text on white background.
        _, thresh = cv2.threshold(footer, 200, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions: list[DetectedRegion] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Filter noise: keep blobs of reasonable text size.
            if w < 20 or h < 8:
                continue
            regions.append(
                DetectedRegion(
                    x=x,
                    y=y + footer_y,
                    w=w,
                    h=h,
                    text="<contour>",
                    confidence=0.0,
                )
            )
        return regions

    def _matches(self, text: str) -> bool:
        """Check whether *text* matches any watermark pattern."""
        lower = text.lower()
        return any(pat in lower for pat in self.patterns)
