"""Generate binary inpainting masks from detected watermark regions."""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

from .detector import DetectedRegion

logger = logging.getLogger("pdfcleaner")


class MaskGenerator:
    """Build a binary mask from detected watermark regions."""

    def __init__(self, expand_px: int = 15) -> None:
        self.expand_px = expand_px

    def generate(
        self, image: Image.Image, regions: list[DetectedRegion]
    ) -> Image.Image:
        """Return a PIL mask (white = area to inpaint) for *image*.

        The mask is dilated by *expand_px* so the inpainter covers
        edge artifacts around the watermark text.
        """
        w, h = image.size
        mask = np.zeros((h, w), dtype=np.uint8)

        for r in regions:
            x1 = max(r.x - self.expand_px, 0)
            y1 = max(r.y - self.expand_px, 0)
            x2 = min(r.x + r.w + self.expand_px, w)
            y2 = min(r.y + r.h + self.expand_px, h)
            mask[y1:y2, x1:x2] = 255
            logger.debug("Mask rect: (%d,%d)-(%d,%d) text='%s'", x1, y1, x2, y2, r.text)

        # Morphological dilation to merge nearby regions and soften edges.
        if regions:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.expand_px * 2, self.expand_px * 2)
            )
            mask = cv2.dilate(mask, kernel, iterations=1)

        return Image.fromarray(mask, mode="L")
