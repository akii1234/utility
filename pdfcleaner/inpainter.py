"""AI-powered inpainting using LaMa (preferred) or Stable Diffusion."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger("pdfcleaner")


class BaseInpainter(ABC):
    """Interface every inpainter must implement."""

    @abstractmethod
    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        ...


class LamaInpainter(BaseInpainter):
    """LaMa (Large Mask Inpainting) via the simple-lama-inpainting package."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device

    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        """Run LaMa inpainting on *image* using binary *mask*."""
        try:
            from simple_lama_inpainting import SimpleLama

            lama = SimpleLama(device=torch.device(self.device))
            result = lama(image.convert("RGB"), mask.convert("L"))
            return result
        except Exception as exc:
            logger.warning("LaMa failed (%s), falling back to OpenCV inpainting", exc)
            return self._opencv_fallback(image, mask)

    @staticmethod
    def _opencv_fallback(image: Image.Image, mask: Image.Image) -> Image.Image:
        import cv2

        img_np = np.array(image.convert("RGB"))[:, :, ::-1].copy()
        mask_np = np.array(mask.convert("L"))
        result = cv2.inpaint(img_np, mask_np, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        return Image.fromarray(result[:, :, ::-1])


class SDInpainter(BaseInpainter):
    """Stable Diffusion inpainting via HuggingFace diffusers."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._pipe = None

    @property
    def pipe(self):
        if self._pipe is None:
            from diffusers import StableDiffusionInpaintPipeline

            model_id = "runwayml/stable-diffusion-inpainting"
            dtype = torch.float16 if self.device != "cpu" else torch.float32
            self._pipe = StableDiffusionInpaintPipeline.from_pretrained(
                model_id, torch_dtype=dtype
            )
            self._pipe.to(self.device)
        return self._pipe

    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        result = self.pipe(
            prompt="clean white document background",
            image=image.convert("RGB").resize((512, 512)),
            mask_image=mask.convert("L").resize((512, 512)),
            num_inference_steps=30,
        ).images[0]
        return result.resize(image.size, Image.LANCZOS)


def get_inpainter(device: str, model: str = "lama") -> BaseInpainter:
    """Factory: return the requested inpainter backend."""
    if model == "sd":
        logger.info("Using Stable Diffusion inpainter on %s", device)
        return SDInpainter(device)
    logger.info("Using LaMa inpainter on %s", device)
    return LamaInpainter(device)
