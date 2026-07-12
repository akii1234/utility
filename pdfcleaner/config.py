"""Configuration dataclasses for pdfcleaner."""

from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass(frozen=True)
class CleanerConfig:
    """Configuration for the PDF cleaning pipeline."""

    input_path: Path
    output_path: Path
    dpi: int = 300
    device: str = ""
    batch_size: int = 1
    quality: int = 95
    skip_ocr: bool = False
    debug: bool = False
    mask_expand_px: int = 15
    watermark_patterns: list[str] = field(
        default_factory=lambda: [
            "DVS Technologies",
            "Prudhvi Akela",
        ]
    )

    @property
    def resolved_device(self) -> str:
        """Resolve the compute device: explicit > MPS > CPU."""
        if self.device:
            return self.device
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
