"""OCR pass to make the cleaned PDF searchable."""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger("pdfcleaner")


def ocr_pdf(input_path: Path, output_path: Path) -> Path:
    """Run OCRmyPDF on *input_path* and write the result to *output_path*.

    Falls back to copying the file unchanged if ocrmypdf is not installed.
    """
    try:
        import ocrmypdf

        ocrmypdf.ocr(
            input_path,
            output_path,
            deskew=False,
            skip_text=True,
            optimize=1,
            progress_bar=False,
        )
        logger.info("OCR completed: %s", output_path)
    except ImportError:
        logger.warning("ocrmypdf not installed – trying CLI fallback")
        _cli_fallback(input_path, output_path)
    except Exception as exc:
        logger.warning("OCR failed (%s) – copying without OCR layer", exc)
        import shutil

        shutil.copy2(input_path, output_path)
    return output_path


def _cli_fallback(input_path: Path, output_path: Path) -> None:
    """Call ocrmypdf as a subprocess."""
    try:
        subprocess.run(
            ["ocrmypdf", "--skip-text", "--optimize", "1", str(input_path), str(output_path)],
            check=True,
            capture_output=True,
        )
    except FileNotFoundError:
        logger.warning("ocrmypdf binary not found – copying without OCR layer")
        import shutil

        shutil.copy2(input_path, output_path)
