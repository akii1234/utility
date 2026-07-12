"""Main CLI entry point for pdfcleaner."""

from __future__ import annotations

import logging
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import typer
from rich.console import Console
from tqdm import tqdm

from .config import CleanerConfig
from .detector import WatermarkDetector
from .inpainter import get_inpainter
from .mask_generator import MaskGenerator
from .ocr import ocr_pdf
from .pdf_processor import assemble_pdf, extract_page, page_count
from .utils import ensure_parent, setup_logging

app = typer.Typer(name="pdfcleaner", add_completion=False)
console = Console()


def _process_page(
    pdf_path: Path,
    page_num: int,
    config: CleanerConfig,
) -> "PIL.Image.Image":
    """Process a single page: detect → mask → inpaint.  Designed for use
    inside a process pool (all heavy objects are created per-worker)."""
    from PIL import Image

    logger = logging.getLogger("pdfcleaner")

    image = extract_page(pdf_path, page_num, config.dpi)

    # Detect watermark regions.
    detector = WatermarkDetector(config.watermark_patterns, device=config.resolved_device)
    regions = detector.detect(image)
    logger.debug("Page %d: found %d watermark regions", page_num + 1, len(regions))

    if not regions:
        return image

    # Build mask.
    masker = MaskGenerator(expand_px=config.mask_expand_px)
    mask = masker.generate(image, regions)

    if config.debug:
        debug_dir = Path(tempfile.gettempdir()) / "pdfcleaner_debug"
        debug_dir.mkdir(exist_ok=True)
        mask.save(debug_dir / f"mask_page_{page_num + 1}.png")
        image.save(debug_dir / f"original_page_{page_num + 1}.png")
        logger.debug("Debug images saved to %s", debug_dir)

    # Inpaint.
    inpainter = get_inpainter(config.resolved_device)
    result = inpainter.inpaint(image, mask)

    if config.debug:
        result.save(debug_dir / f"cleaned_page_{page_num + 1}.png")

    return result


def run_pipeline(config: CleanerConfig) -> Path:
    """Execute the full cleaning pipeline and return the output path."""
    logger = setup_logging(config.debug)

    logger.info("[bold green]Extracting pages...[/]")
    total = page_count(config.input_path)
    logger.info("Found %d pages at %d DPI", total, config.dpi)

    cleaned_images = [None] * total

    # Process page-by-page (sequential by default; parallel with batch_size>1).
    if config.batch_size > 1:
        logger.info("[bold green]Processing pages in parallel (batch=%d)...[/]", config.batch_size)
        with ProcessPoolExecutor(max_workers=config.batch_size) as pool:
            futures = {
                pool.submit(_process_page, config.input_path, i, config): i
                for i in range(total)
            }
            for fut in tqdm(as_completed(futures), total=total, desc="Cleaning"):
                idx = futures[fut]
                cleaned_images[idx] = fut.result()
    else:
        for i in tqdm(range(total), desc="Cleaning"):
            logger.info("[bold green]Detecting watermark...[/] page %d/%d", i + 1, total)
            cleaned_images[i] = _process_page(config.input_path, i, config)

    # Assemble intermediate PDF.
    logger.info("[bold green]Creating PDF...[/]")
    tmp_pdf = Path(tempfile.mktemp(suffix=".pdf"))
    assemble_pdf(cleaned_images, tmp_pdf, config.quality)

    # OCR pass.
    if not config.skip_ocr:
        logger.info("[bold green]Running OCR...[/]")
        ensure_parent(config.output_path)
        ocr_pdf(tmp_pdf, config.output_path)
        tmp_pdf.unlink(missing_ok=True)
    else:
        logger.info("Skipping OCR (--skip-ocr)")
        ensure_parent(config.output_path)
        tmp_pdf.rename(config.output_path)

    logger.info("[bold green]Done![/] Output: %s", config.output_path)
    return config.output_path


# ── CLI ──────────────────────────────────────────────────────────────────

@app.command()
def main(
    input: Path = typer.Argument(..., help="Input PDF file"),
    output: Path = typer.Argument(..., help="Output PDF file"),
    dpi: int = typer.Option(300, help="Render resolution in DPI"),
    device: str = typer.Option("", help="Compute device (auto / cpu / mps / cuda)"),
    batch_size: int = typer.Option(1, "--batch-size", help="Parallel workers per batch"),
    quality: int = typer.Option(95, help="JPEG quality for output pages"),
    skip_ocr: bool = typer.Option(False, "--skip-ocr", help="Skip the OCR pass"),
    debug: bool = typer.Option(False, "--debug", help="Save intermediate images for debugging"),
) -> None:
    """Remove watermarks and branding from scanned PDF documents."""
    if not input.exists():
        console.print(f"[red]Error:[/] Input file not found: {input}")
        raise typer.Exit(code=1)

    config = CleanerConfig(
        input_path=input,
        output_path=output,
        dpi=dpi,
        device=device,
        batch_size=batch_size,
        quality=quality,
        skip_ocr=skip_ocr,
        debug=debug,
    )

    console.print(f"[bold]Device:[/] {config.resolved_device}")
    run_pipeline(config)


def cli() -> None:
    """Entry point for the `pdfcleaner` console script."""
    app()


if __name__ == "__main__":
    cli()
