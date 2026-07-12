# pdfcleaner

Remove watermarks and branding from scanned PDF documents using AI inpainting. Produces clean, searchable PDFs that look as if the watermarks never existed.

## Features

- **Automatic detection** – OCR (EasyOCR) + OpenCV contour analysis locates watermark text without hardcoded coordinates
- **AI inpainting** – LaMa (or Stable Diffusion) reconstructs the removed area, preserving page texture, tables, diagrams, and lines
- **Searchable output** – OCRmyPDF adds a text layer to the cleaned PDF
- **Apple Silicon optimized** – automatically uses MPS when available, falls back to CPU
- **Multiprocessing** – process pages in parallel with `--batch-size`

## Installation

```bash
# Clone and install
git clone https://github.com/youruser/pdfcleaner.git
cd pdfcleaner

# Create a virtual environment (recommended)
python3 -m venv .venv && source .venv/bin/activate

# Install with pip
pip install -e .

# Or install dependencies directly
pip install -r requirements.txt
```

### System dependencies

OCRmyPDF requires Tesseract:

```bash
# macOS
brew install tesseract tesseract-lang

# Ubuntu / Debian
sudo apt install tesseract-ocr tesseract-ocr-eng
```

### Optional: Stable Diffusion backend

```bash
pip install -e ".[sd]"
```

## Usage

### As a CLI command (after `pip install -e .`)

```bash
pdfcleaner input.pdf output.pdf
```

### As a Python module

```bash
python -m pdfcleaner input.pdf output.pdf
```

### With options

```bash
pdfcleaner input.pdf output.pdf \
    --dpi 300 \
    --device mps \
    --batch-size 4 \
    --quality 95 \
    --skip-ocr \
    --debug
```

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--dpi` | 300 | Render resolution in DPI |
| `--device` | auto | Compute device (`cpu`, `mps`, `cuda`, or auto-detect) |
| `--batch-size` | 1 | Number of parallel workers |
| `--quality` | 95 | JPEG quality for output pages |
| `--skip-ocr` | false | Skip the OCR pass |
| `--debug` | false | Save intermediate mask/original/cleaned images to `/tmp/pdfcleaner_debug/` |

## Architecture

```
Input PDF
    │
    ▼
┌─────────────────────┐
│  PDF Extraction      │  PyMuPDF → high-res PNG per page
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Watermark Detection │  EasyOCR + OpenCV contour analysis
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  Mask Generation     │  Binary mask + morphological dilation
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  AI Inpainting       │  LaMa (preferred) or Stable Diffusion
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  PDF Assembly        │  Pillow → PDF
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  OCR                 │  OCRmyPDF → searchable PDF
└─────────────────────┘
          ▼
    Output PDF
```

### Module overview

| Module | Responsibility |
|--------|---------------|
| `config.py` | Frozen dataclass holding all pipeline settings |
| `detector.py` | Watermark detection (EasyOCR + contour fallback) |
| `mask_generator.py` | Binary mask creation with morphological expansion |
| `inpainter.py` | AI inpainting (LaMa / SD / OpenCV fallback) |
| `pdf_processor.py` | PDF extraction and reassembly via PyMuPDF |
| `ocr.py` | OCR pass using OCRmyPDF or Tesseract |
| `clean_pdf.py` | CLI entry point and pipeline orchestration |
| `utils.py` | Shared helpers (logging, image conversion) |

## Testing

```bash
pip install -e ".[dev]"
pytest -v
```

## Troubleshooting

### "ocrmypdf not found"

Install Tesseract: `brew install tesseract` (macOS) or `apt install tesseract-ocr` (Linux).

### MPS errors on Apple Silicon

If you see MPS-related errors, force CPU mode:

```bash
pdfcleaner input.pdf output.pdf --device cpu
```

### LaMa model download fails

The first run downloads the LaMa model (~200 MB). Ensure you have internet access. On subsequent runs the cached model is used.

### Out of memory

Lower the DPI or process fewer pages at once:

```bash
pdfcleaner input.pdf output.pdf --dpi 150 --batch-size 1
```

## License

MIT
