"""Read text from a downloaded PDF's embedded scan using local Tesseract."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
import tesserocr


TESSDATA = Path(tesserocr.__file__).resolve().parent.parent / "tessdata"


def ocr_image(data: bytes) -> str:
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 12_000_000:
            raise ValueError("PDF scan exceeds the OCR image size limit")
        image = ImageOps.autocontrast(source.convert("L"))
    scale = min(3, max(1, 1600 / max(image.size)))
    if scale > 1:
        size = tuple(round(dimension * scale) for dimension in image.size)
        image = image.resize(size, Image.Resampling.LANCZOS)
    with tesserocr.PyTessBaseAPI(path=str(TESSDATA), lang="eng", psm=tesserocr.PSM.AUTO) as engine:
        engine.SetImage(image)
        return engine.GetUTF8Text().strip()


def ocr_pdf_page(data: bytes, page_index: int) -> str:
    """Render a whole scanned page, including image masks and placement."""
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as document:
        if not 0 <= page_index < document.page_count:
            raise ValueError("PDF page index is outside the document")
        page = document.load_page(page_index)
        area = page.rect.get_area()
        if not 0 < area <= 11_000_000:
            raise ValueError("PDF page exceeds the OCR render size limit")
        dpi = min(260, int(72 * (11_000_000 / area) ** 0.5))
        raster = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
        encoded = raster.tobytes("png")
    return ocr_image(encoded)
