"""Preserve cell positions for OCR of visibly ruled tables."""
from PIL import Image, ImageOps
import numpy as np
import tesserocr


def _lines(mask, axis):
    # A rule spans most of the selected panel and is much longer than text strokes.
    indices = np.flatnonzero(mask.mean(axis=axis) >= .60)
    if not len(indices):
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [int(group[len(group)//2]) for group in groups if len(group) <= 12]


def _cell_text(ocr, cell):
    if cell.width < 2 or cell.height < 2:
        return ""
    ink = cell.point(lambda level: 255 if level < 145 else 0).getbbox()
    if ink is None:
        return ""
    content = ImageOps.expand(cell.crop(ink), border=14, fill=255)
    scale = min(2.0, 1400/max(content.size))
    if scale > 1:
        content = content.resize(tuple(round(n*scale) for n in content.size), Image.Resampling.LANCZOS)
    ocr.SetPageSegMode(tesserocr.PSM.SINGLE_BLOCK)
    ocr.SetImage(content)
    return " ".join(ocr.GetUTF8Text().split())


def table_layout(panel, ocr, left=0, top=0):
    gray = panel.convert("L")
    mask = np.asarray(gray) < 215
    xs, ys = _lines(mask, 0), _lines(mask, 1)
    if (len(xs) < 3 or len(ys) < 3 or (len(xs)-1)*(len(ys)-1) > 300 or
            min(np.diff(xs)) < 12 or min(np.diff(ys)) < 10):
        return None
    # Intersecting long horizontal and vertical strokes distinguish a grid from text columns.
    if mask[np.ix_(ys,xs)].mean() < .8:
        return None
    rows = []
    for y1, y2 in zip(ys, ys[1:]):
        row = []
        for x1, x2 in zip(xs, xs[1:]):
            row.append(_cell_text(ocr, gray.crop((x1+3, y1+3, x2-3, y2-3))))
        rows.append(row)
    bands = [(0,0,gray.width,max(0,ys[0]-2)),(0,min(gray.height,ys[-1]+2),gray.width,gray.height)]
    before, after = (_cell_text(ocr,gray.crop(box)) for box in bands)
    text = "\n".join(filter(None,[before,*(" | ".join(row) for row in rows),after]))
    return {"text":text,"column_edges_px":[left+x for x in xs],"row_edges_px":[top+y for y in ys],
            "rows":rows}

