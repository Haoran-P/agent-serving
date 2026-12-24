"""Deterministic artifact serialization helpers for TAC worker tools (`l2_oc_fixed_clock_or_pdf_id`).

Stabilizes archive member timestamps, document metadata dates, and PDF trailer IDs so
identical tool calls produce identical file byte sizes without rewriting any tool response.
"""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import re

FIXED_EPOCH = 1735689600  # 2025-01-01T00:00:00Z
FIXED_DT = datetime(2025, 1, 1, 0, 0, 0)
FIXED_ISO_UTC = "2025-01-01T00:00:00Z"
FIXED_ZIP_TIME = (2025, 1, 1, 0, 0, 0)
FIXED_PDF_DATE = "D:20250101000000Z"

os.environ.setdefault("SOURCE_DATE_EPOCH", str(FIXED_EPOCH))

_OOXML_DATE_RE = re.compile(
    rb"(<(?:dcterms:created|dcterms:modified)(?:\s[^>]*)?>)[^<]*(</(?:dcterms:created|dcterms:modified)>)"
)
_ODF_DATE_RE = re.compile(
    rb"(<(?:meta:creation-date|dc:date)(?:\s[^>]*)?>)[^<]*(</(?:meta:creation-date|dc:date)>)"
)


def _normalize_xml_member_dates(filename: str, data: bytes) -> bytes:
    """Fix wall-clock timestamps that openpyxl/python-docx/python-pptx/ODF overwrite during .save()."""
    if filename == "docProps/core.xml":
        return _OOXML_DATE_RE.sub(
            lambda m: m.group(1) + FIXED_ISO_UTC.encode("ascii") + m.group(2),
            data,
        )
    if filename == "meta.xml":
        return _ODF_DATE_RE.sub(
            lambda m: m.group(1) + FIXED_ISO_UTC.encode("ascii") + m.group(2),
            data,
        )
    return data


def normalize_zip_timestamps(path: Path) -> None:
    """Rewrite ZIP member timestamps & OOXML/ODF core dates in-place for bit-identical SHA256."""
    raw = Path(path).read_bytes()
    out = BytesIO()
    with ZipFile(BytesIO(raw), "r") as src, ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = _normalize_xml_member_dates(info.filename, src.read(info.filename))
            zi = ZipInfo(filename=info.filename, date_time=FIXED_ZIP_TIME)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            zi.create_system = 3
            dst.writestr(zi, data, compress_type=info.compress_type)
    Path(path).write_bytes(out.getvalue())


def write_zip_str_deterministic(
    archive: ZipFile,
    filename: str,
    data: str | bytes,
    *,
    compress_type: int = ZIP_DEFLATED,
) -> None:
    zi = ZipInfo(filename=filename, date_time=FIXED_ZIP_TIME)
    zi.compress_type = compress_type
    zi.create_system = 3
    archive.writestr(zi, data, compress_type=compress_type)


def save_workbook_deterministic(workbook, target: Path | str) -> None:
    props = getattr(workbook, "properties", None)
    if props is not None:
        props.created = FIXED_DT
        props.modified = FIXED_DT
    workbook.save(target)
    normalize_zip_timestamps(Path(target))


def save_docx_deterministic(doc, target: Path | str) -> None:
    props = getattr(doc, "core_properties", None)
    if props is not None:
        props.created = FIXED_DT
        props.modified = FIXED_DT
    doc.save(target)
    normalize_zip_timestamps(Path(target))


def save_pptx_deterministic(presentation, target: Path | str) -> None:
    props = getattr(presentation, "core_properties", None)
    if props is not None:
        props.created = FIXED_DT
        props.modified = FIXED_DT
    presentation.save(target)
    normalize_zip_timestamps(Path(target))


def save_pymupdf_deterministic(document, target: Path | str) -> None:
    try:
        meta = dict(document.metadata or {})
        meta["creationDate"] = FIXED_PDF_DATE
        meta["modDate"] = FIXED_PDF_DATE
        document.set_metadata(meta)
    except Exception:
        pass
    try:
        document.save(target, deflate=True, no_new_id=True)
    except TypeError:
        document.save(target, deflate=True)


def write_pypdf2_deterministic(writer, stream) -> None:
    try:
        writer.add_metadata({"/CreationDate": FIXED_PDF_DATE, "/ModDate": FIXED_PDF_DATE})
    except Exception:
        pass
    try:
        from PyPDF2.generic import ArrayObject, ByteStringObject

        fixed_id = ByteStringObject(b"tac-fixed-pdf-id")
        if hasattr(writer, "_ID"):
            writer._ID = ArrayObject([fixed_id, fixed_id])
    except Exception:
        pass
    writer.write(stream)
