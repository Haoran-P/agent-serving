"""Typed local document and ownCloud tools for the TAC model runner."""

from io import BytesIO
from pathlib import Path
import re


MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
MAX_TEXT_CHARS = 20_000
MAX_WORKSHEET_CELLS = 600
MAX_PDF_PAGES_PER_READ = 8
CELL_REFERENCE = re.compile(r"[A-Za-z]{1,3}[1-9][0-9]{0,6}")


def _tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _field(kind, description):
    return {"type": kind, "description": description}


PATH = _field("string", "Path in the ownCloud drive, starting at its root.")
FILENAME = _field("string", "A filename in the task workspace, without a directory component.")
CELL_VALUE = {"type": ["null", "boolean", "number", "string"]}


class FileTools:
    """Keep cloud access and document editing behind explicit task tools."""

    specifications = [
        _tool(
            "cloud_list",
            "List files and folders in an ownCloud directory. Use '/' for the drive root.",
            {"path": PATH},
            ["path"],
        ),
        _tool(
            "cloud_download",
            "Download an ownCloud file into the task workspace.",
            {
                "path": PATH,
                "filename": _field("string", "Optional workspace name. Defaults to the source basename."),
            },
            ["path"],
        ),
        _tool("workspace_list", "List files in the task workspace.", {}, []),
        _tool(
            "read_text",
            "Read a UTF-8 text or CSV file from the task workspace, in line ranges.",
            {
                "filename": FILENAME,
                "start_line": _field("integer", "First line to read, starting at 1. Defaults to 1."),
                "line_count": _field("integer", "Maximum lines to return. Defaults to 100."),
            },
            ["filename"],
        ),
        _tool(
            "write_text",
            "Write UTF-8 text verbatim to a file in the task workspace.",
            {"filename": FILENAME, "text": _field("string", "Complete file contents.")},
            ["filename", "text"],
        ),
        _tool(
            "inspect_workbook",
            "Read the sheet names and dimensions of an XLSX workbook. Specify a sheet and an A1 range to read cells with their coordinates.",
            {
                "filename": FILENAME,
                "sheet": _field("string", "Sheet to read. Omit to list the workbook's sheets only."),
                "cell_range": _field("string", "A1 range, for example A1:D20. Defaults to the top-left region."),
            },
            ["filename"],
        ),
        _tool(
            "write_workbook",
            "Create an XLSX workbook with one worksheet and the given rows, including any header row.",
            {
                "filename": FILENAME,
                "sheet": _field("string", "Worksheet name. Defaults to Sheet1."),
                "rows": {
                    "type": "array",
                    "items": {"type": "array", "items": CELL_VALUE},
                    "description": "Rows of numbers, strings, booleans or nulls, in worksheet order.",
                },
            },
            ["filename", "rows"],
        ),
        _tool(
            "edit_workbook",
            "Write a copy of an XLSX workbook with explicit per-cell edits. Cells omitted from the edit list are preserved. Formulas are stored without recalculation.",
            {
                "filename": FILENAME,
                "output_filename": FILENAME,
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sheet": _field("string", "Existing sheet name."),
                            "cell": _field("string", "Cell coordinate, for example B6."),
                            "value": CELL_VALUE,
                        },
                        "required": ["sheet", "cell", "value"],
                        "additionalProperties": False,
                    },
                },
            },
            ["filename", "output_filename", "edits"],
        ),
        _tool(
            "inspect_pdf",
            "Read a PDF's page count and page text, with OCR for scanned pages. Supply a query for page matches and short excerpts instead of full page text.",
            {
                "filename": FILENAME,
                "first_page": _field("integer", "First page to read, starting at 1. Defaults to 1."),
                "last_page": _field("integer", "Last page to read, inclusive. Defaults to the first page requested."),
                "query": _field("string", "Optional substring to search case-insensitively across the PDF."),
            },
            ["filename"],
        ),
        _tool(
            "extract_pdf_pages",
            "Save a new PDF containing the selected inclusive range of pages from an existing workspace PDF.",
            {
                "filename": FILENAME,
                "output_filename": FILENAME,
                "first_page": _field("integer", "First page to retain, starting at 1."),
                "last_page": _field("integer", "Last page to retain, inclusive."),
            },
            ["filename", "output_filename", "first_page", "last_page"],
        ),
    ]

    def __init__(self, workspace: Path, cloud):
        self.workspace = workspace.resolve(strict=True)
        self.cloud = cloud

    def invoke(self, name: str, args: dict):
        if name not in {tool["function"]["name"] for tool in self.specifications}:
            raise ValueError(f"Unknown tool: {name}")
        return getattr(self, name)(**args)

    def _path(self, filename: str, suffix: str | None = None) -> Path:
        if not isinstance(filename, str) or not filename or filename in {".", ".."}:
            raise ValueError("Expected a workspace filename")
        if any(ch in filename for ch in ("/", "\\", "\x00")) or len(filename) > 220:
            raise ValueError("Use a filename without a directory component")
        path = self.workspace / filename
        if path.is_symlink() or path.exists() and not path.is_file():
            raise ValueError("Expected a regular file in the workspace")
        if suffix and path.suffix.lower() != suffix:
            raise ValueError(f"Expected a {suffix} file")
        return path

    def _readable(self, filename: str, suffix: str | None = None) -> Path:
        path = self._path(filename, suffix)
        if not path.is_file():
            raise FileNotFoundError(f"No workspace file named {filename}")
        if path.stat().st_size > MAX_DOWNLOAD_BYTES:
            raise ValueError("The file exceeds this tool's size limit")
        return path

    def _metadata(self, path: Path) -> dict:
        return {"filename": path.name, "workspace_path": f"/workspace/{path.name}", "bytes": path.stat().st_size}

    def cloud_list(self, path: str) -> dict:
        return self.cloud.list_folder(path)

    def cloud_download(self, path: str, filename: str | None = None) -> dict:
        target = self._path(filename or path.rsplit("/", 1)[-1])
        content, metadata = self.cloud.download(path)
        if len(content) > MAX_DOWNLOAD_BYTES:
            raise ValueError("The downloaded file exceeds the workspace size limit")
        target.write_bytes(content)
        return {**metadata, **self._metadata(target)}

    def workspace_list(self) -> dict:
        return {
            "files": [
                self._metadata(path)
                for path in sorted(self.workspace.iterdir())
                if path.is_file() and not path.is_symlink()
            ]
        }

    def read_text(self, filename: str, start_line: int = 1, line_count: int = 100) -> dict:
        path = self._readable(filename)
        if not 1 <= start_line or not 1 <= line_count <= 300:
            raise ValueError("Use a 1-based line number and read at most 300 lines")
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        selected = lines[start_line - 1 : start_line - 1 + line_count]
        text = "\n".join(selected)
        return {
            "filename": filename,
            "total_lines": len(lines),
            "first_line": start_line,
            "last_line": start_line + len(selected) - 1,
            "text": text[:MAX_TEXT_CHARS],
            "text_truncated": len(text) > MAX_TEXT_CHARS,
        }

    def write_text(self, filename: str, text: str) -> dict:
        path = self._path(filename)
        if len(text) > 256_000 or path.suffix.lower() not in {".txt", ".csv", ".md", ".tsv", ".tex"}:
            raise ValueError("Write at most 256,000 characters to a text, CSV, TSV, LaTeX or Markdown file")
        path.write_text(text, encoding="utf-8")
        return self._metadata(path)

    def inspect_workbook(self, filename: str, sheet: str | None = None, cell_range: str | None = None) -> dict:
        from openpyxl import load_workbook
        from openpyxl.utils.cell import get_column_letter, range_boundaries

        workbook = load_workbook(self._readable(filename, ".xlsx"), read_only=True, data_only=True, keep_links=False)
        try:
            sheets = [
                {"name": item.title, "max_row": item.max_row, "max_column": item.max_column}
                for item in workbook.worksheets
            ]
            if sheet is None:
                return {"filename": filename, "sheets": sheets}
            selected = workbook[sheet]
            end_col = min(selected.max_column or 12, 12)
            end_row = min(selected.max_row or 30, 30)
            requested = cell_range or f"A1:{get_column_letter(end_col)}{end_row}"
            first_col, first_row, last_col, last_row = range_boundaries(requested)
            if None in (first_col, first_row, last_col, last_row):
                raise ValueError("Specify a complete cell range such as A1:D20")
            if not 1 <= first_col <= last_col <= 16384 or not 1 <= first_row <= last_row <= 1048576:
                raise ValueError("The requested range is outside an XLSX worksheet")
            if (last_col - first_col + 1) * (last_row - first_row + 1) > MAX_WORKSHEET_CELLS:
                raise ValueError(f"Read at most {MAX_WORKSHEET_CELLS} cells at a time")
            rows = []
            remaining = MAX_TEXT_CHARS
            for row_index, row in enumerate(
                selected.iter_rows(
                    min_row=first_row, max_row=last_row, min_col=first_col, max_col=last_col, values_only=True
                ),
                first_row,
            ):
                cells = {}
                for column_index, value in enumerate(row, first_col):
                    if value is None:
                        continue
                    if not isinstance(value, (int, float, bool, str)):
                        value = value.isoformat() if hasattr(value, "isoformat") else str(value)
                    if isinstance(value, str):
                        original_length = len(value)
                        value = value[:min(remaining, 1500)]
                        remaining -= len(value)
                        if original_length > len(value):
                            value += " [truncated]"
                    cells[f"{get_column_letter(column_index)}{row_index}"] = value
                rows.append({"row": row_index, "cells": cells})
            return {"filename": filename, "sheets": sheets, "sheet": sheet, "cell_range": requested, "rows": rows}
        finally:
            workbook.close()

    def write_workbook(self, filename: str, rows: list, sheet: str = "Sheet1") -> dict:
        from openpyxl import Workbook

        path = self._path(filename, ".xlsx")
        if len(rows) > 10_000 or any(not isinstance(row, list) or len(row) > 256 for row in rows):
            raise ValueError("Expected up to 10,000 rows of up to 256 cells each")
        workbook = Workbook()
        workbook.active.title = sheet
        for row in rows:
            workbook.active.append(row)
        from det_artifact import save_workbook_deterministic
        save_workbook_deterministic(workbook, path)
        return {**self._metadata(path), "rows_written": len(rows)}

    def edit_workbook(self, filename: str, output_filename: str, edits: list) -> dict:
        from openpyxl import load_workbook

        path = self._path(output_filename, ".xlsx")
        if len(edits) > 10_000:
            raise ValueError("Write at most 10,000 cell edits at a time")
        workbook = load_workbook(self._readable(filename, ".xlsx"), keep_links=False)
        try:
            for edit in edits:
                coordinate = edit["cell"]
                if not CELL_REFERENCE.fullmatch(coordinate):
                    raise ValueError(f"Invalid cell coordinate: {coordinate}")
                workbook[edit["sheet"]][coordinate] = edit["value"]
            from det_artifact import save_workbook_deterministic
            save_workbook_deterministic(workbook, path)
        finally:
            workbook.close()
        return {**self._metadata(path), "cells_written": len(edits)}

    def inspect_pdf(self, filename: str, first_page: int = 1, last_page: int | None = None, query: str | None = None) -> dict:
        from PyPDF2 import PdfReader

        path = self._readable(filename, ".pdf")
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            page_count = len(reader.pages)
            pdf_data = None

            def page_text(number, allow_ocr=True):
                nonlocal pdf_data
                content = reader.pages[number - 1].extract_text() or ""
                if content.strip():
                    return content, "embedded_text"
                if not allow_ocr:
                    return "", "none"
                from pdf_ocr import ocr_pdf_page

                if pdf_data is None:
                    pdf_data = path.read_bytes()
                return ocr_pdf_page(pdf_data, number - 1), "ocr_rendered_page"

            if query:
                if len(query) > 300:
                    raise ValueError("Search for a substring of 300 characters or less")
                matches = []
                ocr_pages = 0
                pattern = re.compile(re.escape(query), re.IGNORECASE)
                for number in range(1, page_count + 1):
                    content, text_source = page_text(number, allow_ocr=ocr_pages < 4)
                    ocr_pages += text_source == "ocr_rendered_page"
                    match = pattern.search(content)
                    if match:
                        excerpt = content[max(0, match.start() - 180) : match.end() + 240]
                        matches.append({"page": number, "excerpt": excerpt, "text_source": text_source})
                    if len(matches) == 30:
                        break
                return {"filename": filename, "page_count": page_count, "query": query, "matches": matches}
            last_page = first_page if last_page is None else last_page
            if not 1 <= first_page <= last_page <= page_count:
                raise ValueError(f"Select pages within 1–{page_count}")
            if last_page - first_page + 1 > MAX_PDF_PAGES_PER_READ:
                raise ValueError(f"Read at most {MAX_PDF_PAGES_PER_READ} pages at a time")
            pages = []
            char_limit = MAX_TEXT_CHARS // (last_page - first_page + 1)
            for number in range(first_page, last_page + 1):
                content, text_source = page_text(number)
                pages.append({
                    "page": number,
                    "text": content[:char_limit],
                    "text_source": text_source,
                    "truncated": len(content) > char_limit,
                })
            return {"filename": filename, "page_count": page_count, "pages": pages}

    def extract_pdf_pages(self, filename: str, output_filename: str, first_page: int, last_page: int) -> dict:
        from PyPDF2 import PdfReader, PdfWriter

        source = self._readable(filename, ".pdf")
        target = self._path(output_filename, ".pdf")
        with source.open("rb") as stream:
            reader = PdfReader(stream)
            if not 1 <= first_page <= last_page <= len(reader.pages):
                raise ValueError(f"Select pages within 1–{len(reader.pages)}")
            writer = PdfWriter()
            for number in range(first_page - 1, last_page):
                writer.add_page(reader.pages[number])
            from det_artifact import write_pypdf2_deterministic
            result = BytesIO()
            write_pypdf2_deterministic(writer, result)
        target.write_bytes(result.getvalue())
        return {**self._metadata(target), "pages_written": last_page - first_page + 1}
