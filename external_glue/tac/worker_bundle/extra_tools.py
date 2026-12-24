"""Additional typed file operations for a TAC task's private workspace."""

from copy import copy
from io import BytesIO
from pathlib import PurePosixPath
import re
import shutil
import stat
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from file_tools import CELL_VALUE, FILENAME, MAX_DOWNLOAD_BYTES, MAX_TEXT_CHARS, PATH, FileTools, _field, _tool


SHEET = _field("string", "Name of a worksheet.")
ROWS = {"type": "array", "items": {"type": "array", "items": CELL_VALUE}}
MAX_DOCUMENT_XML = 8 * 1024**2
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
O = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
T = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
ODT_MIMETYPE = "application/vnd.oasis.opendocument.text"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

EXTRA_SPECIFICATIONS = [
    _tool("workbook_sheet", "Create an empty worksheet or copy a worksheet inside an XLSX workbook, and save the result.",
          {"filename": FILENAME, "output_filename": FILENAME, "sheet": SHEET,
           "copy_from": _field("string", "Existing worksheet to copy. Omit to create an empty worksheet.")},
          ["filename", "output_filename", "sheet"]),
    _tool("format_workbook", "Set formatting for cells or ranges in an XLSX sheet. Unspecified styles and values are preserved.",
          {"filename": FILENAME, "output_filename": FILENAME, "sheet": SHEET,
           "ranges": {"type": "array", "items": {"type": "string"},
                      "description": "A1 coordinates or rectangular ranges, for example A1, B2:D4."},
           "fill_color": _field("string", "Solid fill color as a six-digit RGB hexadecimal value."),
           "font_color": _field("string", "Font color as a six-digit RGB hexadecimal value."),
           "bold": _field("boolean", "Make the font bold or unbold."),
           "italic": _field("boolean", "Make the font italic or upright."),
           "horizontal_alignment": {"type": "string", "enum": ["general", "left", "center", "right", "fill", "justify", "centerContinuous", "distributed"]},
           "vertical_alignment": {"type": "string", "enum": ["top", "center", "bottom", "justify", "distributed"]},
           "wrap_text": _field("boolean", "Wrap cell contents."),
           "number_format": _field("string", "Excel number format string.")},
          ["filename", "output_filename", "sheet", "ranges"]),
    _tool("write_multi_sheet_workbook", "Create an XLSX workbook with one or more worksheets and their rows.",
          {"filename": FILENAME,
           "sheets": {"type": "array", "items": {"type": "object",
                       "properties": {"name": SHEET, "rows": ROWS}, "required": ["name", "rows"],
                       "additionalProperties": False}}},
          ["filename", "sheets"]),
    _tool("read_document", "Extract paragraph text from a DOCX or ODT document. Paragraph numbers start at 1.",
          {"filename": FILENAME, "first_paragraph": _field("integer", "Defaults to 1."),
           "paragraph_count": _field("integer", "Number of paragraphs, up to 300. Defaults to 100.")}, ["filename"]),
    _tool("write_document", "Create a valid DOCX or ODT containing plain text paragraphs and an optional title.",
          {"filename": FILENAME, "paragraphs": {"type": "array", "items": {"type": "string"}},
           "title": _field("string", "Optional document title.")}, ["filename", "paragraphs"]),
    _tool("copy_workspace_file", "Copy a workspace file under another filename, or rename it with move=true.",
          {"filename": FILENAME, "output_filename": FILENAME,
           "move": _field("boolean", "Rename rather than copy. Defaults to false.")},
          ["filename", "output_filename"]),
    _tool("list_zip_members", "List exact ZIP member names and sizes in archive order. The default view excludes directories and macOS metadata. Use the returned next_offset for the next page.",
          {"filename": FILENAME, "offset": _field("integer", "Zero-based offset. Defaults to 0."),
           "limit": _field("integer", "Members per page, 1 to 100. Defaults to 100."),
           "include_metadata": _field("boolean", "Include macOS metadata files in the listing.")}, ["filename"]),
    _tool("extract_zip", "Extract regular files from a local ZIP archive into your workspace, using their base filenames. Supply optional full archive member names.",
          {"filename": FILENAME, "members": {"type": "array", "items": {"type": "string"},
                                              "description": "Exact member names from list_zip_members. Omit to extract all files except macOS metadata."}},
          ["filename"]),
]
UPLOAD_SPECIFICATION = _tool(
    "cloud_upload", "Upload a local workspace file to the given path in the ownCloud drive.",
    {"filename": FILENAME, "path": PATH}, ["filename", "path"],
)


def _macos_metadata(entry):
    path = PurePosixPath(entry.filename)
    return "__MACOSX" in path.parts or path.name == ".DS_Store" or path.name.startswith("._")


def _rgb(value):
    if value is None:
        return None
    value = value.removeprefix("#")
    if not re.fullmatch(r"[A-Fa-f0-9]{6}", value):
        raise ValueError("Use a six-digit hexadecimal RGB color such as 87CEEB")
    return "FF" + value.upper()


def _sheet_name(workbook, name):
    if not name or len(name) > 31 or re.search(r"[\\/*?:\[\]]", name):
        raise ValueError("Enter an Excel sheet name of at most 31 characters, without \\/:*?[]")
    if any(existing.casefold() == name.casefold() for existing in workbook.sheetnames):
        raise ValueError(f"A worksheet named {name} already exists")


def _save_workbook(workbook, target):
    from det_artifact import save_workbook_deterministic
    with NamedTemporaryFile(dir=target.parent, suffix=".xlsx") as staged:
        save_workbook_deterministic(workbook, staged.name)
        shutil.copyfile(staged.name, target)


def _document_paragraphs(archive, word):
    member = "word/document.xml" if word else "content.xml"
    entry = archive.getinfo(member)
    if entry.file_size > MAX_DOCUMENT_XML:
        raise ValueError("The internal document XML exceeds 8 MiB")
    with archive.open(entry) as stream:
        data = stream.read(MAX_DOCUMENT_XML + 1)
    if len(data) > MAX_DOCUMENT_XML:
        raise ValueError("The internal document XML exceeds 8 MiB")
    if b"\x00" in data or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)\b", data, re.IGNORECASE):
        raise ValueError("Expected document XML encoded as UTF-8 without a DTD")
    paragraph_tags = {W + "p"} if word else {T + "p", T + "h"}
    for _, element in ET.iterparse(BytesIO(data), events=("end",)):
        if element.tag not in paragraph_tags:
            continue
        if word:
            fragments = []
            for item in element.iter():
                if item.tag == W + "t":
                    fragments.append(item.text or "")
                elif item.tag == W + "tab":
                    fragments.append("\t")
                elif item.tag in {W + "br", W + "cr"}:
                    fragments.append("\n")
            yield "".join(fragments)
        else:
            yield "".join(element.itertext())
        element.clear()


def _docx_document(paragraphs, title):
    root = ET.Element(W + "document")
    body = ET.SubElement(root, W + "body")
    for index, text in enumerate(paragraphs):
        paragraph = ET.SubElement(body, W + "p")
        run = ET.SubElement(paragraph, W + "r")
        if index == 0 and title:
            ET.SubElement(ET.SubElement(run, W + "rPr"), W + "b")
        for index, line in enumerate(text.split("\n")):
            if index:
                ET.SubElement(run, W + "br")
            ET.SubElement(run, W + "t", {XML_SPACE: "preserve"}).text = line
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _odt_document(paragraphs, title):
    root = ET.Element(O + "document-content", {O + "version": "1.2"})
    body = ET.SubElement(ET.SubElement(root, O + "body"), O + "text")
    for index, text in enumerate(paragraphs):
        if index == 0 and title:
            paragraph = ET.SubElement(body, T + "h", {T + "outline-level": "1"})
        else:
            paragraph = ET.SubElement(body, T + "p")
        paragraph.text = text
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


class ExtendedFileTools(FileTools):
    """Add document, archive, workbook and optional ownCloud write operations."""

    def __init__(self, workspace, cloud):
        super().__init__(workspace, cloud)
        base = self.specifications
        if cloud is None:
            base = [spec for spec in base if not spec["function"]["name"].startswith("cloud_")]
        self.specifications = [*base, *EXTRA_SPECIFICATIONS]
        if getattr(cloud, "allow_writes", False):
            self.specifications.append(UPLOAD_SPECIFICATION)

    def workbook_sheet(self, filename, output_filename, sheet, copy_from=None):
        from openpyxl import load_workbook

        source = self._readable(filename, ".xlsx")
        target = self._path(output_filename, ".xlsx")
        workbook = load_workbook(source, keep_links=False)
        try:
            _sheet_name(workbook, sheet)
            if copy_from is None:
                workbook.create_sheet(sheet)
            else:
                workbook.copy_worksheet(workbook[copy_from]).title = sheet
            _save_workbook(workbook, target)
        finally:
            workbook.close()
        return {**self._metadata(target), "sheet": sheet}

    def format_workbook(self, filename, output_filename, sheet, ranges, fill_color=None,
                        font_color=None, bold=None, italic=None, horizontal_alignment=None,
                        vertical_alignment=None, wrap_text=None, number_format=None):
        from openpyxl import load_workbook
        from openpyxl.styles import PatternFill
        from openpyxl.utils.cell import range_boundaries

        source = self._readable(filename, ".xlsx")
        target = self._path(output_filename, ".xlsx")
        if not 1 <= len(ranges) <= 100:
            raise ValueError("Specify 1 to 100 ranges")
        bounds = [range_boundaries(item) for item in ranges]
        if not all(None not in box and 1 <= box[0] <= box[2] <= 16384
                   and 1 <= box[1] <= box[3] <= 1048576 for box in bounds):
            raise ValueError("Use cells or bounded rectangular ranges within a worksheet")
        count = sum((c2 - c1 + 1) * (r2 - r1 + 1) for c1, r1, c2, r2 in bounds)
        if count > 100_000:
            raise ValueError("Apply formatting in batches of at most 100000 cells")
        fill_rgb = _rgb(fill_color)
        fill = PatternFill(fill_type="solid", fgColor=fill_rgb) if fill_rgb else None
        font_updates = {key: value for key, value in (
            ("bold", bold), ("italic", italic), ("color", _rgb(font_color)),
        ) if value is not None}
        alignment_updates = {key: value for key, value in (
            ("horizontal", horizontal_alignment), ("vertical", vertical_alignment), ("wrap_text", wrap_text),
        ) if value is not None}
        workbook = load_workbook(source, keep_links=False)
        try:
            worksheet = workbook[sheet]
            for c1, r1, c2, r2 in bounds:
                if fill is not None:
                    for row in worksheet.iter_rows(min_col=c1, max_col=c2, min_row=r1, max_row=r2):
                        for cell in row:
                            cell.fill = fill
                if font_updates or alignment_updates or number_format is not None:
                    for row in worksheet.iter_rows(min_col=c1, max_col=c2, min_row=r1, max_row=r2):
                        for cell in row:
                            if font_updates:
                                font = copy(cell.font)
                                for name, value in font_updates.items():
                                    setattr(font, name, value)
                                cell.font = font
                            if alignment_updates:
                                alignment = copy(cell.alignment)
                                for name, value in alignment_updates.items():
                                    setattr(alignment, name, value)
                                cell.alignment = alignment
                            if number_format is not None:
                                cell.number_format = number_format
            _save_workbook(workbook, target)
        finally:
            workbook.close()
        return {**self._metadata(target), "cells_in_ranges": count}

    def write_multi_sheet_workbook(self, filename, sheets):
        from openpyxl import Workbook

        target = self._path(filename, ".xlsx")
        if not 1 <= len(sheets) <= 30:
            raise ValueError("Provide 1 to 30 worksheets")
        workbook = Workbook()
        workbook.remove(workbook.active)
        total_cells = 0
        try:
            for sheet in sheets:
                name, rows = sheet["name"], sheet["rows"]
                _sheet_name(workbook, name)
                if len(rows) > 10_000 or any(not isinstance(row, list) or len(row) > 256 for row in rows):
                    raise ValueError("Expected up to 10000 rows of up to 256 cells each")
                total_cells += sum(map(len, rows))
                if total_cells > 250_000:
                    raise ValueError("Expected at most 250000 cells across the workbook")
                worksheet = workbook.create_sheet(name)
                for row in rows:
                    worksheet.append(row)
            _save_workbook(workbook, target)
        finally:
            workbook.close()
        return {**self._metadata(target), "sheets": workbook.sheetnames, "cells_written": total_cells}

    def read_document(self, filename, first_paragraph=1, paragraph_count=100):
        path = self._readable(filename)
        if path.suffix.lower() not in {".docx", ".odt"}:
            raise ValueError("Expected a .docx or .odt document")
        if not 1 <= first_paragraph or not 1 <= paragraph_count <= 300:
            raise ValueError("Use a 1-based paragraph number and read at most 300 paragraphs")
        paragraphs = []
        total = 0
        remaining = MAX_TEXT_CHARS
        truncated = False
        try:
            with ZipFile(path) as archive:
                for total, text in enumerate(_document_paragraphs(archive, path.suffix.lower() == ".docx"), 1):
                    if not first_paragraph <= total < first_paragraph + paragraph_count:
                        continue
                    allotted = max(0, remaining - 1)
                    paragraphs.append({"paragraph": total, "text": text[:allotted]})
                    remaining -= min(len(text), allotted) + 1
                    truncated = truncated or len(text) > allotted
        except (BadZipFile, ET.ParseError, KeyError) as error:
            raise ValueError(f"{filename} is not a readable {path.suffix[1:].upper()} document. Check the source file path.") from error
        return {"filename": filename, "paragraphs": paragraphs, "total_paragraphs": total,
                "text_truncated": truncated}

    def write_document(self, filename, paragraphs, title=None):
        path = self._path(filename)
        if path.suffix.lower() not in {".docx", ".odt"}:
            raise ValueError("Expected a .docx or .odt filename")
        paragraphs = [title, *paragraphs] if title else list(paragraphs)
        if len(paragraphs) > 3000 or any(not isinstance(text, str) for text in paragraphs):
            raise ValueError("Expected up to 3000 text paragraphs")
        if sum(map(len, paragraphs)) > 256_000:
            raise ValueError("The document exceeds 256000 characters")
        if any(re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", text) for text in paragraphs):
            raise ValueError("The document text contains an invalid XML character")
        from det_artifact import write_zip_str_deterministic
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            if path.suffix.lower() == ".docx":
                write_zip_str_deterministic(archive, "[Content_Types].xml", '''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>''')
                write_zip_str_deterministic(archive, "_rels/.rels", '''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>''')
                write_zip_str_deterministic(archive, "word/document.xml", _docx_document(paragraphs, title))
            else:
                write_zip_str_deterministic(archive, "mimetype", ODT_MIMETYPE, compress_type=ZIP_STORED)
                write_zip_str_deterministic(archive, "META-INF/manifest.xml", f'''<?xml version="1.0" encoding="UTF-8"?>
<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" manifest:version="1.2">
<manifest:file-entry manifest:full-path="/" manifest:media-type="{ODT_MIMETYPE}" manifest:version="1.2"/>
<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>
</manifest:manifest>''')
                write_zip_str_deterministic(archive, "content.xml", _odt_document(paragraphs, title))
        return {**self._metadata(path), "paragraphs_written": len(paragraphs)}

    def copy_workspace_file(self, filename, output_filename, move=False):
        source = self._readable(filename)
        target = self._path(output_filename)
        if source != target:
            if move:
                source.replace(target)
            else:
                shutil.copyfile(source, target)
        return self._metadata(target)

    def list_zip_members(self, filename, offset=0, limit=100, include_metadata=False):
        if type(offset) is not int or type(limit) is not int or offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Supply a nonnegative offset and a limit between 1 and 100")
        try:
            with ZipFile(self._readable(filename, ".zip")) as archive:
                files = [entry for entry in archive.infolist() if not entry.is_dir()]
        except BadZipFile as error:
            raise ValueError(f"{filename} is not a readable ZIP archive.") from error
        entries = [entry for entry in files if include_metadata or not _macos_metadata(entry)]
        page = entries[offset:offset + limit]
        end = offset + len(page)
        return {"members": [{"name": entry.filename, "bytes": entry.file_size} for entry in page],
                "total": len(entries), "metadata_files": sum(_macos_metadata(entry) for entry in files),
                "next_offset": end if end < len(entries) else None}

    def extract_zip(self, filename, members=None):
        source = self._readable(filename, ".zip")
        with ZipFile(source) as archive:
            entries = [archive.getinfo(member) for member in members] if members is not None else [
                entry for entry in archive.infolist() if not entry.is_dir() and not _macos_metadata(entry)
            ]
            if len(entries) > 100 or sum(entry.file_size for entry in entries) > MAX_DOWNLOAD_BYTES:
                raise ValueError("Extract at most 100 files and 64 MiB of data")
            targets = []
            seen = set()
            for entry in entries:
                relative = PurePosixPath(entry.filename)
                permissions_type = stat.S_IFMT(entry.external_attr >> 16)
                if (entry.is_dir() or relative.is_absolute() or ".." in relative.parts or "\\" in entry.filename
                        or permissions_type not in (0, stat.S_IFREG)):
                    raise ValueError("The ZIP contains an invalid file entry")
                target = self._path(relative.name)
                if target.exists() or target in seen:
                    raise ValueError(f"The workspace already contains or would receive another {target.name}")
                targets.append(target)
                seen.add(target)
            extracted = []
            for entry, target in zip(entries, targets):
                with archive.open(entry) as stream:
                    extracted.append((target, stream.read(entry.file_size + 1)))
            for target, data in extracted:
                target.write_bytes(data)
        return {"files": [self._metadata(target) for target in targets]}

    def cloud_upload(self, filename, path):
        if not getattr(self.cloud, "allow_writes", False):
            raise PermissionError("This task's ownCloud filesystem is read-only")
        source = self._readable(filename)
        return self.cloud.upload(path, source.read_bytes())
