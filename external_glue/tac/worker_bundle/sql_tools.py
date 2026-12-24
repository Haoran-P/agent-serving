"""Workspace-only SQLite and ODS tools with bounded reads and query execution."""
import csv
import re
import sqlite3
from zipfile import ZipFile
from xml.etree import ElementTree as ET

from extra_tools import ExtendedFileTools
from file_tools import _tool, _field, FILENAME

TABLE_NS = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
OFFICE_NS = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
TEXT_NS = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}

def identifier(value):
    if not value or len(value) > 160 or "\x00" in value:
        raise ValueError("Invalid SQLite identifier.")
    return '"' + value.replace('"', '""') + '"'

def permit_sql(action, a, b, _db, _source):
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA):
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and (b or "").lower() in {"load_extension", "readfile", "writefile"}:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK

class DataTools(ExtendedFileTools):
    def __init__(self, workspace, cloud, *, data_enabled=False):
        super().__init__(workspace, cloud)
        if data_enabled:
            self.specifications = [*self.specifications, *self.data_specs]

    data_specs = [
        _tool("execute_sqlite", "Execute one SQLite statement against a database in /workspace. "
              "CREATE TABLE and INSERT are supported. SELECT returns up to 120 rows.",
              {"filename": FILENAME, "statement": _field("string", "One SQL statement.")},
              ["filename", "statement"]),
        _tool("import_xlsx_sqlite", "Import one workspace XLSX worksheet (first row is the header) into a named SQLite table. Values retain numbers and text; dates use ISO format. Query or join imported tables with execute_sqlite.",
              {"filename":_field("string","Destination SQLite database basename, e.g. analysis.db; created if missing."),
               "xlsx_name":_field("string","Source XLSX basename, e.g. input.xlsx."),
               "sheet":_field("string","Worksheet name, defaults to active sheet."),
               "table":_field("string","New table name. Import creates the table from the header; use a name not already in the database.")},
              ["filename","xlsx_name","table"]),
        _tool("import_csv_sqlite", "Create a named table from a UTF-8 CSV with a header. "
              "Column names match the header, and values that represent numbers are converted when SQLite reads them.",
              {"filename": FILENAME, "csv_name": FILENAME, "table": _field("string", "Destination table name.")},
              ["filename", "csv_name", "table"]),
        _tool("inspect_ods", "List ODS spreadsheets or read a limited row range from a specified sheet.",
              {"filename": FILENAME, "sheet": _field("string", "Sheet name, omitted to list sheets."),
               "first_row": _field("integer", "First row, 1-based."),
               "row_count": _field("integer", "Number of rows, maximum 100.")}, ["filename"]),
    ]

    def db_path(self, filename):
        path = self._path(filename)
        if path.suffix.lower() not in SQLITE_SUFFIXES or path.is_symlink():
            raise ValueError("Use a local .db, .sqlite, or .sqlite3 filename.")
        return path

    def execute_sqlite(self, filename, statement):
        if len(statement) > 28_000 or not re.match(r"^\s*(SELECT|WITH|CREATE|INSERT|UPDATE|DELETE|DROP|ALTER)\b", statement, re.I):
            raise ValueError("Use a single SELECT or standard table statement.")
        path = self.db_path(filename)
        with sqlite3.connect(path) as db:
            db.enable_load_extension(False)
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("PRAGMA max_page_count = 8192")
            db.set_authorizer(permit_sql)
            steps = 0
            def timeout():
                nonlocal steps
                steps += 1
                return steps > 2000
            db.set_progress_handler(timeout, 1000)
            try:
                cur = db.execute(statement)
                rows = cur.fetchmany(121) if cur.description else []
                columns = [entry[0] for entry in cur.description] if cur.description else []
                data = [[("<binary>" if isinstance(value, bytes) else value[:1000] if isinstance(value, str) else value)
                         for value in row] for row in rows[:120]]
                if sum(len(str(row)) for row in data) > 22_000:
                    data = data[:20]
                return {"filename": filename, "columns": columns, "rows": data,
                        "truncated": len(rows) > len(data), "rows_affected": cur.rowcount}
            except sqlite3.Warning as warning:
                raise ValueError("Submit one SQLite statement per call. Use a separate call for each statement.") from warning
            except sqlite3.Error as error:
                raise ValueError(f"SQLite: {error}") from error

    def import_xlsx_sqlite(self, filename, xlsx_name, table, sheet=None):
        from openpyxl import load_workbook
        from datetime import date, time
        dest=self.db_path(filename)
        book=load_workbook(self._readable(xlsx_name,".xlsx"),read_only=True,data_only=True,keep_links=False)
        try:
            ws=book[sheet] if sheet else book.active
            if ws.max_row>100001 or not 1<=ws.max_column<=150 or ws.max_row*ws.max_column>1500000:
                raise ValueError("Worksheet exceeds the supported row or column limits.")
            rows=iter(ws.values)
            headers=next(rows,())
            if not headers or any(not isinstance(x,str) or not x.strip() for x in headers):
                raise ValueError("Provide a worksheet with one text header per column.")
            target=identifier(table)
            with sqlite3.connect(dest) as db:
                db.execute("BEGIN")
                db.execute("PRAGMA max_page_count = 8192")
                db.execute("CREATE TABLE "+target+" ("+", ".join(identifier(x) for x in headers)+")")
                insert="INSERT INTO "+target+" VALUES ("+",".join("?" for _ in headers)+")"
                count=0
                for row in rows:
                    if all(x is None for x in row): continue
                    values=[x.isoformat() if isinstance(x,(date,time)) else x for x in row]
                    db.execute(insert,values)
                    count+=1
            return {"filename":filename,"table":table,"sheet":ws.title,"columns":list(headers),"rows_imported":count}
        except sqlite3.Error as error:
            raise ValueError(f"SQLite: {error}") from error
        finally:
            book.close()

    def import_csv_sqlite(self, filename, csv_name, table):
        dest = self.db_path(filename)
        source = self._readable(csv_name, ".csv")
        if source.stat().st_size > 14 * 1024**2:
            raise ValueError("CSV exceeds the import size limit.")
        with source.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            columns = next(reader, [])
            if not 1 <= len(columns) <= 150:
                raise ValueError("CSV header must contain between 1 and 150 columns.")
            fields = [identifier(column) + " NUMERIC" for column in columns]
            target = identifier(table)
            row_count = 0
            try:
                with sqlite3.connect(dest) as db:
                    db.execute(f"CREATE TABLE {target} ({', '.join(fields)})")
                    insert = f"INSERT INTO {target} VALUES ({', '.join('?' for _ in columns)})"
                    for row in reader:
                        if not row:
                            continue
                        if len(row) != len(columns) or row_count >= 100_000:
                            raise ValueError("CSV row width or total row count exceeds supported limits.")
                        db.execute(insert, row)
                        row_count += 1
            except sqlite3.Error as error:
                raise ValueError(f"SQLite: {error}") from error
        return {"filename":filename, "table":table, "columns":columns, "rows_imported":row_count}

    def inspect_ods(self, filename, sheet=None, first_row=1, row_count=25):
        path = self._readable(filename, ".ods")
        if not 1 <= first_row <= 50_000 or not 1 <= row_count <= 100:
            raise ValueError("ODS row ranges are one-based and limited to 100 rows.")
        with ZipFile(path) as zipped:
            part = zipped.getinfo("content.xml")
            if part.file_size > 8 * 1024**2:
                raise ValueError("ODS content XML exceeds the size limit.")
            tree = ET.fromstring(zipped.read(part))
        document = tree.find(f"{OFFICE_NS}body/{OFFICE_NS}spreadsheet")
        if document is None:
            raise ValueError("ODS document has no spreadsheet.")
        sheets = {item.get(TABLE_NS+"name"):item for item in document.findall(TABLE_NS+"table")}
        if sheet is None:
            return {"filename":filename, "sheets":list(sheets)}
        end = first_row + row_count
        rows = []
        number = 1
        for row in sheets[sheet].iter(TABLE_NS+"table-row"):
            repeat = int(row.get(TABLE_NS+"number-rows-repeated", "1"))
            if number >= end:
                break
            if number + repeat > first_row:
                values = []
                for cell in list(row):
                    if cell.tag not in (TABLE_NS+"table-cell", TABLE_NS+"covered-table-cell"):
                        continue
                    contents = " ".join("".join(p.itertext()) for p in cell.findall(TEXT_NS+"p"))
                    value = contents or cell.get(OFFICE_NS+"value") or None
                    copies = min(int(cell.get(TABLE_NS+"number-columns-repeated", "1")), 100-len(values))
                    values.extend([value[:250] if value else None] * copies)
                    if len(values) == 100:
                        break
                while values and values[-1] is None:
                    values.pop()
                rows.extend({"row": row_no, "values": values}
                            for row_no in range(max(number, first_row), min(number + repeat, end)))
            number += repeat
        return {"filename":filename, "sheet":sheet, "rows":rows}
