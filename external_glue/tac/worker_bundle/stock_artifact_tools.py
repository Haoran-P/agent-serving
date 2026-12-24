"""Typed workspace operations for CSV preparation, plotting, and slide authoring."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from artifact_tools import EXTRA, PYTHON
from file_tools import FILENAME, FileTools, _field, _tool


ROOT = Path(__file__).resolve().parent
DEPENDENCIES = f"{ROOT / '.eval-deps'}:{EXTRA}"
TEXT = {"type": "string"}


def columns(description, maximum=150):
    return {"type": "array", "items": TEXT, "maxItems": maximum, "description": description}


class StockArtifactTools:
    specifications = [
        _tool(
            "clean_csv",
            "Write a cleaned UTF-8 CSV using your explicit column and row operations. Returns input and "
            "output row counts, conversion failures, and remaining missing values. Read the source header first.",
            {
                "filename": FILENAME,
                "output_filename": FILENAME,
                "keep_columns": columns("Existing columns to keep in this order. Omit to keep all columns."),
                "numeric_columns": columns("Convert these columns to numbers. Invalid values become missing."),
                "date_columns": columns("Convert these columns to ISO dates. Invalid dates become missing."),
                "date_format": _field("string", "Optional input format, such as %m/%d/%Y or mixed."),
                "thousands_separator": _field("string", "Optional grouping character to remove from numeric cells."),
                "decimal_separator": _field("string", "Optional numeric decimal character. Defaults to a dot."),
                "strip_numeric_tokens": columns("Optional literal tokens to remove before numeric conversion.", 12),
                "drop_missing": columns("Drop rows missing a value in any of these columns."),
                "deduplicate_by": columns("Keep the first row for each unique combination of these columns."),
                "deduplicate_rows": _field("boolean", "Remove fully duplicate rows. Defaults to false."),
                "sort_by": columns("Sort ascending by these columns in the given order."),
            },
            ["filename", "output_filename"],
        ),
        _tool(
            "plot_csv",
            "Save a labeled PNG using the chosen CSV columns. Supports line plots, rolling means, "
            "histograms, and Pearson correlation matrices. Returns plotted-data statistics for interpretation.",
            {
                "filename": FILENAME,
                "output_filename": FILENAME,
                "chart_type": {"type": "string", "enum": ["line", "histogram", "correlation"]},
                "columns": columns("Exact numeric headers to plot. Choose one for a histogram and 2–10 for correlation.", 10),
                "x_column": _field("string", "Optional line-chart x column. Omit for row numbers."),
                "x_type": {"type": "string", "enum": ["date", "numeric"]},
                "order_by": columns("Sort ascending by these columns before computing changes. Omit to use row order.", 8),
                "moving_average_windows": {
                    "type": "array", "maxItems": 4,
                    "items": {"type": "integer", "minimum": 2, "maximum": 10000},
                    "description": "Overlay trailing means with these row windows on a line chart.",
                },
                "percent_change_columns": columns(
                    "Columns whose plotted values should be consecutive-row percentage changes. "
                    "For a correlation, include the original value and its change as two separate series.", 10
                ),
                "bins": {"type": "integer", "minimum": 5, "maximum": 120, "description": "Histogram bins. Defaults to 35."},
                "title": TEXT,
                "x_label": TEXT,
                "y_label": TEXT,
            },
            ["filename", "output_filename", "chart_type", "columns", "title"],
        ),
        _tool(
            "write_image_presentation",
            "Save a widescreen PowerPoint using your exact slide titles and body paragraphs, with one optional workspace PNG or JPEG per slide.",
            {
                "filename": FILENAME,
                "slides": {
                    "type": "array", "minItems": 1, "maxItems": 30,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "title": TEXT,
                            "body": {"type": "array", "items": TEXT, "maxItems": 12},
                            "image": FILENAME,
                        },
                        "required": ["title", "body"],
                    },
                },
            },
            ["filename", "slides"],
        ),
    ]

    def __init__(self, workspace):
        self.files = FileTools(workspace, None)

    def invoke(self, name, args):
        if name not in {spec["function"]["name"] for spec in self.specifications}:
            raise ValueError(f"Unknown CSV artifact operation: {name}")
        return getattr(self, name)(**args)

    def _call(self, operation, arguments):
        with TemporaryDirectory(prefix="tac-artifact-cache-") as cache:
            env = {
                "PATH": "/usr/bin:/bin",
                "LANG": "C.UTF-8",
                "PYTHONPATH": DEPENDENCIES,
                "MPLCONFIGDIR": cache,
                "MPLBACKEND": "Agg",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            }
            result = subprocess.run(
                [PYTHON, "-B", str(ROOT / "render_stock_artifact.py"), operation],
                input=json.dumps(arguments, allow_nan=False),
                text=True,
                capture_output=True,
                env=env,
                cwd=self.files.workspace,
                timeout=75,
            )
        if result.returncode:
            raise ValueError(result.stderr.strip()[-700:] or "Artifact operation failed.")
        return json.loads(result.stdout)

    def clean_csv(
        self, filename, output_filename, keep_columns=None, numeric_columns=None, date_columns=None,
        date_format=None, thousands_separator=None, decimal_separator=".", strip_numeric_tokens=None,
        drop_missing=None, deduplicate_by=None, deduplicate_rows=False, sort_by=None,
    ):
        arguments = locals().copy()
        del arguments["self"]
        source = self.files._readable(filename, ".csv")
        output = self.files._path(output_filename, ".csv")
        if source == output:
            raise ValueError("Use a different output filename for the cleaned CSV.")
        return self._call("clean_csv", arguments)

    def plot_csv(
        self, filename, output_filename, chart_type, columns, title, x_column=None, x_type="date",
        order_by=None, moving_average_windows=None, percent_change_columns=None, bins=35,
        x_label="", y_label="",
    ):
        arguments = locals().copy()
        del arguments["self"]
        self.files._readable(filename, ".csv")
        self.files._path(output_filename, ".png")
        return self._call("plot_csv", arguments)

    def write_image_presentation(self, filename, slides):
        self.files._path(filename, ".pptx")
        if not isinstance(slides, list) or not 1 <= len(slides) <= 30:
            raise ValueError("Supply 1–30 slides.")
        for slide in slides:
            if not isinstance(slide, dict) or not {"title", "body"} <= slide.keys() <= {"title", "body", "image"}:
                raise ValueError("Each slide needs a title and body with an optional image.")
            title, body = slide["title"], slide["body"]
            if not isinstance(title, str) or not title.strip() or len(title) > 240:
                raise ValueError("Each title needs 1–240 characters.")
            if not isinstance(body, list) or len(body) > 12 or any(
                not isinstance(paragraph, str) or len(paragraph) > 1200 for paragraph in body
            ):
                raise ValueError("Each body can contain up to 12 paragraphs of at most 1,200 characters.")
            if "image" in slide:
                path = self.files._readable(slide["image"])
                if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    raise ValueError("Slides can embed a workspace PNG or JPEG.")
        return self._call("write_image_presentation", {"filename": filename, "slides": slides})
