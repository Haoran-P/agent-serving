"""Execute the selected CSV or presentation operation in the task workspace."""

from contextlib import contextmanager
from io import BytesIO
import json
import math
import os
from pathlib import Path
import stat
import sys
from tempfile import NamedTemporaryFile
from textwrap import fill


CSV_BYTES = 16 * 1024**2
IMAGE_BYTES = 12 * 1024**2
MAX_ROWS = 250_000
COLORS = ("#176d74", "#cc6649", "#6771a7", "#946715", "#4c7d45", "#a34b74")


def workspace_file(name, suffixes):
    if (
        not isinstance(name, str) or not name or len(name) > 220
        or any(char in name for char in ("/", "\\", "\x00"))
    ):
        raise ValueError("Use a workspace filename without a directory component.")
    path = Path(name)
    if path.suffix.lower() not in suffixes:
        raise ValueError(f"Expected a workspace file with extension {', '.join(suffixes)}.")
    return path


@contextmanager
def read_file(path, size_limit):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        status = os.fstat(stream.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_size > size_limit:
            raise ValueError("Expected a regular workspace file within the size limit.")
        yield stream


@contextmanager
def pending_output(path):
    with NamedTemporaryFile(dir=".", suffix=path.suffix, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def metadata(path):
    return {"filename": path.name, "workspace_path": f"/workspace/{path.name}", "bytes": path.stat().st_size}


def read_csv(filename):
    import pandas as pd

    with read_file(workspace_file(filename, {".csv"}), CSV_BYTES) as stream:
        frame = pd.read_csv(stream, encoding="utf-8-sig", dtype=str, keep_default_na=False, nrows=MAX_ROWS + 1)
    if frame.shape[0] > MAX_ROWS or frame.shape[1] > 150:
        raise ValueError(f"CSV limit is {MAX_ROWS:,} rows and 150 columns.")
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("CSV has duplicate column names after trimming spaces.")
    return frame.apply(lambda column: column.str.strip()).replace("", None)


def selected_columns(frame, names, maximum=150):
    if names is None:
        return []
    if not isinstance(names, list) or len(names) > maximum or any(not isinstance(name, str) for name in names):
        raise ValueError(f"Supply at most {maximum} CSV column names.")
    if len(set(names)) != len(names):
        raise ValueError("Each selected column name must be unique.")
    unknown = [name for name in names if name not in frame.columns]
    if unknown:
        raise ValueError(f"Unknown CSV columns: {unknown}. Available columns: {list(frame.columns)[:30]}")
    return names


def numeric_series(series):
    import numpy as np
    import pandas as pd

    converted = pd.to_numeric(series, errors="coerce")
    return converted.where(np.isfinite(converted))


def clean_csv(
    filename, output_filename, keep_columns, numeric_columns, date_columns, date_format,
    thousands_separator, decimal_separator, strip_numeric_tokens, drop_missing,
    deduplicate_by, deduplicate_rows, sort_by,
):
    import pandas as pd

    frame = read_csv(filename)
    output = workspace_file(output_filename, {".csv"})
    rows_input = len(frame)
    numeric_columns = selected_columns(frame, numeric_columns)
    date_columns = selected_columns(frame, date_columns)
    keep_columns = selected_columns(frame, keep_columns)
    drop_missing = selected_columns(frame, drop_missing)
    deduplicate_by = selected_columns(frame, deduplicate_by)
    sort_by = selected_columns(frame, sort_by)
    if set(numeric_columns) & set(date_columns):
        raise ValueError("Use either numeric or date conversion for a column.")
    if thousands_separator is not None and (not isinstance(thousands_separator, str) or len(thousands_separator) != 1):
        raise ValueError("Supply one thousands separator character.")
    if not isinstance(decimal_separator, str) or len(decimal_separator) != 1 or decimal_separator == thousands_separator:
        raise ValueError("Use a single decimal separator distinct from the thousands separator.")
    if date_format is not None and (not isinstance(date_format, str) or len(date_format) > 80):
        raise ValueError("Supply a date format of at most 80 characters.")
    if not isinstance(deduplicate_rows, bool):
        raise ValueError("deduplicate_rows must be true or false.")
    if strip_numeric_tokens is None:
        strip_numeric_tokens = []
    if (
        not isinstance(strip_numeric_tokens, list) or len(strip_numeric_tokens) > 12
        or any(not isinstance(token, str) or not 1 <= len(token) <= 16 for token in strip_numeric_tokens)
    ):
        raise ValueError("Supply up to 12 numeric tokens, each 1–16 characters.")
    invalid = {}
    for name in numeric_columns:
        values = frame[name]
        if thousands_separator:
            values = values.str.replace(thousands_separator, "", regex=False)
        for token in strip_numeric_tokens:
            values = values.str.replace(token, "", regex=False)
        if decimal_separator != ".":
            values = values.str.replace(decimal_separator, ".", regex=False)
        converted = numeric_series(values)
        invalid[name] = int((frame[name].notna() & converted.isna()).sum())
        frame[name] = converted

    for name in date_columns:
        converted = pd.to_datetime(frame[name], format=date_format, errors="coerce", utc=True)
        invalid[name] = int((frame[name].notna() & converted.isna()).sum())
        frame[name] = converted.dt.strftime("%Y-%m-%d")

    if drop_missing:
        frame = frame.dropna(subset=drop_missing)
    dropped_missing = rows_input - len(frame)
    if deduplicate_rows:
        frame = frame.drop_duplicates()
    if deduplicate_by:
        frame = frame.drop_duplicates(subset=deduplicate_by)
    if sort_by:
        frame = frame.sort_values(sort_by, kind="stable")
    if keep_columns:
        frame = frame[keep_columns]
    with pending_output(output) as pending:
        frame.to_csv(pending, index=False)
    return {
        **metadata(output),
        "input_rows": rows_input,
        "output_rows": len(frame),
        "rows_dropped_missing": dropped_missing,
        "rows_dropped_duplicate": rows_input - dropped_missing - len(frame),
        "conversion_failures": invalid,
        "remaining_missing": {name: int(value) for name, value in frame.isna().sum().items()},
    }


def finite(value):
    return round(float(value), 8) if math.isfinite(value) else None


def summary(series):
    values = series.dropna()
    if values.empty:
        return {"count": 0}
    return {
        "count": len(values),
        "first": finite(values.iloc[0]), "last": finite(values.iloc[-1]),
        "min": finite(values.min()), "max": finite(values.max()),
        "mean": finite(values.mean()), "median": finite(values.median()),
        "std": finite(values.std()),
        "p05": finite(values.quantile(.05)), "p95": finite(values.quantile(.95)),
    }


def plot_csv(
    filename, output_filename, chart_type, columns, title, x_column, x_type, order_by,
    moving_average_windows, percent_change_columns, bins, x_label, y_label,
):
    import matplotlib.dates as dates
    from matplotlib import pyplot as plt
    from matplotlib.ticker import StrMethodFormatter
    import numpy as np
    import pandas as pd

    output = workspace_file(output_filename, {".png"})
    frame = read_csv(filename)
    columns = selected_columns(frame, columns, maximum=10)
    order_by = selected_columns(frame, order_by, maximum=8)
    percent_change_columns = selected_columns(frame, percent_change_columns, maximum=10)
    windows = [] if moving_average_windows is None else moving_average_windows
    if not isinstance(windows, list) or len(windows) > 4 or any(
        type(window) is not int or not 2 <= window <= 10_000 for window in windows
    ):
        raise ValueError("Supply at most four integer moving-average windows between 2 and 10,000.")
    if chart_type not in {"line", "histogram", "correlation"} or not columns:
        raise ValueError("Choose line, histogram, or correlation and supply columns.")
    if chart_type == "histogram" and (len(columns) != 1 or type(bins) is not int or not 5 <= bins <= 120):
        raise ValueError("Histograms require one numeric column and 5–120 bins.")
    if chart_type != "line" and (x_column is not None or windows):
        raise ValueError("x_column and moving_average_windows are for line charts.")
    if any(not isinstance(label, str) or len(label) > 200 for label in (title, x_label, y_label)):
        raise ValueError("Limit chart title and axis labels to 200 characters.")
    if not set(percent_change_columns).issubset(columns):
        raise ValueError("Select each percent_change_columns entry in columns too.")
    if order_by:
        frame = frame.sort_values(order_by, kind="stable")
    if x_column is not None:
        selected_columns(frame, [x_column])
        if x_type == "date":
            x = pd.to_datetime(frame[x_column], errors="coerce", utc=True).dt.tz_convert(None)
        elif x_type == "numeric":
            x = numeric_series(frame[x_column])
        else:
            raise ValueError("x_type must be date or numeric.")
        frame = frame.assign(**{"": x}).dropna(subset=[""]).sort_values("", kind="stable")
        x = frame.pop("")
    else:
        x = pd.Series(np.arange(1, len(frame) + 1), index=frame.index)

    series = pd.DataFrame({name: numeric_series(frame[name]) for name in columns}, index=frame.index)
    for name in percent_change_columns:
        change = series[name].pct_change(fill_method=None).mul(100).replace([np.inf, -np.inf], np.nan)
        label = f"{name} change (%)"
        if label in series.columns:
            label = f"Consecutive change (%) in {name}"
        if label in series.columns:
            raise ValueError("Rename the existing column that conflicts with the percentage-change label.")
        if chart_type != "correlation":
            series = series.drop(columns=name)
        series[label] = change
    if series.empty or not series.notna().any(axis=0).all():
        raise ValueError("Each displayed series needs some valid numeric observations.")
    if chart_type == "correlation" and not 2 <= series.shape[1] <= 10:
        raise ValueError("A correlation matrix requires 2–10 series including any derived changes.")

    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    stats = {"series": {name: summary(series[name]) for name in series}}
    try:
        ax.set_title(fill(title, 65), loc="left", fontsize=16, fontweight="bold", color="#18334b", pad=12)
        if chart_type == "correlation":
            correlation = series.corr(method="pearson")
            image = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu")
            labels = [fill(name, 15) for name in correlation.columns]
            ticks = range(len(labels))
            ax.set_xticks(ticks, labels, rotation=30, ha="right")
            ax.set_yticks(ticks, labels)
            for row, values in enumerate(correlation.to_numpy()):
                for column, value in enumerate(values):
                    ax.text(
                        column, row, f"{value:.2f}" if np.isfinite(value) else "N/A",
                        ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > .65 else "#18334b",
                    )
            fig.colorbar(image, ax=ax, shrink=.85, label="Pearson correlation")
            stats["correlation"] = {
                row: {column: finite(correlation.at[row, column]) for column in correlation}
                for row in correlation.index
            }
        else:
            ax.grid(axis="y", color="#dce4e8", linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if chart_type == "histogram":
                values = series.iloc[:, 0].dropna()
                ax.hist(values, bins=bins, color=COLORS[0], edgecolor="white", linewidth=.5)
                ax.set_xlabel(x_label or series.columns[0])
                ax.set_ylabel(y_label or "Observations")
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.4g}"))
                stats["above_zero"] = int((values > 0).sum())
                stats["below_zero"] = int((values < 0).sum())
            else:
                stats["moving_averages"] = {}
                if x_column is not None and x_type == "date":
                    locator = dates.AutoDateLocator()
                    ax.xaxis.set_major_locator(locator)
                    ax.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
                    stats["x_range"] = [x.iloc[0].date().isoformat(), x.iloc[-1].date().isoformat()]
                for index, name in enumerate(series):
                    ax.plot(x, series[name], label=name, color=COLORS[index % len(COLORS)], linewidth=1.5)
                    for window_index, window in enumerate(dict.fromkeys(windows), start=1):
                        moving = series[name].rolling(window, min_periods=window).mean()
                        if moving.notna().any():
                            color = COLORS[(index + window_index) % len(COLORS)]
                            ax.plot(x, moving, label=f"{name} · {window}-row MA", color=color, linewidth=1.3)
                        stats["moving_averages"][f"{name} ({window} rows)"] = summary(moving)
                if len(series.columns) > 1 or windows:
                    ax.legend(frameon=False, fontsize=9)
                ax.set_xlabel(x_label or x_column or "Row")
                ax.set_ylabel(y_label or (series.columns[0] if len(series.columns) == 1 else "Value"))
        with pending_output(output) as pending:
            fig.savefig(pending, dpi=150, format="png", facecolor="white")
    finally:
        plt.close(fig)
    return {**metadata(output), **stats}


def write_image_presentation(filename, slides):
    from PIL import Image
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_AUTO_SIZE
    from pptx.util import Inches, Pt

    def add_text(slide, x, y, width, height, lines, size, color, bold=False):
        frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height)).text_frame
        frame.word_wrap = True
        frame.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
        frame.margin_left = frame.margin_right = Pt(0)
        for index, text in enumerate(lines):
            paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            paragraph.text = text
            paragraph.space_after = Pt(10 if len(lines) < 5 else 6)
            paragraph.font.name = "Aptos"
            paragraph.font.size = Pt(size)
            paragraph.font.bold = bold
            paragraph.font.color.rgb = RGBColor.from_string(color)

    output = workspace_file(filename, {".pptx"})
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    for item in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string("FDFEFE")
        add_text(slide, .52, .32, 12.3, 1.02, [item["title"]], 32, "18334B", True)
        body = item["body"]
        if "image" in item:
            path = workspace_file(item["image"], {".png", ".jpg", ".jpeg"})
            with read_file(path, IMAGE_BYTES) as stream:
                picture = BytesIO(stream.read(IMAGE_BYTES + 1))
            if picture.getbuffer().nbytes > IMAGE_BYTES:
                raise ValueError("Image exceeds the file size limit.")
            with Image.open(picture) as image:
                width, height = image.size
                if image.format not in {"PNG", "JPEG"} or width * height > 20_000_000:
                    raise ValueError("Use a PNG or JPEG with at most 20 million pixels.")
                image.verify()
            picture.seek(0)
            panel_width = 8.65 if body else 12.3
            scale = min(panel_width / width, 5.72 / height)
            width, height = width * scale, height * scale
            slide.shapes.add_picture(
                picture, Inches(.52 + (panel_width - width) / 2), Inches(1.45 + (5.72 - height) / 2),
                width=Inches(width), height=Inches(height),
            )
            if body:
                add_text(slide, 9.6, 1.65, 3.18, 5.4, body, 19, "31485B")
        elif body:
            add_text(slide, .55, 1.7, 11.75, 5.4, body, 25, "31485B")
    with pending_output(output) as pending:
        from det_artifact import save_pptx_deterministic
        save_pptx_deterministic(presentation, pending)
    return {**metadata(output), "slides": len(presentation.slides)}


OPERATIONS = {
    "clean_csv": clean_csv,
    "plot_csv": plot_csv,
    "write_image_presentation": write_image_presentation,
}


if __name__ == "__main__":
    try:
        result = OPERATIONS[sys.argv[1]](**json.load(sys.stdin))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except Exception as failure:
        print(f"{type(failure).__name__}: {failure}", file=sys.stderr)
        sys.exit(1)
