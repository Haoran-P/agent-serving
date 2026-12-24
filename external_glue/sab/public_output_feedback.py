"""Inspect candidate outputs using only public SAB task and input contracts."""

from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
import csv
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat


MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
MAX_NPY_HEADER = 10000
MAX_NAMES = 24
MAX_NAME_LENGTH = 96

# These names are explicit in the published prompts for these instance IDs.
JSON_KEYS = {
    37: ("baseline_hr", "onset_hr", "onset_hr_percent"),
    44: ("sleep_onset", "wake_onset", "total_sleep_duration"),
    92: (
        "common error", "common importance", "high importance",
        "low importance", "distinct error", "distinct importance",
    ),
}
CSV_COLUMNS = {
    58: ("Model", "Rule", "Num persons"),
    67: ("conscientiousness", "openness"),
}
NUMERIC_NPY_DTYPE = re.compile(r"[<>|]([biufc])(\d{1,2})")
NPY_ITEM_SIZES = {
    "b": {1}, "i": {1, 2, 4, 8}, "u": {1, 2, 4, 8}, "f": {2, 4, 8, 16},
    "c": {8, 16, 32},
}


class OutputIssue(ValueError):
    """A bounded, candidate-facing explanation of a public validation issue."""


@contextmanager
def open_regular(candidate: Path, name: str, prefix: tuple[str, ...]):
    """Open only a regular file under the designated scope, without symlinks."""
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or path.parts[:len(prefix)] != prefix
        or len(path.parts) <= len(prefix)
        or ".." in path.parts
    ):
        raise OutputIssue("Path is outside the permitted directory.")
    with ExitStack() as stack:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory = os.open(candidate, dir_flags)
        stack.callback(os.close, directory)
        for part in path.parts[:-1]:
            directory = os.open(part, dir_flags, dir_fd=directory)
            stack.callback(os.close, directory)

        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path.name, flags, dir_fd=directory)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OutputIssue("Expected a regular file.")
        with os.fdopen(fd, "rb", closefd=False) as handle:
            yield handle, info.st_size


def bounded_text(handle, limit: int, label: str) -> str:
    data = handle.read(limit + 1)
    if len(data) > limit:
        raise OutputIssue(f"{label} is too large for public validation.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise OutputIssue(f"{label} is not valid UTF-8.") from None


def display_names(values):
    """Render bounded metadata without control characters or embedded lines."""
    return [
        "".join(char if char.isprintable() else " " for char in value[:MAX_NAME_LENGTH])
        for value in list(values)[:MAX_NAMES]
    ]


def inspect_csv(handle, task_id: int, report: dict, issues: list[str]):
    # A CSV can be larger than the feedback budget. Count rows while streaming.
    text = io.TextIOWrapper(handle, encoding="utf-8-sig", newline="")
    sample = text.read(8192)
    text.seek(0)
    if task_id == 58:
        delimiter = ";"
    else:
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
        except csv.Error:
            delimiter = ","

    header = task_id != 45
    reader = csv.reader(text, delimiter=delimiter, strict=True)
    first = next((row for row in reader if any(field.strip() for field in row)), None)
    if not first:
        raise OutputIssue("CSV has no usable rows.")
    width = len(first)
    row_count = 0 if header else 1
    ragged = 0
    for row in reader:
        if any(field.strip() for field in row):
            row_count += 1
            ragged += len(row) != width

    report.update(delimiter=delimiter, column_count=width, data_rows=row_count)
    if header:
        report["columns"] = display_names(first)
    if not row_count:
        issues.append("CSV contains no data rows.")
    if ragged:
        issues.append(f"{ragged} CSV data rows do not match the first row's column count ({width}).")
    if task_id == 45 and width != 4:
        issues.append(f"The task requests four CSV fields; observed {width}.")
    expected = CSV_COLUMNS.get(task_id, ())
    missing = [column for column in expected if column not in first]
    if missing:
        issues.append("Missing requested CSV columns: " + ", ".join(missing) + ".")
    if task_id == 58 and tuple(first) != expected and not missing:
        issues.append("CSV columns must be ordered Model; Rule; Num persons as specified.")


def reject_json_constant(_value):
    raise OutputIssue("JSON contains a non-finite numeric token.")


def reject_duplicate_keys(pairs):
    mapping = {}
    for key, value in pairs:
        if key in mapping:
            raise OutputIssue("JSON contains a duplicate object key.")
        mapping[key] = value
    return mapping


def inspect_json(handle, task_id: int, report: dict, issues: list[str]):
    text = bounded_text(handle, MAX_JSON_BYTES, "JSON")
    if not text.strip():
        raise OutputIssue("JSON is empty or whitespace-only.")
    try:
        data = json.loads(
            text, parse_constant=reject_json_constant, object_pairs_hook=reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise OutputIssue(f"JSON is malformed at line {exc.lineno}, column {exc.colno}.") from None
    expected = JSON_KEYS.get(task_id, ())
    report["json_type"] = type(data).__name__
    if isinstance(data, dict):
        report.update(key_count=len(data), keys=display_names(data))
        if not data:
            issues.append("JSON object has no fields.")
        missing = [key for key in expected if key not in data]
        if missing:
            issues.append("Missing requested JSON keys: " + ", ".join(missing) + ".")
        if task_id == 92:
            keys_using_underscores = [key for key in missing if key.replace(" ", "_") in data]
            if keys_using_underscores:
                issues.append("Use the exact factor names with spaces as stated in the task.")
            non_numeric = [
                key for key in expected if key in data
                and (type(data[key]) not in (float, int)
                     or isinstance(data[key], float) and not math.isfinite(data[key]))
            ]
            if non_numeric:
                issues.append("These factors must be finite JSON numbers: " + ", ".join(non_numeric) + ".")
    elif expected:
        issues.append("The task requires a JSON object with named fields.")
    elif isinstance(data, list) and not data:
        issues.append("JSON array has no elements.")


def inspect_npy(handle, size: int, report: dict):
    """Validate NPY header and payload size without loading data or allowing pickle."""
    magic = handle.read(8)
    if len(magic) != 8 or magic[:6] != b"\x93NUMPY":
        raise OutputIssue("File does not have a valid NPY header.")
    version = magic[6:]
    if version not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise OutputIssue("Unsupported NPY format version.")
    length_bytes = 2 if version == b"\x01\x00" else 4
    raw_length = handle.read(length_bytes)
    if len(raw_length) != length_bytes:
        raise OutputIssue("NPY header is truncated.")
    header_length = int.from_bytes(raw_length, "little")
    if not 0 < header_length <= MAX_NPY_HEADER:
        raise OutputIssue("NPY header length is outside the supported limit.")
    raw_header = handle.read(header_length)
    if len(raw_header) != header_length:
        raise OutputIssue("NPY header is truncated.")
    encoding = "utf-8" if version == b"\x03\x00" else "latin1"
    try:
        header = ast.literal_eval(raw_header.decode(encoding))
    except (SyntaxError, TypeError, ValueError, RecursionError):
        raise OutputIssue("NPY header is malformed.") from None
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise OutputIssue("NPY header is missing required metadata.")
    shape, dtype = header["shape"], header["descr"]
    if (
        not isinstance(shape, tuple) or len(shape) > 64
        or any(type(size) is not int or size < 0 for size in shape)
        or type(header["fortran_order"]) is not bool
    ):
        raise OutputIssue("NPY shape or layout is invalid.")
    match = NUMERIC_NPY_DTYPE.fullmatch(dtype) if isinstance(dtype, str) else None
    if not match or int(match[2]) not in NPY_ITEM_SIZES[match[1]]:
        raise OutputIssue("Expected a numeric NPY array with a primitive dtype.")

    count = math.prod(shape)
    if not count:
        raise OutputIssue("NPY array has zero elements.")
    if handle.tell() + count * int(match[2]) != size:
        raise OutputIssue("NPY payload size does not match its shape and dtype.")
    report.update(shape=list(shape), dtype=dtype)


def check_factorization(candidate: Path, task: dict, files: dict, issues: list[str]):
    inputs = set(task.get("input_members", ()))
    for suffix, index in (("high", 1), ("low", 2)):
        name = f"benchmark/datasets/jnmf_data/X{index}_conscientiousness.npy"
        prefix = "pred_results/fit_result_conscientiousness_"
        w = files.get(f"{prefix}W_{suffix}.npy", {}).get("shape")
        h = files.get(f"{prefix}H_{suffix}.npy", {}).get("shape")
        if name not in inputs or w is None or h is None:
            continue
        try:
            with open_regular(candidate, name, ("benchmark", "datasets")) as (handle, size):
                input_report = {}
                inspect_npy(handle, size, input_report)
        except (OSError, OutputIssue):
            issues.append(f"Could not verify W_{suffix} @ H_{suffix}.T against the public input.")
            continue
        x = input_report["shape"]
        if (
            len(w) != 2 or len(h) != 2
            or w[1] != h[1] or [w[0], h[0]] != x
        ):
            issues.append(
                f"W_{suffix} @ H_{suffix}.T must reconstruct the public X{index} shape "
                f"{tuple(x)}; observed W_{suffix} {tuple(w)} and H_{suffix} {tuple(h)}."
            )


def inspect_outputs(candidate: Path, task: dict, prompt: str) -> dict:
    """Return bounded metadata and issues for the exact expected public output paths."""
    task_id = task["instance_id"]
    names = task.get("expected_outputs") or [task["output_fname"]]
    files: dict = {}
    issues: list[str] = []
    for name in names:
        report: dict = {"present": False}
        files[name] = report
        file_issues: list[str] = []
        try:
            with open_regular(candidate, name, ("pred_results",)) as (handle, size):
                suffix = PurePosixPath(name).suffix.lower()
                report.update(present=True, size_bytes=size, format=suffix.removeprefix("."))
                if size > MAX_FILE_BYTES:
                    raise OutputIssue("File is too large for public validation.")
                if not size:
                    raise OutputIssue("File is empty.")
                if suffix == ".csv":
                    inspect_csv(handle, task_id, report, file_issues)
                elif suffix == ".json":
                    if size <= MAX_JSON_BYTES:
                        inspect_json(handle, task_id, report, file_issues)
                    else:
                        report["inspection"] = "JSON exceeds the size budget for public schema inspection."
                elif suffix == ".npy":
                    inspect_npy(handle, size, report)
        except FileNotFoundError:
            file_issues.append("Expected output file is missing.")
        except OutputIssue as error:
            file_issues.append(str(error))
        except UnicodeDecodeError:
            file_issues.append("Output is not valid UTF-8.")
        except csv.Error:
            file_issues.append("CSV is malformed or contains a field beyond the supported size.")
        except (OSError, ValueError, RecursionError):
            file_issues.append("Could not open or parse the output as a permitted regular file.")
        issues.extend(f"{name}: {issue}" for issue in file_issues)

    if task_id == 90 and "transpose" in prompt.lower():
        check_factorization(candidate, task, files, issues)
    return {"files": files, "issues": issues}
