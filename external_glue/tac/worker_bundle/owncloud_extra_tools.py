"""Additional isolated ownCloud document and share tools for TAC."""

from pathlib import Path, PurePosixPath
import re
from urllib.parse import quote, urlencode, urlsplit
import xml.etree.ElementTree as ET

from extra_tools import ExtendedFileTools
from file_tools import FILENAME, PATH, _field, _tool
from runtime import OWNCLOUD_PORT, OWNCLOUD_SERVER, cloud_path, record, request


SHARES = "/ocs/v1.php/apps/files_sharing/api/v1/shares"
PUBLIC_PATH = re.compile(r"/(?:index\.php/)?s/([A-Za-z0-9]{5,100})(?:/download)?")
PDF_BATCH = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "filename": FILENAME,
            "fields": {"type": "object", "additionalProperties": {"type": "string"}},
        },
        "required": ["filename", "fields"],
        "additionalProperties": False,
    },
}
FILE_BATCH = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"filename": FILENAME, "paragraphs": {"type": "array", "items": {"type": "string"}}},
        "required": ["filename", "paragraphs"],
        "additionalProperties": False,
    },
}


def download_public_xlsx(link, path):
    """Read a real public share through the isolated instance, without shell evaluation."""
    if not isinstance(link, str):
        return False
    parsed = urlsplit(link.strip())
    match = PUBLIC_PATH.fullmatch(parsed.path)
    if parsed.scheme != "http" or parsed.netloc != OWNCLOUD_SERVER or parsed.query or parsed.fragment or not match:
        return False
    code, data = request(OWNCLOUD_PORT, "GET", "/index.php/s/" + match[1] + "/download",
                         headers={"Host": OWNCLOUD_SERVER})
    if code != 200 or not data.startswith(b"PK\x03\x04"):
        return False
    Path(path).write_bytes(data)
    return True


class OwnCloudExtraTools(ExtendedFileTools):
    """Expose only configured operations and remove any new shares and folders."""

    def __init__(self, workspace, cloud, options):
        super().__init__(workspace, cloud)
        self.options = options
        self.created_folders = set()
        self.shares = {}
        self.specifications = []
        if options.get("image_ocr"):
            self.specifications.append(_tool(
                "read_image_text", "Read workspace image text, preserving ruled tables by row and column. Optionally select a rectangular crop.",
                {"filename": FILENAME, "language": {
                    "type": "string", "enum": options["image_ocr"],
                    "description": "Language for OCR, eng for English or chi_sim for simplified Chinese.",
                }, "first_section": _field("integer", "First top-to-bottom section to read, starting at 1."),
                 "section_count": _field("integer", "Read this many adjacent sections, between 1 and 3."),
                 "crop": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4,
                          "description": "Optional left, top, right, bottom crop in original image pixels."}},
                ["filename", "language"],
            ))
        if options.get("share_outputs"):
            self.specifications.append(_tool(
                "cloud_create_file_share", "Return a working read-only public share link in this company drive.",
                {"path": PATH}, ["path"],
            ))
        if options.get("regression"):
            self.specifications.append(_tool(
                "fit_tabular_regressor",
                "Fit a scikit-learn regression pipeline on a training CSV, check the last 20% as a holdout, "
                "refit on all training rows, and write one prediction column for a separate input CSV. "
                "Only provide numeric predictors that exist in both CSVs.",
                {"train_filename": FILENAME, "predict_filename": FILENAME, "output_filename": FILENAME,
                 "target": _field("string", "Numeric target column in the training CSV and prediction output."),
                 "predictors": {"type": "array", "items": {"type": "string"}},
                 "estimator": {"type": "string", "enum": ["linear", "ridge", "random_forest", "hist_gradient"]}},
                ["train_filename", "predict_filename", "output_filename", "target", "predictors", "estimator"],
            ))
        if any(options.get(name) for name in ("pdf_form_folder","odt_folder","cloud_output_directory")):
            self.specifications.append(_tool(
                "cloud_create_output_folder", "Create the task's designated new output folder.",
                {"path": PATH}, ["path"],
            ))
        if options.get("workspace_pdf_forms") and not options.get("pdf_form_folder"):
            self.specifications.extend([
                _tool("read_pdf_form", "List writable fields, labels and choices in a workspace PDF form.",
                      {"filename": FILENAME}, ["filename"]),
                _tool("fill_pdf_forms", "Save separate copies of a PDF template with values you specify.",
                      {"template_filename": FILENAME, "documents": PDF_BATCH}, ["template_filename", "documents"]),
            ])
        if options.get("pdf_form_folder"):
            self.specifications.extend([
                _tool("read_pdf_form", "List writable fields, labels and choices in a workspace PDF form.",
                      {"filename": FILENAME}, ["filename"]),
                _tool("fill_pdf_forms", "Save multiple separate copies of the PDF template with explicit field values. "
                      "For checkboxes use a listed on-state or Off.",
                      {"template_filename": FILENAME, "documents": PDF_BATCH}, ["template_filename", "documents"]),
                _tool("cloud_upload_pdf_batch", "Upload workspace PDF forms to the designated task folder.",
                      {"folder": PATH, "filenames": {"type": "array", "items": FILENAME}},
                      ["folder", "filenames"]),
            ])
        if options.get("odt_folder"):
            self.specifications.extend([
                _tool("write_odt_batch", "Create multiple ODT documents from the supplied model-written paragraphs.",
                      {"documents": FILE_BATCH}, ["documents"]),
                _tool("cloud_upload_odt_batch", "Upload workspace ODT files to the designated task folder.",
                      {"folder": PATH, "filenames": {"type": "array", "items": FILENAME}},
                      ["folder", "filenames"]),
            ])

    def read_image_text(self, filename, language, first_section=1, section_count=1, crop=None):
        from PIL import Image, ImageOps
        import tesserocr
        from pdf_ocr import TESSDATA

        if language not in self.options["image_ocr"]:
            raise ValueError("Unsupported OCR language for this task.")
        if first_section < 1 or not 1 <= section_count <= 3:
            raise ValueError("Specify a 1-based section and read between 1 and 3 sections.")
        path = self._readable(filename)
        segments = []
        with Image.open(path) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Image exceeds supported OCR dimensions.")
            from table_ocr import table_layout, _cell_text
            source = ImageOps.exif_transpose(image)
            width, height = source.size
            left = crop_top = 0
            if crop is not None:
                if (not isinstance(crop, list) or len(crop) != 4 or not all(type(v) is int for v in crop)
                        or not (0 <= crop[0] < crop[2] <= width and 0 <= crop[1] < crop[3] <= height)):
                    raise ValueError("Crop must be [left, top, right, bottom] within the image.")
                left, crop_top = crop[:2]
                source = source.crop(tuple(crop))
            step = min(2600, max(1200, source.width * 2))
            total_sections = (source.height + step - 1) // step
            if first_section > total_sections:
                raise ValueError(f"The image has only {total_sections} OCR sections.")
            with tesserocr.PyTessBaseAPI(path=str(TESSDATA), lang=language) as ocr:
                last_section = min(total_sections, first_section + section_count - 1)
                for section in range(first_section, last_section + 1):
                    top = max(0, (section - 1) * step - 100)
                    bottom = min(source.height, section * step + 100)
                    panel = source.crop((0, top, source.width, bottom))
                    grid = table_layout(panel, ocr, left, crop_top + top)
                    if grid:
                        segments.append({"section": section, **grid})
                        continue
                    if crop is not None:
                        segments.append({"section": section, "text": _cell_text(ocr, panel.convert("L"))})
                        continue
                    grey = ImageOps.autocontrast(panel.convert("L"))
                    scale = min(2, max(1, 1400 / grey.width))
                    if scale > 1:
                        size = tuple(round(n * scale) for n in grey.size)
                        grey = grey.resize(size, Image.Resampling.LANCZOS)
                    ocr.SetPageSegMode(tesserocr.PSM.AUTO)
                    ocr.SetImage(grey)
                    segments.append({"section": section, "text": ocr.GetUTF8Text().strip()[:8000]})
        return {"filename": filename, "width_px": width, "height_px": height,
                "total_sections": total_sections, "sections": segments,
                "layout_text": "\n".join(item["text"] for item in segments)}

    def fit_tabular_regressor(self, train_filename, predict_filename, output_filename, target, predictors, estimator):
        import numpy as np
        import pandas as pd
        from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LinearRegression, Ridge
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        train_path = self._readable(train_filename, ".csv")
        predict_path = self._readable(predict_filename, ".csv")
        output = self._path(output_filename, ".csv")
        if (len({train_path, predict_path, output}) != 3 or not 1 <= len(predictors) <= 30
                or len(set(predictors)) != len(predictors) or target in predictors):
            raise ValueError("Use distinct CSV files and up to 30 unique predictors excluding the target.")
        training = pd.read_csv(train_path, usecols=[target, *predictors], nrows=20001)
        unseen = pd.read_csv(predict_path, usecols=predictors, nrows=20001)
        if not 15 <= len(training) <= 20000 or not 1 <= len(unseen) <= 20000:
            raise ValueError("Use 15–20000 training rows and 1–20000 prediction rows.")
        training = training.apply(pd.to_numeric)
        unseen = unseen.apply(pd.to_numeric)
        targets = training[target]
        features = training[predictors]
        if (not np.isfinite(targets).all() or features.isna().all().any()
                or np.isinf(features.to_numpy()).any() or np.isinf(unseen.to_numpy()).any()):
            raise ValueError("Regressors require finite targets and numeric predictors that contain actual values.")
        models = {
            "linear": LinearRegression(),
            "ridge": Ridge(alpha=1.0),
            "random_forest": RandomForestRegressor(
                n_estimators=100, max_depth=14, min_samples_leaf=2, n_jobs=1, random_state=2026,
            ),
            "hist_gradient": HistGradientBoostingRegressor(
                max_iter=160, max_leaf_nodes=26, min_samples_leaf=15, random_state=2026,
            ),
        }
        steps = [SimpleImputer(strategy="median")]
        if estimator == "ridge":
            steps.append(StandardScaler())
        pipeline = make_pipeline(*steps, models[estimator])
        boundary = int(len(training) * 0.8)
        pipeline.fit(features.iloc[:boundary], targets.iloc[:boundary])
        validation = pipeline.predict(features.iloc[boundary:])
        scores = {
            "mean_squared_error": mean_squared_error(targets.iloc[boundary:], validation),
            "mean_absolute_error": mean_absolute_error(targets.iloc[boundary:], validation),
            "r2": r2_score(targets.iloc[boundary:], validation),
        }
        pipeline.fit(features, targets)
        predictions = pipeline.predict(unseen[predictors])
        pd.DataFrame({target: predictions}).to_csv(output, index=False)
        return {**self._metadata(output), "predictions": len(predictions), "holdout_metrics": scores}

    def _file_share_request(self, method, endpoint, body=None):
        code, xml = request(OWNCLOUD_PORT, method, endpoint,
                            headers={**self.cloud.headers, "OCS-APIRequest": "true",
                                     "Content-Type": "application/x-www-form-urlencoded"}, body=body)
        if not 200 <= code <= 299:
            raise RuntimeError(f"ownCloud share operation returned HTTP {code}.")
        doc = ET.fromstring(xml)
        if doc.findtext("meta/status") != "ok":
            raise RuntimeError("ownCloud did not complete the share operation.")
        return doc

    def cloud_create_file_share(self, path):
        path = cloud_path(path)
        if path not in self.options["share_outputs"] or path not in self.cloud.backups:
            raise ValueError("Share only a designated file uploaded by this task.")
        if path not in self.shares:
            doc = self._file_share_request(
                "POST", SHARES, urlencode({"path": path, "shareType": 3, "permissions": 1}).encode(),
            )
            share_id = doc.findtext("data/id", "")
            token = doc.findtext("data/token", "")
            if not share_id.isdecimal():
                raise RuntimeError("ownCloud API did not return a valid share identifier.")
            self.shares[path] = (share_id, token)
        _, token = self.shares[path]
        if not re.fullmatch(r"[A-Za-z0-9]{5,100}", token):
            raise RuntimeError("ownCloud API did not return a valid share token.")
        url = f"http://{OWNCLOUD_SERVER}/index.php/s/{token}"
        status, contents = request(OWNCLOUD_PORT, "GET", f"/index.php/s/{token}/download",
                                   headers={"Host": OWNCLOUD_SERVER})
        if status != 200 or not contents.startswith(b"PK\x03\x04"):
            raise RuntimeError(f"Unauthenticated download of the shared workbook failed (HTTP {status}).")
        record(self.cloud.events, "public_share", path=path, status=status, bytes=len(contents))
        return {"path": path, "url": url, "verified": True}

    def cloud_create_output_folder(self, path):
        path = cloud_path(path)
        if path not in {self.options.get("odt_folder"),self.options.get("pdf_form_folder"),self.options.get("cloud_output_directory")}:
            raise ValueError("This path is outside the task's designated new output folder.")
        if path not in self.created_folders:
            status, _ = self.cloud.access_file("MKCOL", path)
            if status != 201:
                raise RuntimeError(f"ownCloud could not create a new task folder (HTTP {status}).")
            self.created_folders.add(path)
        return {"path": path}

    def write_odt_batch(self, documents):
        if not 1 <= len(documents) <= 30:
            raise ValueError("Write at most 30 documents per batch.")
        for item in documents:
            self._path(item["filename"], ".odt")
        return {"files": [self.write_document(**item) for item in documents]}

    def _upload_batch(self, folder, filenames, setting, suffix):
        folder = cloud_path(folder)
        if folder not in self.created_folders or folder != self.options.get(setting):
            raise ValueError("Create the task's designated output folder before uploading files.")
        if not 1 <= len(filenames) <= 30:
            raise ValueError("Upload at most 30 documents per batch.")
        sources = [self._readable(name, suffix) for name in filenames]
        paths = [str(PurePosixPath(folder) / source.name) for source in sources]
        for path in paths:
            self.cloud.writes.add(path)
        return {"files": [self.cloud.upload(path, source.read_bytes()) for path, source in zip(paths, sources)]}

    def cloud_upload_odt_batch(self, folder, filenames):
        return self._upload_batch(folder, filenames, "odt_folder", ".odt")

    def cloud_upload_pdf_batch(self, folder, filenames):
        return self._upload_batch(folder, filenames, "pdf_form_folder", ".pdf")

    def read_pdf_form(self, filename):
        import pymupdf

        source = self._readable(filename, ".pdf")
        fields = []
        with pymupdf.open(source) as document:
            if document.page_count > 20:
                raise ValueError("Browse PDF forms of at most 20 pages.")
            for index, page in enumerate(document, 1):
                for widget in page.widgets():
                    kind = widget.field_type_string
                    if kind not in {"Text", "ComboBox", "ListBox", "CheckBox", "RadioButton"}:
                        continue
                    options = widget.choice_values or (
                        ["Off", widget.on_state()] if kind in {"CheckBox", "RadioButton"} else None
                    )
                    fields.append({"page": index, "field": widget.field_name, "label": widget.field_label,
                                   "type": kind, "choices": options})
        if len(fields) > 120:
            raise ValueError("The form exceeds the current tool's field count.")
        return {"filename": filename, "fields": fields}

    def fill_pdf_forms(self, template_filename, documents):
        import pymupdf

        source = self._readable(template_filename, ".pdf")
        if not 1 <= len(documents) <= 20:
            raise ValueError("Fill at most 20 separate copies per call.")
        allowed = {field["field"]: field for field in self.read_pdf_form(template_filename)["fields"]}
        destinations = [self._path(item["filename"], ".pdf") for item in documents]
        if source in destinations or len(set(destinations)) != len(destinations):
            raise ValueError("Give every copy its own output filename.")
        for item in documents:
            for field, value in item["fields"].items():
                if field not in allowed or not isinstance(value, str) or len(value) > 1000 or "\x00" in value:
                    raise ValueError(f"Unknown field or unsupported value for {field}.")
                kind = allowed[field]["type"]
                if kind in ("CheckBox", "RadioButton") and value.lstrip("/") not in allowed[field]["choices"]:
                    raise ValueError(f"Use a listed button state for {field}.")
        for item, target in zip(documents, destinations):
            updates = item["fields"]
            with pymupdf.open(source) as document:
                for page in document:
                    for widget in page.widgets():
                        if widget.field_name in updates:
                            value = updates[widget.field_name]
                            if widget.field_type_string in ("CheckBox", "RadioButton"):
                                value = value.lstrip("/")
                            widget.field_value = value
                            widget.update()
                from det_artifact import save_pymupdf_deterministic
                save_pymupdf_deterministic(document, target)
        return {"files": [self._metadata(target) for target in destinations]}

    def restore(self):
        try:
            for share_id, _ in self.shares.values():
                self._file_share_request("DELETE", SHARES + "/" + share_id)
        finally:
            self.cloud.restore()
        for folder in self.created_folders:
            found = self.cloud.list_folder(folder)["entries"]
            if found:
                raise RuntimeError("A task-created output folder still has files after restoration.")
            status, _ = self.cloud.access_file("DELETE", folder)
            if status not in (200, 204):
                raise RuntimeError(f"Failed to remove the task-created folder (HTTP {status}).")
