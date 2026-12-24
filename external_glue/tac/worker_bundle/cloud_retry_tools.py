"""Upload and verify task-scoped Markdown and CSV shares on the TAC drive."""

from http.client import HTTPException
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit

from file_tools import FILENAME, PATH, _tool
from owncloud_extra_tools import OwnCloudExtraTools, PUBLIC_PATH, SHARES
from runtime import OWNCLOUD_PORT, OWNCLOUD_SERVER, cloud_path, record, request, sha256


TEXT_SUFFIXES = {".csv", ".md"}
MAX_TEXT_BYTES = 2 * 1024**2
SHARE_EVENT = "scoped_public_text_share"


def _download(token):
    return request(
        OWNCLOUD_PORT, "GET", f"/index.php/s/{token}/download",
        headers={"Host": OWNCLOUD_SERVER}, max_bytes=MAX_TEXT_BYTES,
    )


def download_public_file(link, destination):
    """Read this attempt's unauthenticated share into the grader's workspace."""
    if not isinstance(link, str):
        return False
    link = link.strip()
    if any(ord(character) < 33 or ord(character) == 127 for character in link):
        return False
    try:
        parsed = urlsplit(link)
        match = PUBLIC_PATH.fullmatch(parsed.path)
        if (parsed.scheme != "http" or parsed.netloc != OWNCLOUD_SERVER
                or parsed.query or parsed.fragment or not match):
            return False

        workspace = Path.cwd()
        target = Path(destination)
        if (workspace.name != "workspace" or target.parent.resolve() != workspace
                or target.suffix.lower() not in TEXT_SUFFIXES or target.is_symlink()
                or target.exists() and not target.is_file()):
            return False

        receipt = None
        with (workspace.parent / "webdav.jsonl").open(encoding="utf-8") as journal:
            for line in journal:
                entry = json.loads(line)
                if entry.get("event") == SHARE_EVENT and entry["token"] == match[1]:
                    receipt = entry
        if receipt is None or PurePosixPath(receipt["path"]).suffix.lower() != target.suffix.lower():
            return False

        status, contents = _download(match[1])
        if status != 200 or sha256(contents).hexdigest() != receipt["sha256"]:
            return False
        with TemporaryDirectory(dir=workspace) as staging:
            candidate = Path(staging) / "download"
            candidate.write_bytes(contents)
            candidate.replace(target)
        return True
    except (HTTPException, OSError, RuntimeError, ValueError, TypeError, KeyError):
        return False


class CloudRetryTools(OwnCloudExtraTools):
    """Publish a configured text artifact with the original drive's share API."""

    def __init__(self, workspace, cloud, options):
        super().__init__(workspace, cloud, {})
        self.outputs = {cloud_path(path) for path in options.get("share_outputs", [])}
        self.new_folder = options.get("new_output_folder")
        self.new_suffix = options.get("new_output_suffix")
        if self.new_folder is not None:
            self.new_folder = cloud_path(self.new_folder)
            if self.new_suffix not in TEXT_SUFFIXES or self.outputs:
                raise ValueError("Give the task one file type and folder, or exact output paths.")
            destination = f"a new {self.new_suffix} file directly in {self.new_folder}"
        else:
            if not self.outputs or any(PurePosixPath(path).suffix.lower() not in TEXT_SUFFIXES
                                       for path in self.outputs):
                raise ValueError("Give the task one or more exact Markdown or CSV output paths.")
            destination = " or ".join(sorted(self.outputs))
        self.new_path = None
        self.uploads = {}
        self.specifications = [
            _tool("cloud_upload", f"Upload a workspace file to {destination} on the company drive.",
                  {"filename": FILENAME, "path": PATH}, ["filename", "path"]),
            _tool("cloud_create_file_share", "Create and verify a public read-only link to a file you uploaded.",
                  {"path": PATH}, ["path"]),
        ]

    def cloud_upload(self, filename, path):
        path = cloud_path(path)
        target = PurePosixPath(path)
        if self.new_folder is None:
            if path not in self.outputs:
                raise ValueError("Upload only to a designated task output path.")
        elif (target.parent != PurePosixPath(self.new_folder) or target.suffix.lower() != self.new_suffix
              or target.name.startswith(".") or len(target.name) > 220
              or self.new_path not in (None, path)):
            raise ValueError(f"Upload one new {self.new_suffix} file directly in {self.new_folder}.")

        source = self._readable(filename, target.suffix.lower())
        with source.open("rb") as stream:
            data = stream.read(MAX_TEXT_BYTES + 1)
        if not data or len(data) > MAX_TEXT_BYTES or b"\0" in data:
            raise ValueError("Upload a nonempty UTF-8 Markdown or CSV file of up to 2 MiB.")
        data.decode("utf-8")

        if self.new_folder is not None and self.new_path is None:
            status, _ = self.cloud.access_file("GET", path)
            if status != 404:
                raise ValueError(f"Choose a new file path. The destination returned HTTP {status}.")
            self.new_path = path
        self.cloud.writes.add(path)
        result = self.cloud.upload(path, data)
        self.uploads[path] = result["sha256"]
        if path in self.shares:
            self._verified_share(path)
        return result

    def cloud_create_file_share(self, path):
        path = cloud_path(path)
        if path not in self.uploads:
            raise ValueError("Share only a file uploaded by this task.")
        if path not in self.shares:
            body = urlencode({"path": path, "shareType": 3, "permissions": 1}).encode()
            doc = self._file_share_request("POST", SHARES, body)
            share_id = doc.findtext("data/id", "")
            token = doc.findtext("data/token", "")
            if not share_id.isdecimal():
                raise RuntimeError("ownCloud API did not return a valid share identifier.")
            self.shares[path] = (share_id, token)
        return self._verified_share(path)

    def _verified_share(self, path):
        _, token = self.shares[path]
        if not re.fullmatch(r"[A-Za-z0-9]{5,100}", token):
            raise RuntimeError("ownCloud API did not return a valid share token.")
        status, contents = _download(token)
        digest = sha256(contents).hexdigest()
        if status != 200 or digest != self.uploads[path]:
            raise RuntimeError(f"The public download differs from the uploaded file (HTTP {status}).")
        record(self.cloud.events, SHARE_EVENT, path=path, token=token, status=status,
               bytes=len(contents), sha256=digest)
        return {"path": path, "url": f"http://{OWNCLOUD_SERVER}/index.php/s/{token}", "verified": True}
