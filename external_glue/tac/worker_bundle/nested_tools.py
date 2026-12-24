"""Bounded local workspace subfolders for document categorization."""

import os

from file_tools import FILENAME, _field, _tool
from sql_tools import DataTools


FOLDER_TOOL = _tool(
    "workspace_folder",
    "Create one local workspace subfolder and optionally move selected local files into it, preserving filenames.",
    {
        "folder": _field("string", "One folder name, relative to /workspace and without a separator."),
        "filenames": {
            "type": "array",
            "description": "Optional files to move from the workspace root into the folder.",
            "items": FILENAME,
            "maxItems": 100,
            "uniqueItems": True,
        },
    },
    ["folder"],
)


class NestedTools(DataTools):
    """Provide a local-only folder tool alongside the ordinary task tools."""

    def __init__(self, workspace, cloud):
        super().__init__(workspace, cloud)
        self.specifications = [*self.specifications, FOLDER_TOOL]

    def workspace_folder(self, folder, filenames=None):
        if (
            not isinstance(folder, str) or not folder.strip() or len(folder) > 100
            or folder in {".", ".."} or any(ch in folder for ch in "/\\")
            or any(ord(ch) < 32 for ch in folder)
        ):
            raise ValueError("Provide one relative workspace folder name.")
        objects = [] if filenames is None else filenames
        if not isinstance(objects, list) or len(objects) > 100 or any(not isinstance(item, str) for item in objects):
            raise ValueError("Provide at most 100 workspace filenames.")
        if len(objects) != len(set(objects)):
            raise ValueError("Each workspace filename may only be moved once.")
        destination = self.workspace / folder
        if destination.is_symlink() or destination.exists() and not destination.is_dir():
            raise ValueError("The selected workspace folder must be a real directory.")
        sources = [self._readable(item) for item in objects]
        targets = [destination / item.name for item in sources]
        if any(target.is_symlink() or target.exists() for target in targets):
            raise FileExistsError("The destination already contains a file with the same name.")
        destination.mkdir(exist_ok=True)

        results = []
        for source, target in zip(sources, targets):
            # Link first so the move cannot overwrite an existing destination.
            os.link(source, target, follow_symlinks=False)
            try:
                source.unlink()
            except OSError:
                target.unlink()
                raise
            results.append(f"/workspace/{folder}/{target.name}")
        return {"workspace_path": f"/workspace/{folder}", "moved": results}
