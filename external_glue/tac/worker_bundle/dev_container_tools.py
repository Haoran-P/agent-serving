"""Edit and publish development configuration in an isolated Sotopia worktree."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from file_tools import _field, _tool
from git_worktree_tools import GitWorktreeTools, PROJECT


def container_path(path):
    if not isinstance(path, str) or not path or len(path) > 360 or any(
        part in ("", ".", "..", ".git") or part.startswith("-") for part in path.split("/")
    ):
        return False
    if "\\" in path or any(ord(char) < 32 for char in path):
        return False
    return path.startswith(".devcontainer/") or path in (
        "Dockerfile", "compose.yml", "compose.yaml", "docker-compose.yml", "docker-compose.yaml"
    )


class DevContainerTools:
    specs = deepcopy(GitWorktreeTools.specifications)
    specs[1]["function"]["description"] = (
        "Commit selected development container files on your local task branch and push it to GitLab."
    )
    specs[1]["function"]["parameters"]["properties"]["files"]["items"]["description"] = "Repository-relative file path."
    write_operation = "write_development_file"
    specifications = [*specs, _tool(
        write_operation, "Create or update a text file in the cloned project's development container configuration.",
        {"path": _field("string", "Repository-relative path in .devcontainer or a root Dockerfile/Compose file."),
         "text": _field("string", "Complete text.")}, ["path", "text"]
    )]

    def __init__(self, gitlab):
        self.gitlab = gitlab
        self.worktree = None

    def invoke(self, name, args):
        if self.worktree is None:
            self.worktree = GitWorktreeTools(self.gitlab)
            self.worktree.dev_config = True
        if name != self.write_operation:
            return self.worktree.invoke(name, args)
        path, text = args["path"], args["text"]
        if not container_path(path) or not isinstance(text, str) or len(text.encode()) > 512 * 1024:
            raise ValueError("Supply a development configuration file and up to 512 KiB of text.")
        root = self.worktree.root
        target = root.joinpath(path)
        if not target.resolve().is_relative_to(root) or any(
            (root.joinpath(*Path(path).parts[:n])).is_symlink() for n in range(1,len(Path(path).parts)+1)
        ):
            raise ValueError("Expected a regular worktree path.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as tmp:
            tmp.write(text)
        os.replace(tmp.name,target)
        return {"project": PROJECT, "path": path, "bytes_written": target.stat().st_size}
