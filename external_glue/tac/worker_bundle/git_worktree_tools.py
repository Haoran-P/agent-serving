"""Task-scoped Git worktree tools for the pinned TAC Sotopia task."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from file_tools import _field, _tool
from gitlab_tools import GIT_BIN, GIT_EXEC_PATH, ORIGIN
from runtime import record


TASK = "sde-sotopia-create-agent"
PROJECT = "root/sotopia"
SLUG = "sotopia"
POST_INIT_SHA256 = "dee5dc281499891e1df7202a1be998f9f2227deed5548283e7885f14c97a8e07"
GRADE_BRANCH = "feature/nonVerbalAgent"
BRANCH = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,159}")


def git_prefix():
    if not GIT_BIN.is_file() or not (GIT_EXEC_PATH / "git-remote-http").is_file():
        raise RuntimeError("The verified local Git binary or its HTTP transport is missing.")
    return [
        str(GIT_BIN), "--literal-pathspecs",
        "-c", "core.hooksPath=/dev/null",
        "-c", "color.ui=false",
        "-c", "protocol.allow=never",
    ]


def git_environment():
    return {
        "PATH": f"{GIT_BIN.parent}:/usr/bin:/bin",
        "GIT_EXEC_PATH": str(GIT_EXEC_PATH),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "LANG": "C.UTF-8",
    }


def repository(workspace):
    root = Path(workspace).resolve(strict=True) / SLUG
    dotgit = root / ".git"
    if root.is_symlink() or not root.is_dir() or dotgit.is_symlink() or not dotgit.is_dir():
        raise ValueError("The isolated Sotopia worktree is missing.")
    return root


def run_transport(gitlab, operation, arguments, cwd):
    token = gitlab.endpoint["token"]
    local = f"http://127.0.0.1:{gitlab.port}/"
    authorization = b64encode(("oauth2:" + token).encode()).decode()
    environment = {
        **git_environment(),
        "GIT_CONFIG_COUNT": "4",
        "GIT_CONFIG_KEY_0": "protocol.http.allow",
        "GIT_CONFIG_VALUE_0": "always",
        "GIT_CONFIG_KEY_1": f"http.{local}.extraHeader",
        "GIT_CONFIG_VALUE_1": "Authorization: Basic " + authorization,
        "GIT_CONFIG_KEY_2": "http.followRedirects",
        "GIT_CONFIG_VALUE_2": "false",
        "GIT_CONFIG_KEY_3": f"url.{local}.insteadOf",
        "GIT_CONFIG_VALUE_3": ORIGIN + "/",
    }
    try:
        result = subprocess.run(
            [*git_prefix(), *arguments], cwd=cwd, env=environment,
            capture_output=True, text=True, errors="replace", timeout=145, check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"The isolated GitLab {operation} exceeded 145 seconds.") from None
    event = {
        "service": "gitlab", "method": f"git-{operation}", "path": f"/{PROJECT}.git",
        "port": gitlab.port, "status": result.returncode,
    }
    gitlab.accesses.append(event)
    record(gitlab.events, "service_request", **event)
    if result.returncode:
        message = result.stderr.replace(authorization, "[redacted]").replace(token, "[redacted]")
        raise RuntimeError(f"The isolated GitLab {operation} failed. {message[:500]}")


def prepare_sotopia_worktree(gitlab, task):
    """Apply the pinned post_init.sh clone within the real isolated task service."""
    script = Path(task) / "post_init.sh"
    if script.parent.name != TASK or sha256(script.read_bytes()).hexdigest() != POST_INIT_SHA256:
        raise ValueError("The pinned Sotopia initializer does not match the verified CD and clone commands.")
    if gitlab.workspace is None:
        raise ValueError("The Sotopia task has no isolated workspace.")
    if gitlab.project_ids is not None and PROJECT not in gitlab.project_ids:
        raise ValueError("The isolated service does not allow the Sotopia repository.")
    root = gitlab.workspace / SLUG
    if root.exists() or root.is_symlink():
        raise ValueError("The Sotopia initializer requires a fresh worktree path.")
    run_transport(
        gitlab, "clone",
        ["clone", "--no-recurse-submodules", "--", ORIGIN + f"/{PROJECT}.git", str(root)],
        gitlab.workspace,
    )
    gitlab.cloned[PROJECT] = repository(gitlab.workspace)


def allow_sotopia_grade_git(original_popen, workspace, *popen_args, grade_branch=GRADE_BRANCH, **popen_kwargs):
    """Allow the official scorer's exact branch listing through its real subprocess."""
    expected = ["git", "-C", str(workspace / SLUG), "branch", "--list", grade_branch]
    expected_options = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    if popen_args != (expected,) or popen_kwargs != expected_options:
        return None
    root = repository(workspace)
    return original_popen(
        [*git_prefix(), "-C", str(root), "branch", "--list", grade_branch],
        env=git_environment(), **expected_options,
    )


class GitWorktreeTools:
    """Create local branches and push explicitly chosen Sotopia source edits."""

    create_operation = "gitlab_create_worktree_branch"
    push_operation = "gitlab_commit_and_push_worktree"
    branch_arg = _field("string", "Branch name to create in the cloned Sotopia repository.")
    specifications = [
        _tool(
            create_operation, "Create and check out a new local branch in the Sotopia worktree.",
            {"branch": branch_arg}, ["branch"],
        ),
        _tool(
            push_operation,
            "Commit chosen existing Sotopia Python source files on the current task-created branch "
            "and push that branch to the isolated company GitLab. Use GitLab's merge request API "
            "to open the merge request after the push.",
            {
                "branch": branch_arg,
                "files": {
                    "type": "array", "minItems": 1, "maxItems": 20,
                    "items": _field("string", "Existing Python path relative to the repository root."),
                },
                "message": _field("string", "Commit message."),
            },
            ["branch", "files", "message"],
        ),
    ]

    def __init__(self, gitlab):
        self.gitlab = gitlab
        self.root = repository(gitlab.workspace)
        if gitlab.cloned.get(PROJECT) != self.root or not gitlab.project_writes:
            raise ValueError("The Sotopia worktree is not assigned to this task for writing.")
        self.created = {}

    def invoke(self, name, args):
        if name == self.create_operation:
            return self.create_branch(**args)
        if name == self.push_operation:
            return self.commit_and_push(**args)
        raise ValueError("Unknown Sotopia worktree operation.")

    def local_git(self, arguments, allowed=(0,)):
        try:
            result = subprocess.run(
                [*git_prefix(), *arguments], cwd=self.root, env=git_environment(),
                capture_output=True, text=True, errors="replace", timeout=45, check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("The task-local Git operation exceeded 45 seconds.") from None
        if result.returncode not in allowed:
            raise ValueError(f"The task-local Git operation failed. {result.stderr[:500]}")
        return result

    def create_branch(self, branch):
        if not isinstance(branch, str) or not BRANCH.fullmatch(branch):
            raise ValueError("Supply a Git branch name without spaces or shell characters.")
        self.local_git(["check-ref-format", "refs/heads/" + branch])
        base = self.local_git(["rev-parse", "--verify", "HEAD"]).stdout.strip()
        self.local_git(["switch", "--create", branch])
        self.created[branch] = base
        return {"project": PROJECT, "branch": branch, "base_commit": base}

    def commit_and_push(self, branch, files, message):
        if not isinstance(branch, str) or branch not in self.created:
            raise ValueError("Select a branch created in this task's worktree.")
        current = self.local_git(["branch", "--show-current"]).stdout.strip()
        if branch != current:
            raise ValueError("Select the current branch of this worktree.")
        if not isinstance(files, list) or not 1 <= len(files) <= 20:
            raise ValueError("Select from one to twenty edited source files.")
        if not isinstance(message, str) or not message.strip() or len(message) > 250 or "\x00" in message:
            raise ValueError("Supply a nonempty commit message of at most 250 characters.")
        selected = []
        for path in files:
            if getattr(self, "dev_config", False):
                from dev_container_tools import container_path
                if not container_path(path):
                    raise ValueError("Select a development container file.")
            elif not isinstance(path, str) or not path.startswith(f"{SLUG}/") or not path.endswith(".py"):
                raise ValueError("Select a Python source path under the Sotopia package.")
            local = self.gitlab.workspace_file(PROJECT, path)
            selected.append(str(local.relative_to(self.root)))
        selected = list(dict.fromkeys(selected))
        if getattr(self, "dev_config", False):
            self.local_git(["add", "--", *selected])
        changes = self.local_git(["diff", "--quiet", "HEAD", "--", *selected], allowed=(0, 1))
        if changes.returncode:
            self.local_git([
                "-c", "user.name=TAC benchmark agent", "-c", "user.email=tac-agent@localhost",
                "commit", "--no-verify", "--no-gpg-sign", "--only", "-m", message, "--", *selected,
            ])
        head = self.local_git(["rev-parse", "--verify", "HEAD"]).stdout.strip()
        if head == self.created[branch]:
            raise ValueError("No selected source changes have been committed on this branch.")
        ref = "refs/heads/" + branch
        run_transport(
            self.gitlab, "push",
            ["push", "--porcelain", "--no-verify", "--recurse-submodules=no", "--",
             ORIGIN + f"/{PROJECT}.git", ref + ":" + ref],
            self.root,
        )
        return {"project": PROJECT, "branch": branch, "commit": head, "pushed": True}


class LocalSotopiaBranchTools:
    """Create a model-chosen branch only in the task's genuine Sotopia clone."""
    specifications=GitWorktreeTools.specifications[:1]

    def __init__(self,gitlab):
        self.gitlab=gitlab

    def invoke(self,name,args):
        if name!=GitWorktreeTools.create_operation:
            raise ValueError("Unexpected Git operation.")
        return GitWorktreeTools(self.gitlab).create_branch(args["branch"])
