"""Model tools for the private, locally hosted TAC GitLab instance."""

from base64 import b64encode
import html
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import quote, unquote, urlencode, urlsplit

from file_tools import _field, _tool
from runtime import record


ORIGIN = "http://the-agent-company.com:8929"
HOST = "the-agent-company.com:8929"
PROJECT_READ = {
    "badges", "boards", "issues", "labels", "members", "merge_requests",
    "milestones", "pipelines", "protected_branches", "releases", "repository",
    "snippets", "statistics", "topics", "wikis",
}
PROJECT_WRITE = {
    "issues", "labels", "merge_requests", "milestones", "protected_branches",
    "releases", "repository", "wikis",
}
REPOSITORY_WRITE = {"branches", "commits", "files", "tags"}
FORBIDDEN_KEYS = {
    "allow_failure", "avatar", "authorization", "ci_config_path", "deploy_token",
    "encrypted_password", "external_authorization_classification_label",
    "import_url", "mirror", "private_token", "remote_url", "runners_token",
    "service_token", "sudo", "token",
}
MAX_RESPONSE = 4 * 1024 * 1024
MAX_BODY = 512 * 1024
MAX_MODEL_OUTPUT = 48000
MAX_LIST_OUTPUT_BYTES = 11000
LIST_FIELDS = (
    "id", "iid", "project_id", "name", "path", "path_with_namespace", "title", "slug",
    "description", "body", "state", "visibility", "namespace", "default_branch", "archived",
    "open_issues_count", "issue_type", "confidential", "labels", "milestone", "author",
    "assignees", "assignee", "type", "mode", "created_at", "updated_at", "closed_at", "merged_at",
    "due_date", "started_at", "finished_at", "web_url", "http_url_to_repo", "source_branch",
    "target_branch", "merge_status", "sha", "short_id", "commit", "protected", "default",
    "merged", "ref", "username", "access_level", "push_access_levels", "merge_access_levels",
    "tag_name", "target", "duration", "status", "authored_date", "author_name", "author_email",
    "committed_date", "committer_name", "committer_email", "message", "system",
)
SCAN_FIELDS = (
    "id", "iid", "project_id", "name", "path", "path_with_namespace", "title", "slug",
    "state", "labels", "created_at", "updated_at", "web_url", "default_branch", "type",
    "source_branch", "target_branch", "sha", "tag_name", "author_name", "username", "access_level",
)
IDENTITY_FIELDS = ("id", "iid", "name", "title", "path", "path_with_namespace", "slug",
                   "sha", "short_id", "username", "tag_name")
NESTED_FIELDS = ("id", "iid", "name", "title", "username", "full_path", "state",
                 "due_date", "sha", "short_id", "access_level", "access_level_description")

GIT_BIN = Path("/root/phr/thunderagent-env/.conda/envs/thunderagent/bin/git")
GIT_EXEC_PATH = GIT_BIN.parent.parent / "libexec/git-core"


def path_parts(path):
    candidate = urlsplit(path)
    parts = candidate.path.strip("/").split("/")
    decoded = unquote(candidate.path)
    if (
        not candidate.path.startswith("/") or candidate.netloc or candidate.scheme
        or candidate.query or candidate.fragment or "//" in candidate.path
        or "%" in re.sub(r"%[0-9a-fA-F]{2}", "", candidate.path)
        or any(char in decoded for char in "\\?#%")
        or any(ord(char) < 32 or ord(char) > 126 for char in candidate.path)
        or any(ord(char) < 32 for char in decoded)
        or any(piece in {".", ".."} for piece in decoded.split("/"))
    ):
        raise ValueError("Use a local path without a query. Provide query fields separately.")
    return parts


def check_write_fields(fields):
    if isinstance(fields, dict):
        for key, value in fields.items():
            if not isinstance(key, str) or key.lower() in FORBIDDEN_KEYS:
                raise ValueError("This field is outside task-scoped GitLab operations.")
            check_write_fields(value)
    elif isinstance(fields, list):
        for value in fields:
            check_write_fields(value)


def fit_text(value, limit):
    if len(value.encode("utf-8")) <= limit:
        return value
    return value.encode("utf-8")[:limit].decode("utf-8", errors="ignore") + "…"


def project_row(row, fields, limit, depth=0):
    if isinstance(row, dict):
        return {key: project_row(row[key], NESTED_FIELDS, limit, depth + 1)
                for key in fields if key in row}
    if isinstance(row, list) and depth < 3:
        return [project_row(item, NESTED_FIELDS, min(limit, 100), depth + 1) for item in row[:24]]
    if isinstance(row, str):
        return fit_text(row, limit)
    return row if isinstance(row, (bool, int, float)) or row is None else None


def collection_view(rows):
    def size(records):
        return len(json.dumps(records, ensure_ascii=False).encode("utf-8"))

    for view, fields, limit in (
        ("standard", LIST_FIELDS, 320),
        ("scan", SCAN_FIELDS, 110),
        ("identity", IDENTITY_FIELDS, 48),
    ):
        selected = [project_row(item, fields, limit) for item in rows]
        if size(selected) <= MAX_LIST_OUTPUT_BYTES:
            return view, selected

    bounded = []
    used = 2
    for record in selected:
        used += size(record) + 2
        if used > MAX_LIST_OUTPUT_BYTES:
            break
        bounded.append(record)
    return "partial_identity", bounded


class GitLabTools:
    api_operation = "gitlab_api_request"
    page_operation = "gitlab_open_page"
    clone_operation = "gitlab_clone_repo"
    batch_operation = "gitlab_api_batch"
    read_operation = "gitlab_read_repo_file"
    write_operation = "gitlab_write_repo_file"
    specifications = [
        _tool(
            api_operation,
            "Read or modify data in the local benchmark GitLab API. Start with GET /projects."
            " The /api/v4 prefix is automatic. Use a numeric project id or root%2Fproject."
            " Project resources include issues, issue notes, labels, merge requests, milestones,"
            " protected branches, releases, wikis, and repository files, branches or commits."
            " For example, close an issue with PUT /projects/2/issues/10 and JSON"
            " body {\"state_event\":\"close\"}. Collection responses use a bounded summary with native"
            " pagination. Use query per_page and page for smaller batches, and request a single"
            " record by its identifier when you need full detail.",
            {
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
                "path": _field("string", "GitLab API path, such as /projects/2/issues."),
                "query": {"type": "object", "description": "Optional named query fields."},
                "body": {"type": "object", "description": "Optional JSON request body."},
            },
            ["method", "path"],
        ),
        _tool(
            batch_operation,
            "Apply up to 16 explicitly chosen GitLab issue or merge-request mutations from verified records."
            " Each request has method, path, and optional JSON body. Reports each response.",
            {
                "operations": {
                    "type": "array", "minItems": 1, "maxItems": 16,
                    "items": {
                        "type": "object",
                        "properties": {
                            "method": {"type": "string", "enum": ["PUT", "DELETE"]},
                            "path": {"type": "string"}, "body": {"type": "object"},
                        },
                        "required": ["method", "path"],
                        "additionalProperties": False,
                    },
                },
            },
            ["operations"],
        ),
        _tool(
            page_operation,
            "Open an actual GitLab page in the private benchmark instance and record a successful visit.",
            {"url": _field("string", "URL given in the task or a path from the GitLab API.")},
            ["url"],
        ),
    ]

    def __init__(self, endpoint, evidence, workspace=None):
        self.endpoint = endpoint
        self.events = evidence
        self.accesses = []
        self.navigated = []
        self.port = int(endpoint["port"])
        if not 0 < self.port <= 65535 or not endpoint["token"]:
            raise ValueError("Missing verified local GitLab endpoint.")
        projects = endpoint.get("project_ids")
        self.project_ids = {str(project) for project in projects} if projects is not None else None
        self.project_writes = endpoint.get("project_writes", True)
        self.scope = endpoint.get("service_scope")
        self.workspace = Path(workspace).resolve(strict=True) if workspace is not None else None
        self.cloned = {}
        if self.workspace:
            project = _field("string", "GitLab project path from path_with_namespace, such as root/project.")
            path = _field("string", "File path relative to the cloned repository root.")
            self.specifications = [
                *self.specifications,
                _tool(self.clone_operation, "Clone the default branch of a company repository into /workspace.",
                      {"project": project}, ["project"]),
                _tool(
                    self.read_operation, "Read numbered UTF-8 lines from a cloned repository file.",
                    {"project": project, "path": path,
                     "start_line": _field("integer", "First line to read, starting at 1."),
                     "line_count": _field("integer", "Number of lines to read, up to 400.")},
                    ["project", "path"],
                ),
                _tool(
                    self.write_operation, "Update the text of an existing file in a cloned repository.",
                    {"project": project, "path": path, "text": _field("string", "Complete UTF-8 text.")},
                    ["project", "path", "text"],
                ),
            ]

    def invoke(self, name, args):
        if name == self.api_operation:
            return self.api_request(**args)
        if name == self.page_operation:
            return self.open_page(**args)
        if name == self.batch_operation:
            return self.batch(**args)
        if name == self.clone_operation and self.workspace:
            return self.clone_repo(**args)
        if name == self.read_operation and self.workspace:
            return self.read_repo_file(**args)
        if name == self.write_operation and self.workspace:
            return self.write_repo_file(**args)
        raise ValueError("Unknown GitLab tool.")

    def access(self, method, path, headers, payload=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=100)
        try:
            conn.request(method, path, body=payload, headers={"Host": HOST, **headers})
            response = conn.getresponse()
            evidence = {
                "service": "gitlab", "method": method, "path": path.split("?", 1)[0],
                "port": self.port, "status": response.status,
            }
            self.accesses.append(evidence)
            record(self.events, "service_request", **evidence)
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise ValueError("GitLab response exceeds 4 MiB. Request fewer results or a smaller file.")
            return response.status, response.headers, raw
        finally:
            conn.close()

    def api_request(self, method, path, query=None, body=None):
        if method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}:
            raise ValueError("Unsupported GitLab API method.")
        if not isinstance(path, str) or not 0 < len(path) <= 3000:
            raise ValueError("Expected a GitLab API path.")
        path = path.removeprefix("/api/v4/") if path.startswith("/api/v4/") else path
        path = "/" + path.lstrip("/") if not path.startswith("//") else path
        parts = path_parts(path)
        project = unquote(parts[1]) if len(parts) > 1 and parts[0] == "projects" else None
        resource = parts[2] if len(parts) > 2 else None
        project_name = re.fullmatch(r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+", project or "")
        in_project = (
            bool(project_name) and (self.project_ids is None or project in self.project_ids)
        )
        if method == "GET":
            allowed = (
                (len(parts) == 1 and parts[0] in {"projects", "issues", "merge_requests", "user", "users", "version"})
                or (parts[0] == "users" and len(parts) == 2 and parts[1].isdigit())
                or (in_project and (resource is None or resource in PROJECT_READ))
            )
        elif len(parts) == 1 or resource is None:
            allowed = self.project_writes and (
                (method == "POST" and parts == ["projects"])
                or (in_project and method in {"PUT", "DELETE"})
            )
        else:
            allowed = in_project and self.project_writes and resource in PROJECT_WRITE
            if resource == "repository":
                allowed = allowed and len(parts) > 3 and parts[3] in REPOSITORY_WRITE
        if not allowed:
            raise ValueError("This GitLab endpoint or method is outside the benchmark workspace.")
        if query is not None and not isinstance(query, dict):
            raise ValueError("Query options must be an object.")
        if body is not None and (not isinstance(body, dict) or method == "GET"):
            raise ValueError("A JSON body is accepted for mutation requests only.")
        check_write_fields(query)
        check_write_fields(body)
        if query and len(urlencode(query, doseq=True)) > 4000:
            raise ValueError("Query options are too long.")
        payload = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        if payload and len(payload) > MAX_BODY:
            raise ValueError("GitLab request body exceeds 512 KiB.")
        suffix = "?" + urlencode(query, doseq=True) if query else ""
        status, headers, raw = self.access(
            method, "/api/v4" + path + suffix,
            {"PRIVATE-TOKEN": self.endpoint["token"], "Content-Type": "application/json"},
            payload,
        )
        next_page = headers.get("X-Next-Page")
        if not raw:
            result = {"status": status}
        else:
            try:
                data = json.loads(raw)
            except ValueError:
                data = None
                is_json = False
            else:
                is_json = True
            if is_json and method == "GET" and 200 <= status < 300 and isinstance(data, list):
                view, records = collection_view(data)
                result = {
                    "status": status, "data": records, "list_view": view,
                    "page_rows": len(data), "returned_rows": len(records),
                }
                if len(records) != len(data):
                    result["page_reply_incomplete"] = True
                    result["retrieval_hint"] = "Repeat the listing with a smaller per_page to read every row."
                elif view in {"scan", "identity"}:
                    result["retrieval_hint"] = "Use a smaller per_page for more fields or request a single record."
                evidence = {
                    "service": "gitlab", "path": path, "view": view, "page_rows": len(data),
                    "returned_rows": len(records), "native_next_page": int(next_page) if next_page else None,
                }
                self.accesses[-1].update(list_view=view, returned_rows=len(records), page_rows=len(data))
                record(self.events, "gitlab_list_view", **evidence)
            elif len(raw) > MAX_MODEL_OUTPUT:
                result = {
                    "status": status, "truncated": True,
                    "preview": raw[:MAX_MODEL_OUTPUT].decode("utf-8", errors="replace"),
                }
            elif is_json:
                result = {"status": status, "data": data}
            else:
                result = {"status": status, "text": raw.decode("utf-8", errors="replace")}
        if next_page:
            result["next_page"] = int(next_page)
        return result

    def batch(self, operations):
        if not isinstance(operations, list) or not 1 <= len(operations) <= 16:
            raise ValueError("Supply between 1 and 16 selected records.")
        for call in operations:
            if (not isinstance(call, dict) or call.get("method") not in {"PUT", "DELETE"}
                or not isinstance(call.get("path"), str) or not re.fullmatch(
                    r"/projects/(?:[0-9]+|root%2[Ff][A-Za-z0-9_.-]+)/"
                    r"(issues|merge_requests)/[0-9]+", call["path"]
                )):
                raise ValueError("Batch actions are limited to a specific issue or merge request.")
        results = []
        for call in operations:
            response = self.api_request(call["method"], call["path"], body=call.get("body"))
            record_fields = response.get("data")
            results.append({
                "path": call["path"], "status": response["status"],
                "detail": {
                    key: record_fields[key] for key in ("iid", "state", "message") if key in record_fields
                } if isinstance(record_fields, dict) else None,
            })
        return results

    def clone_repo(self, project):
        if not isinstance(project, str) or not re.fullmatch(r"root/[A-Za-z0-9_.-]+", project):
            raise ValueError("Use a project path returned by GitLab, such as root/project.")
        if self.project_ids is not None and project not in self.project_ids:
            raise ValueError("This project is outside this task's workspace.")
        slug = project.rsplit("/", 1)[1]
        if slug in {".", "..", ".git"}:
            raise ValueError("Invalid project directory.")
        target = self.workspace / slug
        if target.exists() or target.is_symlink():
            raise ValueError("The workspace project path already exists.")
        if not GIT_BIN.is_file() or not (GIT_EXEC_PATH / "git-remote-http").is_file():
            raise RuntimeError("The verified local Git client or its HTTP transport is missing.")
        token = self.endpoint["token"]
        auth = b64encode(("oauth2:" + token).encode()).decode()
        local = f"http://127.0.0.1:{self.port}/"
        env = {
            "PATH": f"{GIT_BIN.parent}:/usr/bin:/bin", "GIT_TERMINAL_PROMPT": "0",
            "GIT_EXEC_PATH": str(GIT_EXEC_PATH),
            "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_COUNT": "3",
            "GIT_CONFIG_KEY_0": "http.extraHeader", "GIT_CONFIG_VALUE_0": "Authorization: Basic " + auth,
            "GIT_CONFIG_KEY_1": "http.followRedirects", "GIT_CONFIG_VALUE_1": "false",
            "GIT_CONFIG_KEY_2": f"url.{local}.insteadOf", "GIT_CONFIG_VALUE_2": ORIGIN + "/",
        }
        args = [
            str(GIT_BIN), "clone", "--quiet", "--depth", "1", "--no-recurse-submodules",
            "--", ORIGIN + "/" + project + ".git", str(target),
        ]
        run = subprocess.run(args, env=env, capture_output=True, text=True, timeout=150)
        event = {"service": "gitlab", "method": "git-clone", "path": "/" + project + ".git",
                 "port": self.port, "status": run.returncode}
        self.accesses.append(event)
        record(self.events, "service_request", **event)
        if run.returncode:
            err = run.stderr.replace(auth, "[redacted]").replace(token, "[redacted]")
            raise RuntimeError("The local GitLab clone failed. " + err[:450])
        self.cloned[project] = target
        return {"workspace_path": "/workspace/" + slug, "project": project}

    def workspace_file(self, project, relative):
        root = self.cloned.get(project)
        if root is None:
            raise ValueError("Clone the requested GitLab repository into the workspace first.")
        if not isinstance(relative, str) or not relative or "\\" in relative:
            raise ValueError("Use a file path relative to the cloned repository.")
        parts = relative.split("/")
        if any(
            part in {"", ".", "..", ".git"} or any(ord(char) < 32 for char in part)
            for part in parts
        ):
            raise ValueError("Use a regular file inside the repository worktree.")
        path = root
        for name in parts:
            path = path / name
            if path.is_symlink():
                raise ValueError("The workspace file must not contain a symlink.")
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("The requested file does not exist in this worktree.")
        return path

    def read_repo_file(self, project, path, start_line=1, line_count=100):
        local = self.workspace_file(project, path)
        if (not isinstance(start_line, int) or isinstance(start_line, bool) or start_line < 1
            or not isinstance(line_count, int) or isinstance(line_count, bool) or not 1 <= line_count <= 400):
            raise ValueError("Use a first line of at least 1 and a line count from 1 to 400.")
        with local.open("rb") as stream:
            raw = stream.read(MAX_BODY + 1)
        if len(raw) > MAX_BODY:
            raise ValueError("The worktree file exceeds the 512 KiB text limit.")
        lines = raw.decode("utf-8").splitlines()
        selected = lines[start_line - 1:start_line - 1 + line_count]
        result = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, start_line))
        return {"path": path, "lines": len(lines), "text": result[:MAX_MODEL_OUTPUT],
                "truncated": len(result) > MAX_MODEL_OUTPUT}

    def write_repo_file(self, project, path, text):
        local = self.workspace_file(project, path)
        if not isinstance(text, str):
            raise ValueError("Provide complete UTF-8 text.")
        raw = text.encode("utf-8")
        if len(raw) > MAX_BODY:
            raise ValueError("The worktree file exceeds the 512 KiB text limit.")
        stage = None
        try:
            with NamedTemporaryFile(mode="wb", dir=local.parent, delete=False) as stream:
                stage = Path(stream.name)
                stream.write(raw)
                os.fchmod(stream.fileno(), local.stat().st_mode & 0o777)
            stage.replace(local)
        finally:
            if stage is not None:
                stage.unlink(missing_ok=True)
        return {"path": path, "bytes_written": len(raw)}

    def open_page(self, url):
        if not isinstance(url, str) or len(url) > 2400:
            raise ValueError("Expected a GitLab URL.")
        target = urlsplit(url)
        if target.netloc and (f"{target.scheme}://{target.netloc}" != ORIGIN):
            raise ValueError("Use the GitLab host in the task.")
        if target.scheme and not target.netloc:
            raise ValueError("Use an absolute GitLab path.")
        canonical_path = target.path or "/"
        parts = path_parts(canonical_path)
        if len(parts) > 1 and parts[0] not in {"root", "-", "explore", "dashboard"}:
            raise ValueError("Use a company project or dashboard page.")
        if len(parts) == 1 and parts[0] not in {"", "explore", "dashboard"}:
            raise ValueError("Use a company project or dashboard page.")
        if any(ord(char) < 32 or ord(char) > 126 for char in target.query):
            raise ValueError("Invalid browser query.")
        suffix = "?" + target.query if target.query else ""
        headers = {"Accept": "text/html"}
        if self.endpoint.get("browser_cookie"):
            headers["Cookie"] = self.endpoint["browser_cookie"]
        status, response_headers, raw = self.access("GET", canonical_path + suffix, headers)
        page = ORIGIN + canonical_path + suffix
        title = re.search(rb"<title(?:\s[^>]*)?>(.*?)</title>", raw, re.I | re.S)
        title = html.unescape(title.group(1).decode("utf-8", errors="replace")).strip() if title else None
        if status == 200 and title and not any(text in title.lower() for text in ("sign in", "log in")):
            self.navigated.append(page)
        result = {"status": status, "browser_url": page, "title": title}
        if response_headers.get("Location"):
            result["redirect"] = response_headers["Location"]
        return result
