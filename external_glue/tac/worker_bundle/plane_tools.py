"""Tools for the original TAC Plane instance restored on local loopback."""

import ast
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, ProxyHandler, Request, build_opener

from plane_pacing import pace_plane_v1


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


ID = r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
PROJECT = rf"projects/{ID}"
ISSUE = rf"{PROJECT}/(?:issues|work-items)/{ID}"
CYCLE = rf"{PROJECT}/cycles/{ID}"
PROJECT_CHILD = "issues|work-items|states|cycles|modules|labels|members|issue-labels"
ISSUE_CHILD = "comments|links|attachments"
ROUTES = (
    (r"projects", "GET POST"),
    (PROJECT, "GET PATCH DELETE"),
    (rf"{PROJECT}/(?:{PROJECT_CHILD})", "GET POST"),
    (rf"{PROJECT}/(?:{PROJECT_CHILD})/{ID}", "GET PATCH DELETE"),
    (rf"{ISSUE}/(?:{ISSUE_CHILD})", "GET POST"),
    (rf"{ISSUE}/(?:{ISSUE_CHILD})/{ID}", "GET PATCH DELETE"),
    (rf"{CYCLE}/cycle-issues", "GET POST"),
    (rf"{CYCLE}/cycle-issues/{ID}", "GET DELETE"),
    (rf"{CYCLE}/transfer-issues", "POST"),
    (r"(?:members|workspace-members)", "GET"),
    (rf"modules/{ID}/module-issues", "GET POST"),
)
ORIGIN = "http://the-agent-company.com:8091"
UPSTREAM_BROWSING = Path(
    "/root/phr/outputs/m0-smoke/tac/qwen36-tac-turn30/official-source/evaluation/browsing.py"
)
OPENER = build_opener(ProxyHandler({}), NoRedirect())
STRING = {"type": "string"}
UUID = {"type": "string", "pattern": "^" + ID + "$"}
OBJECT = {"type": "object"}


def tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


SPECS = [
    tool("plane_list_projects", "List projects in the original TAC Plane workspace.", {}, []),
    tool(
        "plane_list_project_records",
        "Read a project's issues, states, cycles, modules, labels, or members. Use the project UUID from Plane.",
        {
            "project_id": UUID,
            "resource": {
                "type": "string",
                "enum": ["issues", "states", "cycles", "modules", "labels", "members"],
            },
        },
        ["project_id", "resource"],
    ),
    tool(
        "plane_list_cycle_issues",
        "List the issues associated with a project cycle by UUID.",
        {"project_id": UUID, "cycle_id": UUID},
        ["project_id", "cycle_id"],
    ),
    tool(
        "plane_request",
        "Call the original Plane API within the current workspace. "
        "Use a workspace-relative path such as projects/<project-id>/issues/<issue-id> or "
        "projects/<project-id>/cycles/<cycle-id>/cycle-issues. GET reads permitted resources, "
        "POST creates them, PATCH updates them, and DELETE removes an individual record. "
        "Issue bodies use name, description_html, state, and assignees. A cycle membership POST "
        "uses an issues array of issue UUIDs. Use UUIDs from listings and inspect API responses.",
        {
            "method": {"type": "string", "enum": ["GET", "POST", "PATCH", "DELETE"]},
            "path": STRING,
            "query": OBJECT,
            "body": OBJECT,
        },
        ["method", "path"],
    ),
]

APP_SPECS = [
    tool("plane_list_workspace_members", "List the workspace members by name and UUID.", {}, []),
    tool(
        "plane_add_project_members",
        "Add workspace members to a Plane project in the regular member role.",
        {"project_id": UUID, "member_ids": {"type": "array", "items": UUID}},
        ["project_id", "member_ids"],
    ),
    tool(
        "plane_read_workspace_analytics",
        "Read Plane's default workspace analytics, including issue counts by state and assignment.",
        {},
        [],
    ),
]

OPEN_PAGE = tool(
    "plane_open_page",
    "Open a Plane workspace page, optionally clicking a sequence of visible text controls. Returns rendered links, controls and the GET URLs observed during the interaction.",
    {"url": STRING, "clicks":{"type":"array","maxItems":5,"items":STRING}},
    ["url"],
)


UUID_FULL_RE = re.compile(rf"^{ID}$")
UUID_TOKEN_RE = re.compile(rf"(?<![0-9a-fA-F-])({ID})(?![0-9a-fA-F-])")
API_PREFIX_RE = re.compile(r"^(?:api/(?:v1/)?workspaces/[^/]+/)")


def _normalize_plane_path(path):
    """Normalize a Plane workspace-relative or full API path into a UUID-wildcard pattern."""
    if not isinstance(path, str):
        return ""
    cleaned = path.split("?", 1)[0].strip("/")
    cleaned = API_PREFIX_RE.sub("", cleaned)
    return UUID_TOKEN_RE.sub("{uuid}", cleaned)


def _extract_uuid_paths(obj, prefix=""):
    """Extract all UUID values keyed by canonical JSON path (e.g. 'id', 'results[0].id')."""
    found = {}

    def _walk(node, path):
        if isinstance(node, str):
            if UUID_FULL_RE.fullmatch(node):
                found[path or "$"] = node.lower()
        elif isinstance(node, dict):
            for k, v in node.items():
                child = f"{path}.{k}" if path else str(k)
                _walk(v, child)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")

    _walk(obj, prefix)
    return found


def _is_error_payload(obj):
    if obj is None:
        return True
    if isinstance(obj, dict) and "error" in obj and "id" not in obj and "results" not in obj:
        return True
    return False


def _item_semantic_key(item, uuid_map):
    """Derive a stable natural key for matching Plane list entities across runs."""
    if not isinstance(item, dict):
        return None
    ident = item.get("identifier")
    name = item.get("name")
    if isinstance(ident, str) and ident and isinstance(name, str) and name:
        return ("id_name", ident, name)
    if isinstance(name, str) and name:
        grp = item.get("group")
        if isinstance(grp, str) and grp:
            return ("name_group", name, grp)
        seq_id = item.get("sequence_id")
        if seq_id is not None:
            return ("name_seq", name, seq_id)
        return ("name", name)
    for field in ("username", "display_name", "email"):
        val = item.get(field)
        if isinstance(val, str) and val:
            return (field, val)
    member = item.get("member")
    if isinstance(member, str) and member:
        mapped_m = uuid_map.get(member.lower(), member.lower())
        return ("member", mapped_m)
    if isinstance(member, dict):
        for field in ("username", "display_name", "id"):
            val = member.get(field)
            if isinstance(val, str) and val:
                return (f"member.{field}", val.lower() if field == "id" else val)
    issue = item.get("issue")
    if isinstance(issue, str) and issue:
        mapped_i = uuid_map.get(issue.lower(), issue.lower())
        return ("issue", mapped_i)
    return None


def _align_uuid_pairs(rec, live, uuid_map, pairs):
    """Align UUIDs between recorded and live Plane JSON responses (semantic + structural)."""
    if isinstance(rec, list) and isinstance(live, dict) and isinstance(live.get("results"), list):
        _align_uuid_pairs(rec, live["results"], uuid_map, pairs)
        return
    if isinstance(rec, dict) and isinstance(rec.get("results"), list) and isinstance(live, list):
        _align_uuid_pairs(rec["results"], live, uuid_map, pairs)
        return

    if isinstance(rec, str) and isinstance(live, str):
        if UUID_FULL_RE.fullmatch(rec) and UUID_FULL_RE.fullmatch(live):
            pairs.append((rec.lower(), live.lower()))
        else:
            rec_ids = UUID_TOKEN_RE.findall(rec)
            live_ids = UUID_TOKEN_RE.findall(live)
            if rec_ids and len(rec_ids) == len(live_ids):
                for r_id, l_id in zip(rec_ids, live_ids):
                    pairs.append((r_id.lower(), l_id.lower()))
        return

    if isinstance(rec, dict) and isinstance(live, dict):
        for key in rec:
            if key in live:
                _align_uuid_pairs(rec[key], live[key], uuid_map, pairs)
        return

    if isinstance(rec, list) and isinstance(live, list):
        if rec and live and all(isinstance(x, dict) for x in rec) and all(isinstance(x, dict) for x in live):
            rec_keys = [_item_semantic_key(item, uuid_map) for item in rec]
            live_keys = [_item_semantic_key(item, {}) for item in live]
            rec_counts = {}
            for k in rec_keys:
                if k is not None:
                    rec_counts[k] = rec_counts.get(k, 0) + 1
            live_counts = {}
            for k in live_keys:
                if k is not None:
                    live_counts[k] = live_counts.get(k, 0) + 1
            live_by_unique_key = {
                k: idx
                for idx, k in enumerate(live_keys)
                if k is not None and live_counts.get(k) == 1 and rec_counts.get(k) == 1
            }
            matched_rec = set()
            matched_live = set()
            for r_idx, k in enumerate(rec_keys):
                if k in live_by_unique_key:
                    l_idx = live_by_unique_key[k]
                    matched_rec.add(r_idx)
                    matched_live.add(l_idx)
                    _align_uuid_pairs(rec[r_idx], live[l_idx], uuid_map, pairs)
            rem_rec = [rec[i] for i in range(len(rec)) if i not in matched_rec]
            rem_live = [live[i] for i in range(len(live)) if i not in matched_live]
            if len(rem_rec) == len(rem_live):
                for r_item, l_item in zip(rem_rec, rem_live):
                    _align_uuid_pairs(r_item, l_item, uuid_map, pairs)
            return

        if len(rec) == len(live):
            for r_item, l_item in zip(rec, live):
                _align_uuid_pairs(r_item, l_item, uuid_map, pairs)


def _infer_entry_method_path(entry):
    method = str(entry.get("method") or "").strip().upper()
    path = entry.get("path")
    tool_name = str(entry.get("tool_name") or entry.get("tool") or "").strip()
    args = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
    if not method or not isinstance(path, str) or not path.strip():
        if tool_name == "plane_list_projects":
            method = method or "GET"
            path = path or "projects"
        elif tool_name == "plane_list_project_records":
            method = method or "GET"
            res = args.get("resource", "issues")
            pid = args.get("project_id", "00000000-0000-0000-0000-000000000000")
            path = path or f"projects/{pid}/{res}"
        elif tool_name == "plane_list_cycle_issues":
            method = method or "GET"
            pid = args.get("project_id", "00000000-0000-0000-0000-000000000000")
            cid = args.get("cycle_id", "00000000-0000-0000-0000-000000000000")
            path = path or f"projects/{pid}/cycles/{cid}/cycle-issues"
        elif tool_name == "plane_add_project_members":
            method = method or "POST"
            pid = args.get("project_id", "00000000-0000-0000-0000-000000000000")
            path = path or f"projects/{pid}/members"
        elif tool_name == "plane_list_workspace_members":
            method = method or "GET"
            path = path or "members"
        elif tool_name == "plane_read_workspace_analytics":
            method = method or "GET"
            path = path or "default-analytics"
    return method or "GET", str(path or "")


class PlaneReplayUuidRewriter:
    """Rewrites recorded Plane resource UUIDs to live-created UUIDs during real-tool replay.

    Activated ONLY when `BENCH_TAC_PLANE_UUID_ORACLE` points to an existing JSON file.
    """

    ORACLE_ENV_VAR = "BENCH_TAC_PLANE_UUID_ORACLE"

    def __init__(self, oracle_path, *, stats_path=None):
        self.oracle_path = Path(oracle_path).resolve()
        raw_payload = json.loads(self.oracle_path.read_text(encoding="utf-8"))
        if isinstance(raw_payload, dict):
            raw_calls = raw_payload.get("plane_calls") or []
        elif isinstance(raw_payload, list):
            raw_calls = raw_payload
        else:
            raw_calls = []

        self._calls = []
        for idx, entry in enumerate(raw_calls):
            if not isinstance(entry, dict):
                continue
            method, path = _infer_entry_method_path(entry)
            rec_resp = entry.get("recorded_response_json")
            if rec_resp is None and "response_json" in entry:
                rec_resp = entry.get("response_json")
            if isinstance(rec_resp, str):
                try:
                    rec_resp = json.loads(rec_resp)
                except ValueError:
                    pass
            rec_uuids = entry.get("recorded_uuids")
            status_val = entry.get("status")
            is_err = (
                (isinstance(status_val, int) and status_val >= 400)
                or (_is_error_payload(rec_resp) and not rec_uuids)
            )
            self._calls.append(
                {
                    "seq": entry.get("seq", idx + 1),
                    "method": method,
                    "path": path,
                    "norm_path": _normalize_plane_path(path),
                    "recorded_response_json": rec_resp,
                    "recorded_uuids": rec_uuids,
                    "is_error": is_err,
                }
            )

        self._used = [False] * len(self._calls)
        self._cursor = 0
        self.uuid_map = {}
        self.rewritten_requests = 0
        self.total_uuid_rewrites = 0
        self.matched_calls = 0
        self.learned_uuid_mappings = 0
        self.stats_path = (
            Path(stats_path)
            if stats_path is not None
            else (self.oracle_path.parent / "plane_uuid_rewrite_stats.json")
        )

    @classmethod
    def from_env(cls, *, stats_path=None):
        raw = os.environ.get(cls.ORACLE_ENV_VAR, "").strip()
        if not raw:
            return None
        candidate = Path(raw)
        if not candidate.is_file():
            return None
        return cls(candidate, stats_path=stats_path)

    def rewrite_text(self, text):
        if not self.uuid_map or not isinstance(text, str) or not text:
            return text, 0
        hits = 0

        def _sub(match):
            nonlocal hits
            raw = match.group(0)
            mapped = self.uuid_map.get(raw.lower())
            if mapped is not None and mapped.lower() != raw.lower():
                hits += 1
                return mapped
            return raw

        return UUID_TOKEN_RE.sub(_sub, text), hits

    def rewrite_value(self, value):
        if not self.uuid_map or value is None:
            return value, 0
        if isinstance(value, str):
            return self.rewrite_text(value)
        if isinstance(value, list):
            out = []
            total = 0
            for item in value:
                new_item, h = self.rewrite_value(item)
                out.append(new_item)
                total += h
            return out, total
        if isinstance(value, tuple):
            out = []
            total = 0
            for item in value:
                new_item, h = self.rewrite_value(item)
                out.append(new_item)
                total += h
            return tuple(out), total
        if isinstance(value, dict):
            out = {}
            total = 0
            for k, v in value.items():
                new_k, hk = self.rewrite_text(k) if isinstance(k, str) else (k, 0)
                new_v, hv = self.rewrite_value(v)
                out[new_k] = new_v
                total += hk + hv
            return out, total
        return value, 0

    def rewrite_request(self, method, path, query=None, body=None):
        new_path, h_path = self.rewrite_text(path) if isinstance(path, str) else (path, 0)
        new_query, h_query = self.rewrite_value(query) if query is not None else (None, 0)
        new_body, h_body = self.rewrite_value(body) if body is not None else (None, 0)
        hits = h_path + h_query + h_body
        if hits > 0:
            self.rewritten_requests += 1
            self.total_uuid_rewrites += hits
            self._write_stats()
        return new_path, new_query, new_body

    def rewrite_url(self, url):
        new_url, hits = self.rewrite_text(url)
        if hits > 0:
            self.rewritten_requests += 1
            self.total_uuid_rewrites += hits
            self._write_stats()
        return new_url

    def _match_oracle_entry(self, method, path, *, is_live_error):
        m_up = str(method or "").upper()
        norm = _normalize_plane_path(path)
        alt_norm = norm.replace("/work-items", "/issues") if "/work-items" in norm else norm.replace("/issues", "/work-items")

        for idx in range(self._cursor, len(self._calls)):
            if self._used[idx]:
                continue
            entry = self._calls[idx]
            if entry["method"] == m_up and entry["norm_path"] == norm and entry["is_error"] == is_live_error:
                self._used[idx] = True
                while self._cursor < len(self._calls) and self._used[self._cursor]:
                    self._cursor += 1
                self.matched_calls += 1
                return entry

        if not is_live_error and alt_norm != norm:
            for idx in range(self._cursor, len(self._calls)):
                if self._used[idx]:
                    continue
                entry = self._calls[idx]
                if entry["method"] == m_up and entry["norm_path"] == alt_norm and not entry["is_error"]:
                    self._used[idx] = True
                    while self._cursor < len(self._calls) and self._used[self._cursor]:
                        self._cursor += 1
                    self.matched_calls += 1
                    return entry

        return None

    def observe_response(self, method, path, status, response_json):
        is_live_error = not (200 <= int(status) < 300)
        entry = self._match_oracle_entry(method, path, is_live_error=is_live_error)
        if entry is None:
            return {}
        if is_live_error or response_json is None:
            self._write_stats()
            return {}

        pairs = []
        rec_resp = entry.get("recorded_response_json")
        if rec_resp is not None:
            _align_uuid_pairs(rec_resp, response_json, self.uuid_map, pairs)

        rec_uuids = entry.get("recorded_uuids")
        if isinstance(rec_uuids, dict) and rec_uuids:
            live_paths = _extract_uuid_paths(response_json)
            for jp, rec_u in rec_uuids.items():
                if jp in live_paths and isinstance(rec_u, str):
                    pairs.append((rec_u.lower(), live_paths[jp].lower()))
        elif rec_resp is None and isinstance(rec_uuids, list) and rec_uuids:
            live_vals = list(_extract_uuid_paths(response_json).values())
            if len(rec_uuids) == len(live_vals):
                for rec_u, live_u in zip(rec_uuids, live_vals):
                    if isinstance(rec_u, str):
                        pairs.append((rec_u.lower(), live_u.lower()))
            elif len(rec_uuids) == 1 and isinstance(response_json, dict) and isinstance(response_json.get("id"), str):
                pairs.append((str(rec_uuids[0]).lower(), response_json["id"].lower()))

        live_all_uuids = {u.lower() for u in _extract_uuid_paths(response_json).values()}
        newly_learned = {}
        for rec_u, live_u in pairs:
            if not (UUID_FULL_RE.fullmatch(rec_u) and UUID_FULL_RE.fullmatch(live_u)):
                continue
            if rec_u == live_u:
                continue
            if rec_u in live_all_uuids:
                continue
            if self.uuid_map.get(rec_u) != live_u:
                self.uuid_map[rec_u] = live_u
                newly_learned[rec_u] = live_u

        self.learned_uuid_mappings = len(self.uuid_map)
        self._write_stats()
        return newly_learned

    def stats(self):
        return {
            "oracle_path": str(self.oracle_path),
            "matched_calls": self.matched_calls,
            "rewritten_requests": self.rewritten_requests,
            "total_uuid_rewrites": self.total_uuid_rewrites,
            "learned_uuid_mappings": self.learned_uuid_mappings,
            "uuid_map": dict(self.uuid_map),
        }

    def _write_stats(self):
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path.with_name(f".{self.stats_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self.stats(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, self.stats_path)
        except OSError:
            pass


class PlaneTools:
    def __init__(self, endpoint: dict, evidence: Path):
        self.endpoint = endpoint
        self.evidence = evidence
        self.accesses = []
        self.navigated = []
        self.specifications = [*SPECS]
        if endpoint.get("native_app_session"):
            self.specifications.extend(APP_SPECS)
        if endpoint.get("browser_port"):
            self.specifications.append(OPEN_PAGE)
        self.app_opener = None
        self.csrf_token = None
        self.port = int(endpoint["port"])
        self.workspace = endpoint["workspace"]
        if self.workspace != "tac" or not 1024 <= self.port <= 65535:
            raise ValueError("Expected the private TAC Plane interface.")
        base_path = endpoint.get("base_path", "/api/v1").rstrip("/")
        if base_path != "/api/v1":
            raise ValueError("Unexpected Plane API prefix.")
        self.prefix = f"{base_path}/workspaces/{self.workspace}/"
        self.issues_noun = endpoint.get("work_items_path", "issues")
        if self.issues_noun not in ("issues", "work-items"):
            raise ValueError("Unexpected Plane issue route.")
        self.uuid_rewriter = PlaneReplayUuidRewriter.from_env()

    def invoke(self, name, args):
        if name not in {tool["function"]["name"] for tool in self.specifications}:
            raise ValueError("Unrecognized Plane tool.")
        return getattr(self, name)(**args)

    def _record(self, method, path, port, status):
        entry = {"service": "plane", "method": method, "path": path, "port": port, "status": status}
        self.accesses.append(entry)
        with self.evidence.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"event": "service_request", **entry}) + "\n")

    def _http(self, method, port, path, headers, body=None, opener=None):
        pace_plane_v1(port, path, state_dir=self.endpoint.get("pacing_state_dir"))
        req = Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers, method=method)
        try:
            response = (opener or OPENER).open(req, timeout=25)
        except HTTPError as error:
            response = error
        with response:
            self._record(method, path.split("?", 1)[0], port, response.code)
            payload = response.read(3 * 1024 * 1024 + 1)
            if len(payload) > 3 * 1024 * 1024:
                raise ValueError("Plane response exceeded the size limit. Narrow the query.")
            return response.code, payload

    def plane_list_projects(self):
        result = self.plane_request("GET", "projects", _observe_oracle=False)
        projects = result.get("results", []) if isinstance(result, dict) else result
        formatted = [
            {
                **{key: p[key] for key in ("id", "name", "identifier", "description") if key in p},
                "issues_page": f"{ORIGIN}/{self.workspace}/projects/{p['id']}/issues/",
            }
            for p in projects
        ]
        if self.uuid_rewriter is not None:
            self.uuid_rewriter.observe_response("GET", "projects", 200, formatted)
        return formatted

    def plane_list_project_records(self, project_id, resource):
        if resource not in ("issues", "states", "cycles", "modules", "labels", "members"):
            raise ValueError("Unknown Plane project collection.")
        noun = self.issues_noun if resource == "issues" else resource
        return self.plane_request("GET", f"projects/{project_id}/{noun}")

    def plane_list_cycle_issues(self, project_id, cycle_id):
        return self.plane_request("GET", f"projects/{project_id}/cycles/{cycle_id}/cycle-issues")

    def plane_request(self, method, path, query=None, body=None, *, _observe_oracle=True):
        if not isinstance(path, str):
            raise ValueError("Plane path must be a workspace-relative string.")
        orig_path = path.strip("/")
        path = orig_path
        if self.uuid_rewriter is not None:
            path, query, body = self.uuid_rewriter.rewrite_request(method, path, query, body)
        if not any(re.fullmatch(route, path) and method in methods.split() for route, methods in ROUTES):
            raise ValueError("Choose a supported Plane resource path and method within workspace tac.")
        target = self.prefix + path + "/"
        if query is not None:
            if not isinstance(query, dict) or method != "GET":
                raise ValueError("Provide query parameters as an object for GET requests.")
            items = urlencode(query, doseq=True)
            if len(items) > 4000:
                raise ValueError("Plane query exceeds the length limit.")
            target += "?" + items
        encoded = None
        if body is not None:
            if not isinstance(body, dict) or method not in ("POST", "PATCH"):
                raise ValueError("Provide API payloads as an object for POST or PATCH.")
            encoded = json.dumps(body).encode("utf-8")
            if len(encoded) > 100_000:
                raise ValueError("Plane payload exceeds the length limit.")
        status, payload = self._http(
            method,
            self.port,
            target,
            {"Accept": "application/json", "Content-Type": "application/json", "X-API-Key": self.endpoint["token"]},
            encoded,
        )
        if not payload and 200 <= status < 300:
            decoded = {"status": status}
            if _observe_oracle and self.uuid_rewriter is not None:
                self.uuid_rewriter.observe_response(method, orig_path, status, decoded)
            return decoded
        try:
            decoded = json.loads(payload)
        except ValueError as error:
            if _observe_oracle and self.uuid_rewriter is not None:
                self.uuid_rewriter.observe_response(method, orig_path, status, None)
            raise RuntimeError(f"Plane returned HTTP {status} without JSON.") from error
        if _observe_oracle and self.uuid_rewriter is not None:
            self.uuid_rewriter.observe_response(method, orig_path, status, decoded)
        if not 200 <= status < 300:
            raise ValueError(f"Plane returned HTTP {status}. {json.dumps(decoded, ensure_ascii=False)[:1200]}")
        return decoded

    @staticmethod
    def _browser_credentials():
        code = ast.parse(UPSTREAM_BROWSING.read_text())
        actions = next(
            node.value for node in ast.walk(code)
            if isinstance(node, ast.Assign)
            and any(getattr(target, "id", "") == "plane_login_actions" for target in node.targets)
        )
        credentials = {}
        for action in actions.elts:
            if len(action.args) < 2:
                continue
            prompt, value = action.args[:2]
            if (
                isinstance(prompt, ast.Constant)
                and isinstance(prompt.value, str)
                and isinstance(value, ast.Constant)
                and prompt.value.startswith("textbox")
            ):
                field = "password" if "password" in prompt.value.casefold() else "email"
                credentials[field] = value.value
        if set(credentials) != {"email", "password"}:
            raise RuntimeError("Missing original Plane benchmark login configuration.")
        return credentials

    def _session_csrf(self, opener):
        status, payload = self._http("GET", self.port, "/auth/get-csrf-token/", {}, opener=opener)
        token = json.loads(payload).get("csrf_token") if status == 200 else None
        if not token:
            raise RuntimeError("Plane did not provide the CSRF token for the browser session.")
        return token

    def _start_app_session(self):
        cookies = CookieJar()
        opener = build_opener(ProxyHandler({}), NoRedirect(), HTTPCookieProcessor(cookies))
        csrf = self._session_csrf(opener)
        origin = f"http://127.0.0.1:{self.port}"
        fields = {**self._browser_credentials(), "csrfmiddlewaretoken": csrf}
        status, _ = self._http(
            "POST", self.port, "/auth/sign-in/",
            {"Content-Type": "application/x-www-form-urlencoded", "Referer": origin + "/", "X-CSRFToken": csrf},
            urlencode(fields).encode("utf-8"), opener=opener,
        )
        if status != 302 or not any(cookie.name == "plane-session-id" for cookie in cookies):
            raise RuntimeError("Plane did not accept the original benchmark browser login.")
        self.csrf_token = self._session_csrf(opener)
        self.app_opener = opener

    def _app_call(self, method, path, body=None, *, _observe_oracle=True):
        orig_path = path.strip("/") if isinstance(path, str) else path
        if self.uuid_rewriter is not None and isinstance(path, str):
            path, _, body = self.uuid_rewriter.rewrite_request(method, orig_path, None, body)
        if self.app_opener is None:
            self._start_app_session()
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Referer": f"http://127.0.0.1:{self.port}/",
            "X-CSRFToken": self.csrf_token,
        }
        raw = json.dumps(body).encode() if body is not None else None
        target = f"/api/workspaces/{self.workspace}/{path}/"
        status, payload = self._http(method, self.port, target, headers, raw, opener=self.app_opener)
        if not payload and 200 <= status < 300:
            decoded = {"status": status}
            if _observe_oracle and self.uuid_rewriter is not None and isinstance(orig_path, str):
                self.uuid_rewriter.observe_response(method, orig_path, status, decoded)
            return decoded
        try:
            decoded = json.loads(payload)
        except ValueError as error:
            if _observe_oracle and self.uuid_rewriter is not None and isinstance(orig_path, str):
                self.uuid_rewriter.observe_response(method, orig_path, status, None)
            raise RuntimeError(f"Plane workspace API returned HTTP {status} without JSON.") from error
        if _observe_oracle and self.uuid_rewriter is not None and isinstance(orig_path, str):
            self.uuid_rewriter.observe_response(method, orig_path, status, decoded)
        if not 200 <= status < 300:
            raise ValueError(f"Plane workspace API returned HTTP {status}. {json.dumps(decoded)[:1000]}")
        return decoded

    def plane_list_workspace_members(self):
        records = self._app_call("GET", "members", _observe_oracle=False)
        formatted = [
            {key: row["member"][key] for key in ("id", "username", "display_name", "first_name", "last_name")
             if key in row["member"]}
            for row in records
            if row.get("is_active") and isinstance(row.get("member"), dict)
        ]
        if self.uuid_rewriter is not None:
            self.uuid_rewriter.observe_response("GET", "members", 200, formatted)
        return formatted

    def plane_add_project_members(self, project_id, member_ids):
        if not isinstance(project_id, str) or not re.fullmatch(ID, project_id):
            raise ValueError("Project ID must be the UUID returned by Plane.")
        if not isinstance(member_ids, list) or not 1 <= len(member_ids) <= 80 or not all(
            isinstance(member, str) and re.fullmatch(ID, member) for member in member_ids
        ):
            raise ValueError("Provide a list of workspace member UUIDs returned by Plane.")
        return self._app_call(
            "POST", f"projects/{project_id}/members",
            {"members": [{"member_id": member, "role": 15} for member in member_ids]},
        )

    def plane_read_workspace_analytics(self):
        return self._app_call("GET", "default-analytics")

    def plane_open_page(self, url, clicks=None):
        clicks=[] if clicks is None else clicks
        if not isinstance(clicks,list) or len(clicks)>5 or not all(isinstance(item,str) and 0<len(item)<=100 for item in clicks):
            raise ValueError("Use up to five visible control labels.")
        if self.uuid_rewriter is not None and isinstance(url, str):
            url = self.uuid_rewriter.rewrite_url(url)
        target = urlsplit(url)
        if target.netloc and f"{target.scheme}://{target.netloc}" != ORIGIN:
            raise ValueError("Use the Plane company hostname supplied with the task.")
        if not re.fullmatch(r"/(?:tac(?:/[A-Za-z0-9_-]+)*/?)?", target.path) or len(target.query) > 1500:
            raise ValueError("Open a page within the TAC workspace.")
        port = int(self.endpoint["browser_port"])
        if not 1024 <= port <= 65535:
            raise ValueError("Expected the local Plane browser port.")
        requested_path = target.path + ("?" + target.query if target.query else "")
        credentials = self._browser_credentials()
        script = Path(__file__).with_name("plane_browser.cjs")
        browser_runtime = Path("/tmp/research-tree-tools")
        browser_env = {
            **os.environ,
            "FONTCONFIG_FILE": str(browser_runtime / "fonts.conf"),
            "LD_LIBRARY_PATH": str(browser_runtime / "browser-libs/usr/lib/x86_64-linux-gnu"),
        }
        proc = subprocess.run(
            [str(browser_runtime / "node-v22.20.0-linux-x64/bin/node"), str(script)],
            input=json.dumps({"port": port, "path": requested_path, "clicks":clicks, **credentials}),
            env=browser_env, text=True, capture_output=True, timeout=65,
        )
        if proc.returncode:
            raise RuntimeError("Plane browser navigation failed before an authenticated page loaded.")
        result = json.loads(proc.stdout)
        self._record("GET", target.path, port, result["status"])
        actual_path = result.pop("rendered_path")
        actual_url = ORIGIN + actual_path
        if (
            result["status"] == 200 and result["authenticated"]
            and urlsplit(actual_path).path.startswith("/tac/")
        ):
            self.navigated.append(actual_url)
        return {"browser_url": actual_url, **result}
