"""Authenticate, checkpoint and reset this sweep's isolated GitLab VM."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from html.parser import HTMLParser
from http.client import HTTPConnection, HTTPException
from http.cookies import SimpleCookie
import json
import os
from pathlib import Path
import secrets
import socket
from time import monotonic, sleep
from urllib.parse import quote, urlencode


OUTPUT = Path(__file__).resolve().parent
WORK = Path((OUTPUT / "runtime-directory.txt").read_text().strip())
PIN = "sha256:6c61011c225953f3c081eb44e5ba80068489f31289aeb31ccf621c3df024142e"
EXPECTED_BASE = "sha256:c5e575f13858c69d882217d8e40024250c36a171228a78da5a3d2d19d3890ff5"
PORTS = {"full": 18086, "base": 18088}
ENDPOINT = {"full": "gitlab-service.json", "base": "gitlab-base-service.json"}
SNAPSHOT = "tac-turn30-clean"
HOST = "the-agent-company.com:8929"
ORIGIN = f"http://{HOST}"


def atomic_json(path, payload):
    stage = path.with_suffix(".stage")
    fd = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    os.chmod(stage, 0o600)
    stage.replace(path)


def request(port, method, path, headers=None, data=None, timeout=90):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=data, headers={"Host": HOST, **(headers or {})})
        response = conn.getresponse()
        body = response.read(12 * 1024 * 1024 + 1)
        if len(body) > 12 * 1024 * 1024:
            raise RuntimeError("GitLab preflight returned an unexpectedly large response.")
        return response.status, response.headers, body
    finally:
        conn.close()


def json_request(port, method, path, token=None, data=None, timeout=90, oauth=False):
    headers = {"Accept": "application/json"}
    if token:
        key, value = ("Authorization", "Bearer " + token) if oauth else ("PRIVATE-TOKEN", token)
        headers[key] = value
    if data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    status, _, raw = request(port, method, path, headers, data, timeout)
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, None


class SessionForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.csrf = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "input" and values.get("name") == "authenticity_token":
            self.csrf = values.get("value")


def browser_login(port, password):
    cookies = {}

    def cookie_headers():
        return {"Cookie": "; ".join(f"{key}={value}" for key, value in cookies.items())}

    def capture(headers):
        for header in headers.get_all("Set-Cookie", []):
            parsed = SimpleCookie()
            parsed.load(header)
            cookies.update((key, item.coded_value) for key, item in parsed.items())

    status, headers, body = request(port, "GET", "/users/sign_in", timeout=35)
    if status != 200:
        return None
    capture(headers)
    form = SessionForm()
    form.feed(body.decode("utf-8", "replace"))
    if not form.csrf:
        return None
    form_data = urlencode({
        "authenticity_token": form.csrf, "user[login]": "root",
        "user[password]": password, "user[remember_me]": "0",
    }).encode()
    status, headers, _ = request(
        port, "POST", "/users/sign_in",
        {**cookie_headers(), "Origin": ORIGIN, "Referer": ORIGIN + "/users/sign_in",
         "Content-Type": "application/x-www-form-urlencoded"},
        form_data,
    )
    if status not in {302, 303} or "/users/sign_in" in headers.get("Location", ""):
        return None
    capture(headers)
    status, _, html = request(port, "GET", "/dashboard/projects", cookie_headers())
    if status != 200 or b"/users/sign_out" not in html:
        return None
    return cookie_headers()["Cookie"]


def mode_password(mode, readback):
    if mode == "base":
        return readback["initial-password"]
    layout = WORK / "full-image"
    index = json.loads((layout / "index.json").read_text())
    layers = layout / "blobs" / "sha256"
    manifest = json.loads((layers / index["manifests"][0]["digest"].split(":")[1]).read_text())
    config = json.loads((layers / manifest["config"]["digest"].split(":")[1]).read_text())
    key = "GITLAB_ROOT_PASSWORD="
    value = next((item for item in config["config"].get("Env", []) if item.startswith(key)), None)
    return value.removeprefix(key) if value else None


def admin_identity(port, token, timeout=45):
    if not token:
        return False
    status, user = json_request(port, "GET", "/api/v4/user", token, timeout=timeout)
    return (status == 200 and isinstance(user, dict) and user.get("username") == "root"
            and user.get("id") == 1 and user.get("is_admin", True) is True)


def try_auth(mode, port):
    bootstrap = WORK / f"{mode}-bootstrap-credentials.json"
    readback = json.loads(bootstrap.read_text()) if bootstrap.exists() else {"pat": ""}
    password = mode_password(mode, readback)
    possible = ["root-token", readback["pat"]] if mode == "full" else [readback["pat"]]
    for token in possible:
        if admin_identity(port, token):
            return token, password
    if password:
        form = urlencode({
            "grant_type": "password", "username": "root", "password": password, "scope": "api",
        }).encode()
        status, _, raw = request(
            port, "POST", "/oauth/token",
            {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            form,
        )
        grant = json.loads(raw) if status == 200 else None
        oauth_token = grant.get("access_token") if isinstance(grant, dict) else None
        if oauth_token:
            status, pat = json_request(
                port, "POST", "/api/v4/users/1/personal_access_tokens", oauth_token,
                {"name": "TAC full sweep local", "scopes": ["api"],
                 "expires_at": str(date.today() + timedelta(days=2))}, oauth=True,
            )
            token = pat.get("token") if isinstance(pat, dict) else None
            if status == 201 and admin_identity(port, token):
                return token, password
    return None, None


def seeded_projects(port, token, allow_named_probes=False):
    projects = []
    inventory_status = None
    for page in range(1, 21):
        status, rows = json_request(port, "GET", f"/api/v4/projects?per_page=100&page={page}", token)
        inventory_status = status
        if status != 200 or not isinstance(rows, list):
            if not allow_named_probes:
                raise RuntimeError(f"GitLab project inventory responded HTTP {status}.")
            break
        projects.extend({"id": row["id"], "path": row["path_with_namespace"]} for row in rows)
        if len(rows) < 100:
            return projects, {"inventory_status": inventory_status, "degraded": False, "named_projects": {}}
    if not allow_named_probes:
        raise RuntimeError("Private GitLab returned more than 2000 projects.")

    status, rows = json_request(port, "GET", "/api/v4/projects?simple=true&per_page=100", token)
    projects = [
        {"id": row["id"], "path": row["path_with_namespace"]} for row in rows
    ] if status == 200 and isinstance(rows, list) else []
    known = {item["path"].casefold() for item in projects}
    names = ("doc", "risingwave", "janusgraph", "openhands", "sotopia", "OpenSearch", "bustub")

    def probe(name):
        path = "/api/v4/projects/" + quote("root/" + name, safe="")
        result = {}
        project_id = None
        for kind, url in (
            ("detail", path), ("issues", path + "/issues?per_page=1"),
            ("tree", path + "/repository/tree?per_page=1"),
        ):
            try:
                code, data = json_request(port, "GET", url, token, timeout=40)
            except OSError as error:
                code, data = type(error).__name__, None
            result[kind] = code
            if code == 200 and kind == "detail" and isinstance(data, dict):
                if str(data.get("path_with_namespace", "")).casefold() == ("root/" + name).casefold():
                    project_id = data["id"]
            if code == 200 and kind == "issues" and isinstance(data, list) and data and project_id is None:
                project_id = data[0].get("project_id")
        return "root/" + name, project_id, result

    report = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, identifier, results in pool.map(probe, names):
            report[name] = results
            if identifier is not None and name.casefold() not in known:
                projects.append({"id": identifier, "path": name})
    if not any(
        outcome.get(field) == 200 for outcome in report.values() for field in ("issues", "tree")
    ):
        raise RuntimeError(f"GitLab inventory and all named repository routes failed: {report}")
    return projects, {"inventory_status": inventory_status, "simple_inventory_status": status,
                      "degraded": True, "named_projects": report}


def qmp(mode, operation):
    target = WORK / f"{mode}-qmp.sock"
    if not target.is_socket():
        raise RuntimeError("The requested GitLab VM does not expose its private monitor.")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(180)
        client.connect(str(target))
        with client.makefile("rwb", buffering=0) as stream:
            greeting = json.loads(stream.readline())
            if "QMP" not in greeting:
                raise RuntimeError("Unrecognized GitLab VM monitor endpoint.")

            def command(name, arguments=None):
                payload = {"execute": name, "id": name}
                if arguments:
                    payload["arguments"] = arguments
                stream.write(json.dumps(payload).encode() + b"\r\n")
                while True:
                    raw = stream.readline()
                    if not raw:
                        raise RuntimeError("GitLab monitor closed before responding.")
                    response = json.loads(raw)
                    if response.get("id") == name:
                        if "error" in response:
                            raise RuntimeError(f"GitLab VM monitor {name} failed: {response['error']}")
                        return response["return"]

            command("qmp_capabilities")
            reported = command("human-monitor-command", {"command-line": operation})
            if reported and operation != "info snapshots":
                raise RuntimeError(f"GitLab VM {operation} returned {reported.strip()}")
            if operation == "info snapshots":
                return reported
            status = command("query-status")
            if status.get("running") is not True:
                raise RuntimeError(f"GitLab VM is {status.get('status')} after {operation}.")


def verify_version(port, token):
    status, version = json_request(port, "GET", "/api/v4/version", token)
    if status != 200 or not isinstance(version, dict) or not version.get("version", "").startswith("17.5.1"):
        raise RuntimeError(f"Expected authenticated GitLab CE 17.5.1, got HTTP {status}.")
    return version["version"]


def project_smoke(port, token, inventory):
    catalog = {str(item["path"]).casefold(): item["id"] for item in inventory}
    checks = {}
    if not {"root/doc", "root/risingwave", "root/janusgraph", "root/openhands", "root/sotopia"} <= set(catalog):
        raise RuntimeError("The official GitLab seed is missing required projects.")
    status, issue = json_request(port, "GET", f"/api/v4/projects/{catalog['root/openhands']}/issues/3797", token)
    checks["openhands_issue_3797"] = status == 200 and isinstance(issue, dict) and issue.get("iid") == 3797
    for name in ("root/risingwave", "root/openhands", "root/janusgraph"):
        status, trees = json_request(port, "GET", f"/api/v4/projects/{catalog[name]}/repository/tree?per_page=1", token)
        checks[f"{name}_nonempty_repo"] = status == 200 and isinstance(trees, list) and bool(trees)
    if not all(value for name, value in checks.items() if name.endswith("_nonempty_repo")):
        raise RuntimeError(f"Official GitLab seed smoke checks did not pass: {checks}")
    return checks


def verify_restorable_state(mode, token, issue_projects=()):
    port = PORTS[mode]
    marker = "tac-reset-probe-" + secrets.token_hex(5)
    mutation_seen = False
    written_paths = []
    try:
        for project in issue_projects:
            path = "/api/v4/projects/" + quote(project, safe="") + "/issues"
            status, data = json_request(port, "POST", path, token, {"title": marker})
            if status != 201 or not isinstance(data, dict) or not data.get("iid"):
                continue
            written_paths.append(path + "/" + str(data["iid"]))
            confirmed, _ = json_request(port, "GET", written_paths[0], token)
            mutation_seen = confirmed == 200
            if mutation_seen:
                break
        if not mutation_seen:
            probe = "/api/v4/projects/" + quote("root/" + marker, safe="")
            written_paths.append(probe)
            status, _ = json_request(port, "POST", "/api/v4/projects", token, {
                "name": marker, "path": marker, "visibility": "private",
            })
            if status == 201:
                confirm, _ = json_request(port, "GET", probe, token)
                mutation_seen = confirm == 200
    except (OSError, HTTPException):
        pass
    finally:
        qmp(mode, f"loadvm {SNAPSHOT}")
    wait_for_baseline(mode, token)
    for probe in written_paths:
        status, _ = json_request(port, "GET", probe, token)
        if status != 404:
            raise RuntimeError(f"GitLab state after reverting the disposable marker returned HTTP {status}.")
    return mutation_seen


def finish_preflight(mode, token, password):
    provenance = json.loads((OUTPUT / f"{mode}-image-provenance.json").read_text())
    digest = provenance["used_image_manifest"]
    if digest != (PIN if mode == "full" else EXPECTED_BASE):
        raise RuntimeError("GitLab image manifest provenance did not match the pinned run.")
    port = PORTS[mode]
    version = verify_version(port, token)
    inventory, api_scope = seeded_projects(port, token, allow_named_probes=mode == "full")
    if mode == "full" and not api_scope["degraded"]:
        checks = project_smoke(port, token, inventory)
    else:
        checks = {}
    try:
        cookie = browser_login(port, password) if password else None
    except (OSError, HTTPException):
        cookie = None
    qmp(mode, f"savevm {SNAPSHOT}")
    if SNAPSHOT not in qmp(mode, "info snapshots"):
        raise RuntimeError("GitLab baseline snapshot was not created.")
    issue_projects = [name for name, statuses in api_scope["named_projects"].items()
                      if statuses.get("issues") == 200 and name != "root/doc"]
    mutation_reset_verified = verify_restorable_state(mode, token, issue_projects)
    scope = "full_official_tac_gitlab_seed" if mode == "full" else "matched_tac_gitlab_base_only"
    if api_scope["degraded"]:
        if not mutation_reset_verified:
            raise RuntimeError("The available GitLab APIs did not prove clean task write/rollback.")
        scope = "full_official_tac_gitlab_seed_partial_api"
    private = {
        "port": port, "token": token, "browser_cookie": cookie, "base_path": "/api/v4",
        "official_version": version, "service_scope": scope, "api_scope": api_scope,
        "project_path": "root/risingwave", "image_digest": digest,
        "seed_provenance": {"scope": scope, "image_manifest": digest,
                            "mutation_reset_verified": mutation_reset_verified},
        "restored_snapshot": True,
        "fixture": ("Official TAC preseeded GitLab image" if mode == "full"
                    else "GitLab base for pinned milestone fixture only"),
        "reset_command": ["python3", str(Path(__file__).resolve()), mode, "reset"],
    }
    if mode == "base":
        private["project_ids"] = ["root/risingwave"]
    atomic_json(OUTPUT / ENDPOINT[mode], private)
    public = {
        "port": port, "version": version, "scope": scope, "seeded_projects": inventory,
        "api_scope": api_scope,
        "smoke_checks": checks, "baseline_reset_verified": True, "authenticated_browser": bool(cookie),
        "mutation_reset_verified": mutation_reset_verified,
        "endpoint_file": str(OUTPUT / ENDPOINT[mode]),
        "image_digest": digest,
    }
    atomic_json(OUTPUT / f"{mode}-seed-readiness.json", public)
    print(json.dumps(public, ensure_ascii=False), flush=True)


def wait_for_baseline(mode, token):
    deadline = monotonic() + 75
    while monotonic() < deadline:
        try:
            if admin_identity(PORTS[mode], token, timeout=12):
                return
        except (OSError, HTTPException):
            pass
        sleep(2)
    raise RuntimeError("GitLab did not return an authenticated API response after snapshot reset.")


def wait_until_ready(mode, wait_seconds):
    if (OUTPUT / ENDPOINT[mode]).exists():
        raise RuntimeError("A GitLab endpoint is already published. Use reset for its existing baseline.")
    port = PORTS[mode]
    deadline = monotonic() + wait_seconds
    while monotonic() < deadline:
        if (OUTPUT / f"{mode}-guest-exit-code").exists():
            raise RuntimeError("GitLab VM exited before its authenticated state could be verified.")
        try:
            status, _, _ = request(port, "GET", "/users/sign_in", timeout=15)
            if status in {200, 302}:
                token, password = try_auth(mode, port)
                if token:
                    finish_preflight(mode, token, password)
                    return
        except (OSError, HTTPException):
            pass
        sleep(15)
    raise RuntimeError("GitLab readiness and authenticated admin preflight reached their deadline.")


def reset(mode):
    endpoint = json.loads((OUTPUT / ENDPOINT[mode]).read_text())
    qmp(mode, f"loadvm {SNAPSHOT}")
    wait_for_baseline(mode, endpoint["token"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=tuple(PORTS))
    parser.add_argument("operation", choices=("ready", "reset"))
    parser.add_argument("--wait-seconds", type=int, default=4200)
    options = parser.parse_args()
    if options.operation == "ready":
        wait_until_ready(options.mode, options.wait_seconds)
    else:
        reset(options.mode)


if __name__ == "__main__":
    main()
