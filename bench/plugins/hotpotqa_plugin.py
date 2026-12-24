"""Three-stage BenchmarkPlugin for VIA HotPotQA (`hotpotqa`) with 100% offline retrieval.

Separates:
1. `prepare`: Validates `case_id` against local `hotpot_dev_fullwiki_v1.json` and stages ONLY
   `question` / metadata in `hotpotqa/task-input.json` (strictly withholding `answer`,
   `supporting_facts`, `case_id`, and `solo_agent_s` from the online runner).
2. `run_online`: Executes Oracle-Free LATS (parallel MCTS branch expansion + parallel LLM
   self-evaluation via `asyncio.gather`) or ReAct against `{gateway_url}/v1` and the local
   read-only SQLite+FTS5 2017 Wikipedia corpus (`hotpot_wiki_2017.sqlite`), with socket-level
   external network blocking and full `RequestSpan` / `ToolSpan` telemetry.
3. `grade`: Computes official HotPotQA Exact Match (`EM`) and token-level `F1` offline against
   ground truth with zero network or model calls.
"""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import string
import subprocess
import time
from typing import Any
from urllib.parse import urlsplit

from bench.contracts import (
    BENCH_ASSETS_ROOT,
    DEFAULT_MODEL_ID,
    get_active_model_id,
    EXTERNAL_GLUE_DIR,
    HDR_TASK_ID,
    HDR_TASK_PRIORITY,
    HDR_TASK_ROLE,
    HOTPOT_PYTHON,
    SMOKE_DIR,
    VALID_PRIORITIES,
    BenchmarkPlugin,
    GradeResult,
    OnlineRunResult,
    RequestSpan,
    ToolSpan,
    atomic_write_json,
)

def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


VIA_AGENTBENCH_DIR = Path(
    os.environ.get(
        "BENCH_HOTPOT_VIA_DIR",
        str(
            (EXTERNAL_GLUE_DIR / "hotpotqa/via_agentbench")
            if _safe_is_dir(EXTERNAL_GLUE_DIR / "hotpotqa/via_agentbench")
            else (SMOKE_DIR / "via-agentbench")
        ),
    )
)
HOTPOT_DATASET_PATH = Path(
    os.environ.get(
        "BENCH_HOTPOT_DATASET_PATH",
        str(
            (BENCH_ASSETS_ROOT / "hotpotqa/dataset/hotpot_dev_fullwiki_v1.json")
            if _safe_is_file(BENCH_ASSETS_ROOT / "hotpotqa/dataset/hotpot_dev_fullwiki_v1.json")
            else (VIA_AGENTBENCH_DIR / "dataset/hotpot_dev_fullwiki_v1.json")
        ),
    )
)
HOTPOT_OFFLINE_WIKI_DIR = Path(
    os.environ.get(
        "BENCH_HOTPOT_RETRIEVER_DIR",
        str(
            (EXTERNAL_GLUE_DIR / "hotpotqa/offline_wiki")
            if _safe_is_dir(EXTERNAL_GLUE_DIR / "hotpotqa/offline_wiki")
            else (SMOKE_DIR / "via-hotpotqa-smoke/offline_wiki")
        ),
    )
)
HOTPOT_SQLITE_PATH = Path(
    os.environ.get(
        "BENCH_HOTPOT_SQLITE_PATH",
        str(
            (BENCH_ASSETS_ROOT / "hotpotqa/offline_wiki/hotpot_wiki_2017.sqlite")
            if _safe_is_file(BENCH_ASSETS_ROOT / "hotpotqa/offline_wiki/hotpot_wiki_2017.sqlite")
            else (HOTPOT_OFFLINE_WIKI_DIR / "hotpot_wiki_2017.sqlite")
        ),
    )
)

VALID_AGENT_MODES = frozenset({"lats", "react"})

_DATASET_INDEX_CACHE: dict[Path, dict[str, dict[str, Any]]] = {}


def _normalize_gateway_base(gateway_url: str) -> str:
    raw = gateway_url.strip().rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3].rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid gateway_url: {gateway_url!r}")
    return raw


def _parse_case_spec(case_id: str, default_mode: str = "lats") -> tuple[str, str]:
    raw = str(case_id or "").strip()
    if not raw:
        raise ValueError("HotpotQA case_id must be non-empty")
    if "::" in raw:
        mode_part, raw_id = raw.split("::", 1)
        mode = mode_part.strip().lower()
        cid = raw_id.strip()
        if mode not in VALID_AGENT_MODES or not cid:
            raise ValueError(f"Invalid HotpotQA mode-prefixed case_id: {case_id!r}")
        return mode, cid
    return default_mode, raw


def _load_hotpot_index(dataset_path: Path = HOTPOT_DATASET_PATH) -> dict[str, dict[str, Any]]:
    resolved = Path(dataset_path).resolve()
    cached = _DATASET_INDEX_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.is_file():
        raise FileNotFoundError(f"HotpotQA dataset file not found: {resolved}")
    rows = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSON list in HotpotQA dataset: {resolved}")
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("_id"):
            index[str(row["_id"]).strip()] = row
    _DATASET_INDEX_CACHE[resolved] = index
    return index


def list_hotpotqa_inventory(dataset_path: Path = HOTPOT_DATASET_PATH) -> list[str]:
    """Return sorted official HotPotQA dev `_id`s available locally."""
    return sorted(_load_hotpot_index(dataset_path).keys())


def normalize_hotpot_answer(s: str) -> str:
    """Official HotPotQA answer normalization (Yao et al. / Yang et al. 2018)."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(str(s or "").lower())))


def compute_hotpot_f1(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Official HotPotQA token-level (F1, precision, recall)."""
    normalized_prediction = normalize_hotpot_answer(prediction)
    normalized_ground_truth = normalize_hotpot_answer(ground_truth)
    zero_metric = (0.0, 0.0, 0.0)
    if (
        normalized_prediction in ("yes", "no", "noanswer")
        and normalized_prediction != normalized_ground_truth
    ):
        return zero_metric
    if (
        normalized_ground_truth in ("yes", "no", "noanswer")
        and normalized_prediction != normalized_ground_truth
    ):
        return zero_metric

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return zero_metric
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return f1, precision, recall


_HOTPOT_ONLINE_RUNNER = '''"""Isolated Oracle-Free LATS / ReAct online runner for one HotPotQA task.

Enforces:
- Socket-level & HTTP-level allowlist to `(GW_HOST, GW_PORT)` ONLY (zero external network).
- Zero access to `case_id`, `gt_answer`, `supporting_facts`, or `solo_agent_s`.
- Parallel branch generation & parallel value evaluation via `asyncio.gather` in LATS mode.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import json
import math
from pathlib import Path
import re
import socket
import sys
from time import monotonic_ns
from typing import Any
from urllib.parse import urlsplit

import httpx

CONFIG = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
HP_ROOT = Path(CONFIG["hp_root"]).resolve()
TASK_INPUT = json.loads((HP_ROOT / "task-input.json").read_text(encoding="utf-8"))
GATEWAY_BASE = str(CONFIG["gateway_base"])
V1_ENDPOINT = str(CONFIG["v1_endpoint"]).rstrip("/")
RUN_TASK_ID = str(CONFIG["run_task_id"])
HEADERS = dict(CONFIG["headers"])
SQLITE_PATH = Path(CONFIG["sqlite_path"])
RETRIEVER_DIR = Path(CONFIG["retriever_dir"])
VIA_AGENTBENCH_DIR = Path(CONFIG["via_agentbench_dir"])
DEFAULT_MODEL = str(CONFIG.get("default_model") or "Qwen3.6-35B-A3B")
AGENT_MODE = str(TASK_INPUT.get("agent_mode") or CONFIG.get("agent_mode") or "lats").lower()
LATS_CFG = dict(CONFIG.get("lats_config") or {})
REQ_TIMEOUT_S = float(CONFIG.get("request_timeout_s") or 180.0)

GW_PARSED = urlsplit(GATEWAY_BASE)
GW_HOST = GW_PARSED.hostname or "127.0.0.1"
GW_PORT = int(GW_PARSED.port or (443 if GW_PARSED.scheme == "https" else 80))
ALLOWED_HOSTS = {GW_HOST}
if GW_HOST in ("127.0.0.1", "localhost", "::1"):
    ALLOWED_HOSTS.update({"127.0.0.1", "localhost", "::1"})

# Socket-level external network block: allow ONLY the local/configured Layer-2 Gateway port!
_ORIG_SOCKET_CONNECT = socket.socket.connect
_ORIG_SOCKET_CONNECT_EX = socket.socket.connect_ex


def _check_Allowed_Sockaddr(address: Any) -> None:
    if isinstance(address, tuple) and len(address) >= 2:
        host, port = str(address[0]), int(address[1])
        if host in ALLOWED_HOSTS and port == GW_PORT:
            return
        raise RuntimeError(
            f"Blocked external socket connection in HotpotQA online runner: {host}:{port} "
            f"(only Gateway {GW_HOST}:{GW_PORT} is permitted)"
        )


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    _check_Allowed_Sockaddr(address)
    return _ORIG_SOCKET_CONNECT(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> int:
    _check_Allowed_Sockaddr(address)
    return _ORIG_SOCKET_CONNECT_EX(self, address)


socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]

sys.path.insert(0, str(RETRIEVER_DIR))
sys.path.insert(0, str(VIA_AGENTBENCH_DIR))

from offline_wiki_retriever import OfflineWikiDocstore, OfflineWikiIndex  # noqa: E402
from src.agents.LATS.configs.hotpotqa.prompt import (  # noqa: E402
    build_hotpotqa_cot_prompt,
    value_prompt_reasoning,
)


def _atomic_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    tmp.replace(path)


COT_CONCISE_HINT = (
    "\\nImportant: When using Finish[answer], output ONLY the concise entity name, number, date, "
    "or 'yes'/'no' that directly answers the question (never a full sentence).\\n"
)


class GatewayTelemetryClient:
    """Async streaming OpenAI client strictly bound to Layer-2 Gateway with full span capture."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._seq = 0
        self._model_id: str | None = None
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(REQ_TIMEOUT_S, connect=min(30.0, REQ_TIMEOUT_S)),
            trust_env=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    def _assert_gateway_url(self, url: str) -> None:
        parsed = urlsplit(url)
        eff_port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        if (
            parsed.scheme != GW_PARSED.scheme
            or (parsed.hostname or "") not in ALLOWED_HOSTS
            or eff_port != GW_PORT
        ):
            raise RuntimeError(f"Blocked unexpected external HTTP URL in HotpotQA online run: {url}")

    async def resolve_model_id(self) -> str:
        if self._model_id:
            return self._model_id
        url = f"{V1_ENDPOINT}/models"
        self._assert_gateway_url(url)
        try:
            resp = await self._client.get(url, headers=HEADERS)
            if resp.status_code == 200:
                body = resp.json()
                data = body.get("data") or []
                if data and isinstance(data[0], dict) and data[0].get("id"):
                    self._model_id = str(data[0]["id"])
                    return self._model_id
        except Exception:
            pass
        self._model_id = DEFAULT_MODEL
        return self._model_id

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 384,
        stop: list[str] | str | None = None,
        branch_idx: str | None = None,
    ) -> str:
        model_id = await self.resolve_model_id()
        self._seq += 1
        seq_no = self._seq
        client_req_id = f"{RUN_TASK_ID}-hp-{seq_no:04d}"
        url = f"{V1_ENDPOINT}/chat/completions"
        self._assert_gateway_url(url)

        req_headers = {
            **HEADERS,
            "X-Request-Id": client_req_id,
        }
        if branch_idx:
            req_headers["X-Branch-Idx"] = str(branch_idx)
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if stop is not None:
            payload["stop"] = stop

        start_ns = monotonic_ns()
        row: dict[str, Any] = {
            "seq": seq_no,
            "start_ns": start_ns,
            "role": HEADERS.get("X-Task-Role", "agent"),
            "client_request_id": client_req_id,
            "http_status": 0,
            "stream_error": False,
        }
        self.calls.append(row)

        content_parts: list[str] = []
        saw_done = False

        def _ingest_chunk(obj: dict[str, Any], at_ns: int) -> None:
            if obj.get("id"):
                row["request_id"] = str(obj["id"])
            usage = obj.get("usage")
            if isinstance(usage, dict):
                row["input_tokens"] = int(usage.get("prompt_tokens") or 0)
                row["output_tokens"] = int(usage.get("completion_tokens") or 0)
            choices = obj.get("choices") or []
            choice = choices[0] if choices else {}
            metrics = obj.get("metrics") or (choice.get("metrics") if isinstance(choice, dict) else None)
            if isinstance(metrics, dict):
                row["server_metrics"] = metrics
            if isinstance(choice, dict):
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content", "tool_calls")):
                        row.setdefault("first_token_ns", at_ns)
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        content_parts.append(piece)
                elif isinstance(choice.get("message"), dict):
                    msg_c = choice["message"].get("content")
                    if isinstance(msg_c, str) and msg_c:
                        row.setdefault("first_token_ns", at_ns)
                        content_parts.append(msg_c)

        try:
            async with self._client.stream("POST", url, headers=req_headers, json=payload) as resp:
                row["http_status"] = int(resp.status_code)
                ctype = resp.headers.get("content-type", "").lower()
                is_sse = "event-stream" in ctype
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    row["error_body"] = err_bytes.decode("utf-8", errors="replace")[:500]
                    raise RuntimeError(f"Gateway returned HTTP {resp.status_code}: {row['error_body']}")

                buf = b""
                async for chunk_bytes in resp.aiter_bytes():
                    buf += chunk_bytes
                    if is_sse:
                        while b"\\n" in buf:
                            line_bytes, buf = buf.split(b"\\n", 1)
                            stripped = line_bytes.strip()
                            if stripped.startswith(b"data:"):
                                data_part = stripped[5:].strip()
                                if data_part == b"[DONE]":
                                    saw_done = True
                                elif data_part:
                                    try:
                                        parsed = json.loads(data_part)
                                    except ValueError:
                                        parsed = None
                                    if isinstance(parsed, dict):
                                        _ingest_chunk(parsed, monotonic_ns())

                if is_sse and buf.strip():
                    for rem_line in buf.splitlines():
                        stripped = rem_line.strip()
                        if stripped.startswith(b"data:"):
                            data_part = stripped[5:].strip()
                            if data_part == b"[DONE]":
                                saw_done = True
                            elif data_part:
                                try:
                                    parsed = json.loads(data_part)
                                except ValueError:
                                    parsed = None
                                if isinstance(parsed, dict):
                                    _ingest_chunk(parsed, monotonic_ns())
                elif not is_sse and buf.strip():
                    parsed = json.loads(buf)
                    if isinstance(parsed, dict):
                        _ingest_chunk(parsed, monotonic_ns())
                        saw_done = True

                if is_sse and not saw_done:
                    row["stream_error"] = True
        except Exception as exc:
            if row["http_status"] == 200:
                row["stream_error"] = True
            row["exception"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            row["end_ns"] = monotonic_ns()

        return "".join(content_parts)

    async def aclose(self) -> None:
        await self._client.aclose()


_THOUGHT_RE = re.compile(r"^Thought(?:\\s*\\d+)?\\s*[:：]\\s*(.*)$", re.IGNORECASE)
_ACTION_RE = re.compile(r"^Action(?:\\s*\\d+)?\\s*[:：]?\\s*(.*)$", re.IGNORECASE)
_TOOL_FALLBACK_RE = re.compile(r"(search|lookup|finish|think)\\s*\\[([^\\]]+)\\]", re.IGNORECASE)


def _extract_thought_and_action(text: str) -> tuple[str, str | None]:
    clean = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    thought_line = ""
    action_line: str | None = None
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_t = _THOUGHT_RE.match(line)
        if m_t:
            thought_line = m_t.group(1).strip()
            continue
        m_a = _ACTION_RE.match(line)
        if m_a:
            cand = m_a.group(1).strip()
            m_inner = _TOOL_FALLBACK_RE.search(cand)
            action_line = f"{m_inner.group(1)}[{m_inner.group(2).strip()}]" if m_inner else cand
            break
    if action_line:
        return thought_line, action_line
    m_fb = _TOOL_FALLBACK_RE.search(clean)
    if m_fb:
        if not thought_line:
            thought_line = clean[: m_fb.start()].strip().splitlines()[-1] if clean[: m_fb.start()].strip() else ""
        return thought_line, f"{m_fb.group(1)}[{m_fb.group(2).strip()}]"
    return thought_line, None


def _parse_action_spec(action_line: str) -> tuple[str, str]:
    s = action_line.strip()
    if "[" in s and s.endswith("]"):
        act_type = s.split("[", 1)[0].strip().lower()
        act_arg = s.split("[", 1)[1][:-1].strip()
        return act_type or "unknown", act_arg
    return "unknown", s


def _unwrap_value_score(output: str) -> float:
    text = output or ""
    if "Thus" in text:
        text = text.split("Thus", 1)[1]
    m = re.search(r"\\b(10|[1-9])\\b", text)
    if m:
        return float(int(m.group(1))) / 10.0
    return 0.5


class MCTSNode:
    def __init__(
        self,
        question_header: str,
        parent: "MCTSNode | None" = None,
        thought: str = "",
        action: str = "",
        observation: str = "",
        env_state: dict[str, Any] | None = None,
    ) -> None:
        self.question_header = question_header
        self.parent = parent
        self.depth = 0 if parent is None else parent.depth + 1
        self.thought = thought
        self.action = action
        self.observation = observation
        self.env_state = env_state
        self.children: list["MCTSNode"] = []
        self.visits = 0
        self.value_sum = 0.0
        self.prior_value = 0.5
        self.consensus_count = 1
        self.is_terminal = False
        self.answer = ""

    @property
    def mean_value(self) -> float:
        return (self.value_sum / self.visits) if self.visits > 0 else self.prior_value

    def uct(self, exploration_c: float = 1.25) -> float:
        if self.visits == 0:
            return self.prior_value + exploration_c
        parent_visits = max(1, self.parent.visits if self.parent else 1)
        return self.mean_value + exploration_c * math.sqrt(math.log(parent_visits) / self.visits)

    def build_messages(self) -> list[dict[str, str]]:
        chain: list[MCTSNode] = []
        curr: MCTSNode | None = self
        while curr is not None and curr.depth > 0:
            chain.append(curr)
            curr = curr.parent
        chain.reverse()
        msgs: list[dict[str, str]] = [{"role": "user", "content": self.question_header}]
        for step_node in chain:
            asst_parts: list[str] = []
            if step_node.thought:
                asst_parts.append(f"Thought {step_node.depth}: {step_node.thought}")
            if step_node.action:
                asst_parts.append(f"Action {step_node.depth}: {step_node.action}")
            if asst_parts:
                msgs.append({"role": "assistant", "content": "\\n".join(asst_parts)})
            if step_node.observation and not step_node.is_terminal:
                msgs.append({"role": "user", "content": f"Observation {step_node.depth}: {step_node.observation}"})
        return msgs

    def format_for_evaluator(self) -> str:
        chain: list[MCTSNode] = []
        curr: MCTSNode | None = self
        while curr is not None and curr.depth > 0:
            chain.append(curr)
            curr = curr.parent
        chain.reverse()
        lines = [self.question_header]
        for step_node in chain:
            if step_node.thought:
                lines.append(f"Thought {step_node.depth}: {step_node.thought}")
            if step_node.action:
                lines.append(f"Action {step_node.depth}: {step_node.action}")
            if step_node.observation and not step_node.is_terminal:
                lines.append(f"Observation {step_node.depth}: {step_node.observation}")
        lines.append("This trajectory is ")
        return "\\n".join(lines)


def _execute_wiki_step(
    wiki_index: OfflineWikiIndex,
    parent_env_state: dict[str, Any] | None,
    action_line: str,
) -> tuple[str, bool, str, dict[str, Any], dict[str, Any]]:
    docstore = OfflineWikiDocstore(wiki_index)
    docstore.restore_state(parent_env_state)
    act_type, act_arg = _parse_action_spec(action_line)

    t_start = monotonic_ns()
    status = "ok"
    done = False
    answer = ""
    try:
        if act_type == "search":
            obs = docstore.search(act_arg)
        elif act_type == "lookup":
            obs = docstore.lookup(act_arg)
        elif act_type == "finish":
            answer = act_arg.strip()
            done = True
            obs = f"Answer[{answer}]"
        elif act_type == "think":
            obs = "OK."
        else:
            status = "error"
            obs = f"Invalid action: {action_line}. Valid actions: Search[entity], Lookup[keyword], Finish[answer]."
    except Exception as exc:
        status = "error"
        obs = f"Tool error: {exc}"
    t_end = monotonic_ns()

    tool_span = {
        "name": act_type if act_type in ("search", "lookup", "finish", "think") else "invalid_action",
        "role": "agent",
        "blocking": True,
        "dispatched": True,
        "status": status,
        "start_ns": t_start,
        "end_ns": t_end,
    }
    return obs, done, answer, docstore.clone_state(), tool_span


def _select_promising_leaf(root: MCTSNode, max_depth: int) -> MCTSNode | None:
    def _collect_expandable(node: MCTSNode) -> list[MCTSNode]:
        if node.is_terminal or node.depth >= max_depth:
            return []
        if not node.children:
            return [node]
        out: list[MCTSNode] = []
        for ch in node.children:
            out.extend(_collect_expandable(ch))
        return out

    # Standard UCT descent from root over subtrees that still contain expandable leaves
    curr = root
    while curr.children:
        viable = [ch for ch in curr.children if _collect_expandable(ch)]
        if not viable:
            return None
        curr = max(viable, key=lambda ch: ch.uct())
    if curr.is_terminal or curr.depth >= max_depth:
        return None
    return curr


def _collect_all(node: MCTSNode) -> list[MCTSNode]:
    out = [node]
    for ch in node.children:
        out.extend(_collect_all(ch))
    return out


def _backpropagate(node: MCTSNode, score: float) -> None:
    curr: MCTSNode | None = node
    while curr is not None:
        curr.visits += 1
        curr.value_sum += score
        curr = curr.parent


async def _run_oracle_free_lats(
    gw: GatewayTelemetryClient,
    wiki_index: OfflineWikiIndex,
    question: str,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    iterations = max(1, int(LATS_CFG.get("iterations", 5)))
    n_samples = max(1, int(LATS_CFG.get("n_generate_sample", 3)))
    max_depth = max(2, int(LATS_CFG.get("max_depth", 5)))
    sample_temp = float(LATS_CFG.get("sampling_temperature", 0.7))
    fewshot = max(1, int(LATS_CFG.get("fewshot", 2)))
    early_stop_val = float(LATS_CFG.get("early_stop_value", 0.90))

    cot_sys_prompt = build_hotpotqa_cot_prompt(fewshot).format(input="") + COT_CONCISE_HINT
    val_sys_prompt = value_prompt_reasoning.format(s="", input="")

    init_ds = OfflineWikiDocstore(wiki_index)
    root = MCTSNode(question_header=f"Question: {question}", env_state=init_ds.clone_state())
    tool_spans: list[dict[str, Any]] = []
    last_raw_reply = ""
    iterations_run = 0

    await gw.resolve_model_id()

    for _ in range(iterations):
        leaf = _select_promising_leaf(root, max_depth=max_depth)
        if leaf is None:
            break
        iterations_run += 1

        prompt_msgs = [{"role": "system", "content": cot_sys_prompt}, *leaf.build_messages()]
        # Branch 0 uses low temperature (0.15) for greedy anchor; branches 1..K-1 use sampling_temperature for diversity
        coros = [
            gw.chat_stream(
                prompt_msgs,
                temperature=(0.15 if b_idx == 0 else sample_temp),
                max_tokens=320,
                stop=["Observation", "\\nObservation"],
                branch_idx=f"iter{iterations_run}_exp_{b_idx}",
            )
            for b_idx in range(n_samples)
        ]
        raw_samples = await asyncio.gather(*coros)
        for rs in raw_samples:
            if rs.strip():
                last_raw_reply = rs.strip()

        # Deduplicate normalized actions while counting branch consensus
        grouped_candidates: dict[str, tuple[str, str, int]] = {}
        for sample_txt in raw_samples:
            thought, action = _extract_thought_and_action(sample_txt)
            if not action:
                continue
            act_type, act_arg = _parse_action_spec(action)
            norm_key = f"{act_type}[{act_arg.lower().strip()}]"
            canonical_action = f"{act_type.capitalize()}[{act_arg}]" if act_type in ("search", "lookup", "finish", "think") else action
            if norm_key in grouped_candidates:
                prev_t, prev_a, prev_cnt = grouped_candidates[norm_key]
                grouped_candidates[norm_key] = (prev_t or thought, prev_a, prev_cnt + 1)
            else:
                grouped_candidates[norm_key] = (thought, canonical_action, 1)

        if not grouped_candidates:
            # No parsable ReAct/LATS action emitted (e.g. generic mock backend or malformed output) -> stop cleanly
            break

        cand_list = list(grouped_candidates.values())
        step_tasks = [
            asyncio.to_thread(_execute_wiki_step, wiki_index, leaf.env_state, c_action)
            for _, c_action, _ in cand_list
        ]
        step_results = await asyncio.gather(*step_tasks)

        new_children: list[MCTSNode] = []
        for (c_thought, c_action, c_cnt), (obs, done, ans, next_env, t_span) in zip(cand_list, step_results):
            tool_spans.append(t_span)
            child = MCTSNode(
                question_header=root.question_header,
                parent=leaf,
                thought=c_thought,
                action=c_action,
                observation=obs,
                env_state=next_env,
            )
            child.consensus_count = c_cnt
            child.is_terminal = done
            child.answer = ans
            leaf.children.append(child)
            new_children.append(child)

        # Parallel LLM self-evaluation across newly expanded branches (oracle-free!)
        eval_coros = [
            gw.chat_stream(
                [
                    {"role": "system", "content": val_sys_prompt},
                    {"role": "user", "content": ch.format_for_evaluator()},
                ],
                temperature=0.0,
                max_tokens=160,
                stop=None,
                branch_idx=f"iter{iterations_run}_eval_{c_idx}",
            )
            for c_idx, ch in enumerate(new_children)
        ]
        eval_outputs = await asyncio.gather(*eval_coros)

        best_new_score = 0.0
        confident_terminal: MCTSNode | None = None
        for ch, ev_text in zip(new_children, eval_outputs):
            raw_val = _unwrap_value_score(ev_text)
            consensus_bonus = min(0.10, 0.04 * (ch.consensus_count - 1))
            score = min(1.0, raw_val + consensus_bonus)
            ch.prior_value = score
            _backpropagate(ch, score)
            if score > best_new_score:
                best_new_score = score
            if ch.is_terminal and ch.answer and score >= early_stop_val:
                if confident_terminal is None or score > confident_terminal.prior_value:
                    confident_terminal = ch

        if confident_terminal is not None:
            return (
                confident_terminal.answer,
                tool_spans,
                {
                    "agent_mode": "lats",
                    "iterations_run": iterations_run,
                    "tree_nodes": len(_collect_all(root)),
                    "early_stopped": True,
                    "selected_value": round(confident_terminal.prior_value, 4),
                },
            )

    all_nodes = _collect_all(root)
    terminal_answers = [n for n in all_nodes if n.is_terminal and n.answer]
    if terminal_answers:
        best_term = max(
            terminal_answers,
            key=lambda n: (n.prior_value, n.consensus_count, -n.depth),
        )
        return (
            best_term.answer,
            tool_spans,
            {
                "agent_mode": "lats",
                "iterations_run": iterations_run,
                "tree_nodes": len(all_nodes),
                "early_stopped": False,
                "selected_value": round(best_term.prior_value, 4),
            },
        )

    # Fallback synthesis if tree budget expired without emitting Finish[answer]
    non_root = [n for n in all_nodes if n.depth > 0]
    if non_root:
        best_partial = max(non_root, key=lambda n: (n.mean_value, n.depth))
        synth_sys = (
            "You are finalizing a multi-hop Wikipedia question answering task using the observations "
            "already gathered. Do NOT call Search or Lookup. Write at most one short sentence of reasoning, "
            "then on the final line output Finish[<answer>] where <answer> is ONLY the concise entity name, "
            "year, number, or 'yes'/'no'."
        )
        synth_msgs = [
            {"role": "system", "content": synth_sys},
            *best_partial.build_messages(),
            {
                "role": "user",
                "content": (
                    "Search budget reached. Based on the observations above, output your final concise "
                    "answer now on the last line as: Finish[<answer>]"
                ),
            },
        ]
        synth_reply = await gw.chat_stream(
            synth_msgs, temperature=0.0, max_tokens=256, stop=["\\nObservation"], branch_idx="final"
        )
        _, synth_action = _extract_thought_and_action(synth_reply)
        if synth_action:
            act_t, act_a = _parse_action_spec(synth_action)
            if act_t == "finish" and act_a:
                return (
                    act_a,
                    tool_spans,
                    {
                        "agent_mode": "lats",
                        "iterations_run": iterations_run,
                        "tree_nodes": len(all_nodes),
                        "synthesized_finish": True,
                    },
                )
        if synth_reply.strip():
            last_raw_reply = synth_reply.strip()

    return (
        last_raw_reply,
        tool_spans,
        {
            "agent_mode": "lats",
            "iterations_run": iterations_run,
            "tree_nodes": len(all_nodes),
            "fallback_raw": True,
        },
    )


async def _run_react(
    gw: GatewayTelemetryClient,
    wiki_index: OfflineWikiIndex,
    question: str,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    max_steps = max(2, int(LATS_CFG.get("max_depth", 6)))
    fewshot = max(1, int(LATS_CFG.get("fewshot", 2)))
    cot_sys_prompt = build_hotpotqa_cot_prompt(fewshot).format(input="") + COT_CONCISE_HINT

    init_ds = OfflineWikiDocstore(wiki_index)
    curr = MCTSNode(question_header=f"Question: {question}", env_state=init_ds.clone_state())
    tool_spans: list[dict[str, Any]] = []
    last_raw = ""

    for step_idx in range(1, max_steps + 1):
        msgs = [{"role": "system", "content": cot_sys_prompt}, *curr.build_messages()]
        reply = await gw.chat_stream(
            msgs,
            temperature=0.0,
            max_tokens=320,
            stop=["Observation", "\\nObservation"],
            branch_idx=f"react_{step_idx}",
        )
        if reply.strip():
            last_raw = reply.strip()
        thought, action = _extract_thought_and_action(reply)
        if not action:
            break
        obs, done, ans, next_env, t_span = await asyncio.to_thread(
            _execute_wiki_step, wiki_index, curr.env_state, action
        )
        tool_spans.append(t_span)
        curr = MCTSNode(
            question_header=curr.question_header,
            parent=curr,
            thought=thought,
            action=action,
            observation=obs,
            env_state=next_env,
        )
        curr.is_terminal = done
        curr.answer = ans
        if done and ans:
            return ans, tool_spans, {"agent_mode": "react", "steps": step_idx}

    return last_raw, tool_spans, {"agent_mode": "react", "steps": curr.depth, "fallback_raw": True}


async def _amain() -> None:
    agent_start_ns = monotonic_ns()
    wiki_index = OfflineWikiIndex(SQLITE_PATH)
    gw = GatewayTelemetryClient()
    question = str(TASK_INPUT["question"])
    prediction = ""
    tools: list[dict[str, Any]] = []
    run_meta: dict[str, Any] = {"agent_mode": AGENT_MODE}
    run_err: str | None = None
    try:
        if AGENT_MODE == "react":
            prediction, tools, run_meta = await _run_react(gw, wiki_index, question)
        else:
            prediction, tools, run_meta = await _run_oracle_free_lats(gw, wiki_index, question)
    except Exception as exc:
        run_err = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        agent_end_ns = monotonic_ns()
        await gw.aclose()
        _atomic_write(
            HP_ROOT / "online-output.json",
            {
                "prediction": prediction,
                "agent_start_ns": agent_start_ns,
                "agent_end_ns": agent_end_ns,
                "requests": gw.calls,
                "tools": tools,
                "metadata": run_meta,
                "error": run_err,
            },
        )


if __name__ == "__main__":
    asyncio.run(_amain())
'''


class HotpotQAPlugin(BenchmarkPlugin):
    """Layer 1 3-stage offline-retrieval adapter for VIA HotPotQA (`hotpotqa`)."""

    family = "hotpotqa"

    def __init__(
        self,
        *,
        default_agent_mode: str = "lats",
        lats_iterations: int = 5,
        lats_n_samples: int = 3,
        lats_max_depth: int = 5,
        dataset_path: Path = HOTPOT_DATASET_PATH,
        sqlite_path: Path = HOTPOT_SQLITE_PATH,
    ) -> None:
        if default_agent_mode not in VALID_AGENT_MODES:
            raise ValueError(f"Unsupported default_agent_mode: {default_agent_mode!r}")
        self.default_agent_mode = default_agent_mode
        self.lats_iterations = lats_iterations
        self.lats_n_samples = lats_n_samples
        self.lats_max_depth = lats_max_depth
        self.dataset_path = Path(dataset_path)
        self.sqlite_path = Path(sqlite_path)

    def prepare(self, case_id: str, workdir: Path) -> dict[str, Any]:
        if not HOTPOT_PYTHON.is_file():
            raise FileNotFoundError(f"HotpotQA Python environment not found: {HOTPOT_PYTHON}")
        if not self.sqlite_path.is_file():
            raise FileNotFoundError(f"Offline HotPotQA Wikipedia SQLite DB not found: {self.sqlite_path}")
        if not (HOTPOT_OFFLINE_WIKI_DIR / "offline_wiki_retriever.py").is_file():
            raise FileNotFoundError(
                f"Offline Wikipedia retriever module missing: {HOTPOT_OFFLINE_WIKI_DIR / 'offline_wiki_retriever.py'}"
            )

        agent_mode, raw_id = _parse_case_spec(case_id, default_mode=self.default_agent_mode)
        index = _load_hotpot_index(self.dataset_path)
        matched = index.get(raw_id)
        if matched is None:
            raise ValueError(f"HotpotQA case_id {case_id!r} (_id={raw_id!r}) not found in {self.dataset_path}")

        workdir = Path(workdir).resolve()
        hp_root = workdir / "hotpotqa"
        if (hp_root / "online-output.json").exists():
            raise FileExistsError(f"HotpotQA workdir already contains execution state: {hp_root}")
        hp_root.mkdir(parents=True, exist_ok=True)

        # Anti-Oracle & Anti-Leak Boundary: stage ONLY question + mode for Stage 2 subprocess!
        atomic_write_json(
            hp_root / "task-input.json",
            {
                "question": str(matched["question"]),
                "question_type": str(matched.get("type") or ""),
                "level": str(matched.get("level") or ""),
                "agent_mode": agent_mode,
            },
        )

        meta = {
            "benchmark": self.family,
            "case_id": case_id,
            "raw_case_id": raw_id,
            "agent_mode": agent_mode,
            "question_type": str(matched.get("type") or ""),
            "level": str(matched.get("level") or ""),
            "hp_root": str(hp_root),
            "sqlite_path": str(self.sqlite_path),
            "dataset_path": str(self.dataset_path),
            "python": str(HOTPOT_PYTHON),
        }
        atomic_write_json(workdir / "prepare-meta.json", meta)
        return meta

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for proxy_var in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env.pop(proxy_var, None)
        env.update(
            {
                "OPENAI_API_KEY": "local-only",
                "NO_PROXY": "*",
                "no_proxy": "*",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
            }
        )
        return env

    def run_online(
        self,
        run_task_id: str,
        case_id: str,
        priority: str,
        workdir: Path,
        gateway_url: str,
        timeout_s: float = 1800.0,
    ) -> OnlineRunResult:
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"Invalid priority {priority!r}; expected one of {VALID_PRIORITIES}")
        if not run_task_id or not run_task_id.strip():
            raise ValueError("run_task_id must be non-empty")

        workdir = Path(workdir).resolve()
        hp_root = workdir / "hotpotqa"
        if not (workdir / "prepare-meta.json").is_file() or not (hp_root / "task-input.json").is_file():
            raise RuntimeError(f"HotpotQA workdir is not prepared (missing task-input.json): {workdir}")

        agent_mode, _ = _parse_case_spec(case_id, default_mode=self.default_agent_mode)
        gateway_base = _normalize_gateway_base(gateway_url)
        v1_endpoint = f"{gateway_base}/v1"

        runner_script = hp_root / "_online_runner.py"
        runner_cfg = hp_root / "_online_config.json"
        runner_script.write_text(_HOTPOT_ONLINE_RUNNER, encoding="utf-8")

        # Notice: `case_id` and `solo_agent_s` are intentionally excluded from `_online_config.json`!
        atomic_write_json(
            runner_cfg,
            {
                "hp_root": str(hp_root),
                "gateway_base": gateway_base,
                "v1_endpoint": v1_endpoint,
                "run_task_id": run_task_id,
                "agent_mode": agent_mode,
                "default_model": get_active_model_id(),
                "sqlite_path": str(self.sqlite_path),
                "retriever_dir": str(HOTPOT_OFFLINE_WIKI_DIR),
                "via_agentbench_dir": str(VIA_AGENTBENCH_DIR),
                "request_timeout_s": min(max(2.0, float(timeout_s)), 300.0),
                "lats_config": {
                    "iterations": self.lats_iterations,
                    "n_generate_sample": self.lats_n_samples,
                    "max_depth": self.lats_max_depth,
                    "sampling_temperature": 0.7,
                    "fewshot": 2,
                    "early_stop_value": 0.90,
                },
                "headers": {
                    HDR_TASK_ID: run_task_id,
                    HDR_TASK_PRIORITY: priority,
                    HDR_TASK_ROLE: "agent",
                },
            },
        )

        online_start_ns = time.monotonic_ns()
        status = "completed"
        error_msg: str | None = None
        log_path = hp_root / "online.log"

        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [str(HOTPOT_PYTHON), "-u", str(runner_script), str(runner_cfg)],
                cwd=hp_root,
                env=self._build_env(),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                proc.wait()
                status = "timeout"
                error_msg = f"HotpotQA online run timed out after {timeout_s}s"
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                proc.wait()
                raise
            else:
                if rc != 0:
                    status = "error"
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                    error_msg = f"HotpotQA online runner exited with code {rc}: {tail.strip()}"

        out_path = hp_root / "online-output.json"
        out_data = (
            json.loads(out_path.read_text(encoding="utf-8"))
            if out_path.is_file()
            else {"requests": [], "tools": [], "metadata": {}}
        )

        raw_calls = sorted(
            list(out_data.get("requests") or []),
            key=lambda r: (int(r.get("start_ns") or online_start_ns), int(r.get("seq") or 0)),
        )
        requests_spans: list[RequestSpan] = []
        for idx, call in enumerate(raw_calls, start=1):
            c_start = int(call.get("start_ns") or online_start_ns)
            c_end = int(call.get("end_ns") or max(c_start, time.monotonic_ns()))
            http_status = int(call.get("http_status") or 0)
            req_status = "completed" if (http_status == 200 and not call.get("stream_error")) else "error"
            if req_status != "completed" and status == "completed":
                status = "error"
                if call.get("stream_error"):
                    error_msg = f"HotpotQA HTTP call {idx} failed mid-stream after status {http_status}"
                else:
                    error_msg = f"HotpotQA HTTP call {idx} returned status {http_status}"
            rid = str(call.get("request_id") or call.get("client_request_id") or f"{run_task_id}-req-{idx}")
            ft_ns = call.get("first_token_ns")
            if ft_ns is not None:
                ft_ns = max(c_start, min(int(ft_ns), c_end))
            requests_spans.append(
                RequestSpan(
                    request_id=rid,
                    role="agent",
                    turn=idx,
                    start_ns=c_start,
                    end_ns=c_end,
                    input_tokens=int(call.get("input_tokens") or 0),
                    output_tokens=int(call.get("output_tokens") or 0),
                    first_token_ns=ft_ns,
                    server_metrics=dict(call.get("server_metrics") or {}),
                    status=req_status,
                )
            )

        raw_tools = sorted(
            list(out_data.get("tools") or []),
            key=lambda t: int(t.get("start_ns") or online_start_ns),
        )
        tool_spans: list[ToolSpan] = []
        for raw_t in raw_tools:
            t_start = int(raw_t["start_ns"])
            t_end_raw = raw_t.get("end_ns")
            t_end = int(t_end_raw) if t_end_raw is not None else None
            tool_spans.append(
                ToolSpan(
                    name=str(raw_t.get("name") or "wiki_tool"),
                    role="agent",
                    start_ns=t_start,
                    end_ns=t_end,
                    blocking=bool(raw_t.get("blocking", True)),
                    status=str(raw_t.get("status") or "ok"),
                    dispatched=bool(raw_t.get("dispatched", True)),
                )
            )

        if status == "completed" and not requests_spans:
            status = "error"
            error_msg = "HotpotQA online run completed with zero observed HTTP requests"

        online_end_ns = time.monotonic_ns()
        raw_agent_start = out_data.get("agent_start_ns")
        raw_agent_end = out_data.get("agent_end_ns")

        if raw_agent_start is not None:
            agent_start_ns = max(online_start_ns, int(raw_agent_start))
        elif requests_spans:
            agent_start_ns = max(online_start_ns, min(sp.start_ns for sp in requests_spans))
        else:
            agent_start_ns = online_start_ns

        if raw_agent_end is not None:
            agent_end_ns = min(online_end_ns, max(agent_start_ns, int(raw_agent_end)))
        elif requests_spans:
            agent_end_ns = min(online_end_ns, max(agent_start_ns, max(sp.end_ns for sp in requests_spans)))
        else:
            agent_end_ns = online_end_ns

        for sp in requests_spans:
            sp.start_ns = max(online_start_ns, sp.start_ns)
            sp.end_ns = min(online_end_ns, max(sp.start_ns, sp.end_ns))
            agent_start_ns = min(agent_start_ns, sp.start_ns)
            agent_end_ns = max(agent_end_ns, sp.end_ns)
            if sp.first_token_ns is not None:
                sp.first_token_ns = max(sp.start_ns, min(sp.first_token_ns, sp.end_ns))

        for tsp in tool_spans:
            tsp.start_ns = max(online_start_ns, tsp.start_ns)
            if tsp.end_ns is not None:
                tsp.end_ns = min(online_end_ns, max(tsp.start_ns, tsp.end_ns))
                agent_end_ns = max(agent_end_ns, tsp.end_ns)
            agent_start_ns = min(agent_start_ns, tsp.start_ns)

        agent_start_ns = max(online_start_ns, agent_start_ns)
        agent_end_ns = min(online_end_ns, max(agent_start_ns, agent_end_ns))

        online_res = OnlineRunResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            priority=priority,
            status=status,
            online_start_ns=online_start_ns,
            agent_start_ns=agent_start_ns,
            agent_end_ns=agent_end_ns,
            online_end_ns=online_end_ns,
            requests=requests_spans,
            tools=tool_spans,
            events=[],
            tools_complete=all(t.end_ns is not None for t in tool_spans),
            error=error_msg,
            metadata={
                **(out_data.get("metadata") or {}),
                "hp_root": str(hp_root),
            },
        )
        atomic_write_json(workdir / "online-result.json", online_res.to_dict())
        return online_res

    def grade(self, run_task_id: str, case_id: str, workdir: Path) -> GradeResult:
        workdir = Path(workdir).resolve()
        hp_root = workdir / "hotpotqa"
        grade_start_ns = time.monotonic_ns()

        online_path = workdir / "online-result.json"
        out_path = hp_root / "online-output.json"
        online_data = (
            json.loads(online_path.read_text(encoding="utf-8")) if online_path.is_file() else {}
        )
        if online_data.get("status") != "completed" or not out_path.is_file():
            grade_end_ns = time.monotonic_ns()
            res = GradeResult(
                run_task_id=run_task_id,
                benchmark=self.family,
                case_id=case_id,
                grade_status="ungraded",
                score=None,
                passed=False,
                grade_start_ns=grade_start_ns,
                grade_end_ns=grade_end_ns,
                details={"online_status": online_data.get("status")},
                error=online_data.get("error") or "Missing completed HotpotQA online output",
            )
            atomic_write_json(workdir / "grade-result.json", res.to_dict())
            return res

        try:
            agent_mode, raw_id = _parse_case_spec(case_id, default_mode=self.default_agent_mode)
            entry = _load_hotpot_index(self.dataset_path).get(raw_id)
            if entry is None:
                raise KeyError(f"HotpotQA case_id {case_id!r} not found in {self.dataset_path}")

            out_data = json.loads(out_path.read_text(encoding="utf-8"))
            prediction = str(out_data.get("prediction") or "").strip()
            gt_answer = str(entry["answer"]).strip()

            em = int(normalize_hotpot_answer(prediction) == normalize_hotpot_answer(gt_answer))
            f1, precision, recall = compute_hotpot_f1(prediction, gt_answer)
            passed = bool(em == 1)
            score = float(em)
            grade_status = "graded"
            err: str | None = None
            details: dict[str, Any] = {
                "agent_mode": agent_mode,
                "em": em,
                "f1": round(f1, 6),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "prediction": prediction,
                "ground_truth": gt_answer,
                "question_type": entry.get("type"),
                "level": entry.get("level"),
            }
        except Exception as exc:
            score = None
            passed = False
            grade_status = "error"
            err = f"{type(exc).__name__}: {exc}"
            details = {}

        grade_end_ns = time.monotonic_ns()
        res = GradeResult(
            run_task_id=run_task_id,
            benchmark=self.family,
            case_id=case_id,
            grade_status=grade_status,
            score=score,
            passed=passed,
            grade_start_ns=grade_start_ns,
            grade_end_ns=grade_end_ns,
            details=details,
            error=err,
        )
        atomic_write_json(workdir / "grade-result.json", res.to_dict())
        return res

    def cleanup(self, case_id: str, workdir: Path) -> dict[str, Any]:
        return {"cleaned": True, "family": self.family, "case_id": case_id}


__all__ = [
    "HOTPOT_DATASET_PATH",
    "HOTPOT_OFFLINE_WIKI_DIR",
    "HOTPOT_SQLITE_PATH",
    "VIA_AGENTBENCH_DIR",
    "HotpotQAPlugin",
    "compute_hotpot_f1",
    "list_hotpotqa_inventory",
    "normalize_hotpot_answer",
]
