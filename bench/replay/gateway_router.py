"""Gateway Replay Router & TAC Plane UUID Oracle extractor for live-tool replay mode."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any

ROUTER_SCHEMA_VERSION = "gateway_replay_router_v1"
ROUTER_STATS_SCHEMA_VERSION = "gateway_replay_router_stats_v1"
TAC_PLANE_ORACLE_SCHEMA_VERSION = "tac_plane_uuid_oracle_v1"

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+([45]\d\d)\b")
_SOTOPIA_PREAMBLE_SPLIT_RE = re.compile(r"\n(?:Conversation Starts:|Turn #\d+)")

_PLANE_REST_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "plane_request",
        "plane_list_projects",
        "plane_list_project_records",
        "plane_list_cycle_issues",
        "plane_add_project_members",
        "plane_list_workspace_members",
        "plane_read_workspace_analytics",
    }
)

_STRATEGY_NAMES: tuple[str, ...] = (
    "exact_branch_hash_temp",
    "exact_branch_hash",
    "exact_hash_temp",
    "exact_hash",
    "system_serial",
    "role_serial",
    "unmatched_extra",
)


def normalize_temperature(val: Any) -> float | None:
    """Normalize an optional temperature value to a 4-decimal finite float or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return round(fval, 4)


def canonicalize_messages_for_hash(messages: list[dict[str, Any]] | Any) -> str:
    """Canonicalize chat messages to deterministic JSON, stripping volatile tool call IDs.

    Removes:
      - ``tool_call_id`` from ``role == "tool"`` messages
      - ``id`` from each element of ``tool_calls`` in ``role == "assistant"`` messages

    Does not mutate the caller's ``messages`` object.
    """
    if not isinstance(messages, list):
        target: Any = [] if messages is None else messages
        return json.dumps(target, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    normalized: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict):
            normalized.append(msg)
            continue
        nm = dict(msg)
        role = nm.get("role")
        if role == "tool":
            nm.pop("tool_call_id", None)
        elif role == "assistant":
            for opt_null_k in (
                "refusal",
                "audio",
                "function_call",
                "annotations",
                "reasoning",
                "reasoning_content",
            ):
                if opt_null_k in nm and nm[opt_null_k] is None:
                    nm.pop(opt_null_k, None)
            if "tool_calls" in nm:
                tcs = nm.get("tool_calls")
                if tcs is None or (isinstance(tcs, list) and not tcs):
                    nm.pop("tool_calls", None)
                elif isinstance(tcs, list):
                    if nm.get("content") is None:
                        nm["content"] = ""
                    cleaned_tcs: list[Any] = []
                    for tc in tcs:
                        if isinstance(tc, dict):
                            ntc = {
                                k: v
                                for k, v in tc.items()
                                if k not in ("id", "index") and v is not None
                            }
                            fn = ntc.get("function")
                            if isinstance(fn, dict):
                                nfn = {fk: fv for fk, fv in fn.items() if fv is not None}
                                raw_args = nfn.get("arguments")
                                if isinstance(raw_args, str):
                                    try:
                                        nfn["arguments"] = json.dumps(
                                            json.loads(raw_args),
                                            sort_keys=True,
                                            separators=(",", ":"),
                                            ensure_ascii=False,
                                        )
                                    except Exception:
                                        pass
                                ntc["function"] = nfn
                            cleaned_tcs.append(ntc)
                        else:
                            cleaned_tcs.append(tc)
                    nm["tool_calls"] = cleaned_tcs
        normalized.append(nm)

    return json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_messages_sha256(messages: Any) -> str:
    """Compute deterministic SHA-256 hex digest of canonicalized chat messages."""
    canonical = canonicalize_messages_for_hash(messages)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_system_sha256(messages: Any) -> str:
    """Hash all ``role == "system"`` message contents concatenated cleanly.

    Returns ``""`` when no system prompt is present. For single-message Sotopia NPC
    prompts (which omit ``role == "system"`` and embed persona/context before
    ``Conversation Starts:`` or ``Turn #<n>``), hashes that static persona preamble so
    concurrent TAC colleagues sharing ``role == "user_simulator"`` stay disambiguated.
    """
    if not isinstance(messages, list):
        return ""

    sys_parts: list[Any] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "system":
            content = msg.get("content")
            if content is None:
                continue
            if isinstance(content, str) and not content:
                continue
            sys_parts.append(content)

    if sys_parts:
        canonical = json.dumps(sys_parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # Fallback for TAC Sotopia NPC prompts that embed persona/scenario in the first user message
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "user":
        c0 = messages[0].get("content")
        if isinstance(c0, str) and "Here is the context of this interaction:" in c0:
            m_split = _SOTOPIA_PREAMBLE_SPLIT_RE.search(c0)
            if m_split is not None:
                preamble = c0[: m_split.start()].strip()
                if preamble:
                    canonical = json.dumps(
                        ["__sotopia_preamble__", preamble],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return ""


def _extract_uuids_from_json(obj: Any, prefix: str = "") -> list[dict[str, str]]:
    """Recursively extract UUID strings from a parsed JSON value, preserving key paths."""
    found: list[dict[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{prefix}.{k}" if prefix else str(k)
            found.extend(_extract_uuids_from_json(v, child_path))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            child_path = f"{prefix}[{i}]"
            found.extend(_extract_uuids_from_json(item, child_path))
    elif isinstance(obj, str):
        for match in UUID_RE.findall(obj):
            found.append({"path": prefix or "$", "uuid": match})
    return found


def _dedup_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _coerce_tool_content_to_str(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif isinstance(block, str):
                text_parts.append(block)
        if text_parts:
            return "\n".join(text_parts)
    try:
        return json.dumps(content, ensure_ascii=False)
    except Exception:
        return str(content)


def _pair_tool_calls_with_responses(
    tool_calls: list[Any],
    tool_run: list[tuple[int, dict[str, Any]]],
) -> list[tuple[int, dict[str, Any]] | None]:
    """Pair each assistant tool_call with its matching contiguous role=='tool' message."""
    by_id: dict[str, tuple[int, dict[str, Any]]] = {}
    for mj, tm in tool_run:
        tc_id = tm.get("tool_call_id")
        if isinstance(tc_id, str) and tc_id and tc_id not in by_id:
            by_id[tc_id] = (mj, tm)

    paired: list[tuple[int, dict[str, Any]] | None] = [None] * len(tool_calls)
    used_msg_indices: set[int] = set()

    # Pass 1: exact tool_call_id match
    for tci, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            continue
        tc_id = tc.get("id")
        if isinstance(tc_id, str) and tc_id in by_id:
            mj, tm = by_id[tc_id]
            paired[tci] = (mj, tm)
            used_msg_indices.add(mj)

    # Pass 2: positional fallback for any tool calls without matching IDs
    remaining = [(mj, tm) for mj, tm in tool_run if mj not in used_msg_indices]
    rem_iter = iter(remaining)
    for tci in range(len(tool_calls)):
        if paired[tci] is None:
            nxt = next(rem_iter, None)
            if nxt is not None:
                paired[tci] = nxt

    return paired


def _infer_plane_method_path(tool_name: str, args_parsed: Any) -> tuple[str, str]:
    args = args_parsed if isinstance(args_parsed, dict) else {}
    method = str(args.get("method") or "").strip().upper()
    path = str(args.get("path") or "").strip()
    if tool_name == "plane_request":
        return method, path
    if tool_name == "plane_list_projects":
        return method or "GET", path or "projects"
    if tool_name == "plane_list_project_records":
        pid = str(args.get("project_id") or "00000000-0000-0000-0000-000000000000")
        res = str(args.get("resource") or "issues")
        return method or "GET", path or f"projects/{pid}/{res}"
    if tool_name == "plane_list_cycle_issues":
        pid = str(args.get("project_id") or "00000000-0000-0000-0000-000000000000")
        cid = str(args.get("cycle_id") or "00000000-0000-0000-0000-000000000000")
        return method or "GET", path or f"projects/{pid}/cycles/{cid}/cycle-issues"
    if tool_name == "plane_add_project_members":
        pid = str(args.get("project_id") or "00000000-0000-0000-0000-000000000000")
        return method or "POST", path or f"projects/{pid}/members"
    if tool_name == "plane_list_workspace_members":
        return method or "GET", path or "members"
    if tool_name == "plane_read_workspace_analytics":
        return method or "GET", path or "default-analytics"
    return method, path


def extract_plane_tool_oracle(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract recorded Plane REST tool calls and their response UUIDs across turns.

    Scans ``turns[i]["raw_body"]`` JSON ``messages`` across all turns, deduplicating by
    ``(assistant_msg_index, tool_call_index, tool_name, canonical_arguments)`` so
    multi-turn prefix histories yield each unique Plane REST call once in chronological
    order. Compatible with ``PlaneReplayUuidRewriter`` in TAC worker bundles.
    """
    entries: list[dict[str, Any]] = []
    seen_key_to_pos: dict[tuple[int, int, str, str], int] = {}

    for turn in turns:
        if not isinstance(turn, dict):
            continue
        raw_body = turn.get("raw_body")
        if isinstance(raw_body, str):
            try:
                body = json.loads(raw_body)
            except Exception:
                continue
        elif isinstance(raw_body, dict):
            body = raw_body
        else:
            continue
        if not isinstance(body, dict):
            continue
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            continue

        for mi, msg in enumerate(msgs):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tcs = msg.get("tool_calls")
            if not isinstance(tcs, list) or not tcs:
                continue

            has_plane = any(
                isinstance(tc, dict)
                and isinstance(tc.get("function"), dict)
                and tc["function"].get("name") in _PLANE_REST_TOOL_NAMES
                for tc in tcs
            )
            if not has_plane:
                continue

            tool_run: list[tuple[int, dict[str, Any]]] = []
            mj = mi + 1
            while mj < len(msgs) and isinstance(msgs[mj], dict) and msgs[mj].get("role") == "tool":
                tool_run.append((mj, msgs[mj]))
                mj += 1

            paired_responses = _pair_tool_calls_with_responses(tcs, tool_run)

            for tci, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                tool_name = fn.get("name")
                if not isinstance(tool_name, str) or tool_name not in _PLANE_REST_TOOL_NAMES:
                    continue

                raw_args = fn.get("arguments")
                args_parsed: Any = raw_args
                if isinstance(raw_args, str):
                    try:
                        args_parsed = json.loads(raw_args)
                    except Exception:
                        args_parsed = raw_args
                try:
                    args_key = json.dumps(
                        args_parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                    )
                except Exception:
                    args_key = str(raw_args)

                dedup_key = (mi, tci, tool_name, args_key)
                resp_pair = paired_responses[tci]

                if dedup_key in seen_key_to_pos:
                    existing_pos = seen_key_to_pos[dedup_key]
                    if entries[existing_pos]["tool_msg_index"] is not None or resp_pair is None:
                        continue

                method, path = _infer_plane_method_path(tool_name, args_parsed)
                request_uuids = _dedup_preserve_order(
                    UUID_RE.findall(args_key) if isinstance(args_key, str) else []
                )

                tool_msg_index: int | None = None
                response_is_json = False
                response_is_error = True
                status_code = 500
                recorded_response_json: Any = None
                uuid_paths: list[dict[str, str]] = []

                if resp_pair is not None:
                    tool_msg_index, resp_msg = resp_pair
                    resp_str = _coerce_tool_content_to_str(resp_msg.get("content"))
                    if resp_str is not None:
                        try:
                            resp_parsed = json.loads(resp_str)
                            response_is_json = True
                            recorded_response_json = resp_parsed
                            response_is_error = bool(
                                isinstance(resp_parsed, dict) and "error" in resp_parsed
                            )
                            if response_is_error:
                                err_txt = str(resp_parsed.get("error") or "")
                                m_http = _HTTP_STATUS_RE.search(err_txt)
                                status_code = int(m_http.group(1)) if m_http else 400
                            else:
                                status_code = 200
                            uuid_paths = _extract_uuids_from_json(resp_parsed)
                        except Exception:
                            response_is_json = False
                            response_is_error = True
                            m_http = _HTTP_STATUS_RE.search(resp_str)
                            status_code = int(m_http.group(1)) if m_http else 500
                            uuid_paths = [
                                {"path": "$raw", "uuid": u} for u in UUID_RE.findall(resp_str)
                            ]

                recorded_uuids = _dedup_preserve_order([item["uuid"] for item in uuid_paths])

                record = {
                    "seq": 0,
                    "call_index": 0,
                    "tool_name": tool_name,
                    "assistant_msg_index": mi,
                    "tool_call_index": tci,
                    "tool_msg_index": tool_msg_index,
                    "method": method,
                    "path": path,
                    "arguments": args_parsed,
                    "request_uuids": request_uuids,
                    "status": status_code,
                    "response_is_json": response_is_json,
                    "response_is_error": response_is_error,
                    "recorded_response_json": recorded_response_json,
                    "uuid_paths": uuid_paths,
                    "recorded_uuids": recorded_uuids,
                }

                if dedup_key in seen_key_to_pos:
                    entries[seen_key_to_pos[dedup_key]] = record
                else:
                    seen_key_to_pos[dedup_key] = len(entries)
                    entries.append(record)

    for idx, rec in enumerate(entries):
        rec["call_index"] = idx
        rec["seq"] = idx + 1
    return entries


def _empty_strategy_counts() -> dict[str, int]:
    return {name: 0 for name in _STRATEGY_NAMES}


def _norm_branch_idx(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


class _TaskReplayState:
    __slots__ = (
        "turns",
        "turn_temps",
        "consumed",
        "expected_turns",
        "matched_turns",
        "unmatched_extra_turns",
        "strategy_counts",
    )

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self.turns: list[dict[str, Any]] = list(turns)
        self.turn_temps: list[float | None] = [
            normalize_temperature(t.get("temperature")) for t in self.turns
        ]
        self.consumed: list[bool] = [False] * len(self.turns)
        self.expected_turns: int = len(self.turns)
        self.matched_turns: int = 0
        self.unmatched_extra_turns: int = 0
        self.strategy_counts: dict[str, int] = _empty_strategy_counts()


class GatewayReplayRouter:
    """Thread-safe Gateway Replay Router mapping live-tool LLM requests to recorded turn IDs."""

    def __init__(self, router_data: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._tasks: dict[str, _TaskReplayState] = {}
        self._unknown_task_counts: dict[str, int] = {}
        self._global_strategy_counts: dict[str, int] = _empty_strategy_counts()

        raw_tasks = router_data.get("tasks") if isinstance(router_data, dict) else {}
        if isinstance(raw_tasks, dict):
            for run_task_id, entry in raw_tasks.items():
                if isinstance(entry, dict):
                    turns = entry.get("turns") or []
                elif isinstance(entry, list):
                    turns = entry
                else:
                    turns = []
                sanitized_turns: list[dict[str, Any]] = []
                for t in turns:
                    if not isinstance(t, dict):
                        continue
                    # Enforce privacy boundary defensively
                    clean_t = {
                        k: v for k, v in t.items() if k not in ("case_id", "solo_agent_s")
                    }
                    clean_t["role"] = str(clean_t.get("role") or "agent").strip() or "agent"
                    if "canonical_rid" not in clean_t and "x_request_id" in clean_t:
                        xrid = str(clean_t["x_request_id"])
                        clean_t["canonical_rid"] = (
                            xrid if xrid.startswith("chatcmpl-") else f"chatcmpl-{xrid}"
                        )
                    sanitized_turns.append(clean_t)
                self._tasks[str(run_task_id)] = _TaskReplayState(sanitized_turns)

    @classmethod
    def from_json_file(cls, path: Path) -> "GatewayReplayRouter":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def resolve_turn(
        self,
        run_task_id: str,
        role: str,
        payload: dict[str, Any],
        *,
        branch_idx: str | None = None,
    ) -> dict[str, Any] | None:
        """Match an incoming chat completion request to the best unconsumed recorded turn.

        Matching cascade (strictly isolated by ``role`` and FIFO within each tier):
          0a. Exact ``(role, x_branch_idx, messages_sha256, temperature)`` (when ``branch_idx`` present)
          0b. Exact ``(role, x_branch_idx, messages_sha256)`` (when ``branch_idx`` present)
          1. Exact ``(role, messages_sha256, temperature)`` (when both temperatures present)
          2. Exact ``(role, messages_sha256)``
          3. System-scoped serial ``(role, system_sha256)`` (when ``system_sha256`` non-empty)
          4. Role-only serial cursor fallback ``role``
          5. None (recorded as ``unmatched_extra``)
        """
        req_role = str(role or "agent").strip() or "agent"
        req_branch = str(branch_idx).strip() if branch_idx is not None else ""
        messages = payload.get("messages") if isinstance(payload, dict) else None
        req_msg_hash = compute_messages_sha256(messages)
        req_sys_hash = compute_system_sha256(messages)
        req_temp = normalize_temperature(
            payload.get("temperature") if isinstance(payload, dict) else None
        )

        with self._lock:
            state = self._tasks.get(run_task_id)
            if state is None:
                self._unknown_task_counts[run_task_id] = (
                    self._unknown_task_counts.get(run_task_id, 0) + 1
                )
                self._global_strategy_counts["unmatched_extra"] += 1
                return None

            has_branch_tags = bool(req_branch) and any(
                t["role"] == req_role and _norm_branch_idx(t.get("x_branch_idx")) != ""
                for t in state.turns
            )
            matched_pos: int | None = None
            strategy: str | None = None

            # Tier 0a: Exact (role, branch_idx, messages_sha256, temperature)
            if req_branch and req_temp is not None:
                for pos, turn in enumerate(state.turns):
                    if state.consumed[pos]:
                        continue
                    if turn["role"] != req_role:
                        continue
                    if _norm_branch_idx(turn.get("x_branch_idx")) != req_branch:
                        continue
                    if turn.get("messages_sha256") != req_msg_hash:
                        continue
                    t_temp = state.turn_temps[pos]
                    if t_temp is not None and t_temp == req_temp:
                        matched_pos = pos
                        strategy = "exact_branch_hash_temp"
                        break

            # Tier 0b: Exact (role, branch_idx, messages_sha256)
            if matched_pos is None and req_branch:
                for pos, turn in enumerate(state.turns):
                    if state.consumed[pos]:
                        continue
                    if turn["role"] != req_role:
                        continue
                    if _norm_branch_idx(turn.get("x_branch_idx")) != req_branch:
                        continue
                    if turn.get("messages_sha256") == req_msg_hash:
                        matched_pos = pos
                        strategy = "exact_branch_hash"
                        break

            # Tier 1: Exact (role, messages_sha256, temperature)
            if matched_pos is None and req_temp is not None:
                for pos, turn in enumerate(state.turns):
                    if state.consumed[pos]:
                        continue
                    if turn["role"] != req_role:
                        continue
                    if turn.get("messages_sha256") != req_msg_hash:
                        continue
                    t_temp = state.turn_temps[pos]
                    if t_temp is not None and t_temp == req_temp:
                        matched_pos = pos
                        strategy = "exact_hash_temp"
                        break

            # Tier 2: Exact (role, messages_sha256)
            if matched_pos is None:
                for pos, turn in enumerate(state.turns):
                    if state.consumed[pos]:
                        continue
                    if turn["role"] != req_role:
                        continue
                    if turn.get("messages_sha256") == req_msg_hash:
                        matched_pos = pos
                        strategy = "exact_hash"
                        break

            # Tier 3: System-scoped serial (role, system_sha256), branch-isolated when tagged
            if matched_pos is None and req_sys_hash:
                for pos, turn in enumerate(state.turns):
                    if state.consumed[pos]:
                        continue
                    if turn["role"] != req_role:
                        continue
                    if has_branch_tags and _norm_branch_idx(turn.get("x_branch_idx")) != req_branch:
                        continue
                    if turn.get("system_sha256") == req_sys_hash:
                        matched_pos = pos
                        strategy = "system_serial"
                        break

            # Tier 4: Role-only serial cursor fallback (strict role & branch isolation)
            if matched_pos is None:
                for pos, turn in enumerate(state.turns):
                    if state.consumed[pos]:
                        continue
                    if turn["role"] != req_role:
                        continue
                    if has_branch_tags and _norm_branch_idx(turn.get("x_branch_idx")) != req_branch:
                        continue
                    matched_pos = pos
                    strategy = "role_serial"
                    break

            if matched_pos is None or strategy is None:
                state.unmatched_extra_turns += 1
                state.strategy_counts["unmatched_extra"] += 1
                self._global_strategy_counts["unmatched_extra"] += 1
                return None

            state.consumed[matched_pos] = True
            state.matched_turns += 1
            state.strategy_counts[strategy] += 1
            self._global_strategy_counts[strategy] += 1

            matched_turn = dict(state.turns[matched_pos])
            matched_turn["match_strategy"] = strategy
            return matched_turn

    def get_stats(self) -> dict[str, Any]:
        """Return summary and per-task routing statistics (strictly privacy-safe)."""
        with self._lock:
            tasks_stats: dict[str, Any] = {}
            total_expected = 0
            total_matched = 0
            total_unmatched = 0
            for tid, state in self._tasks.items():
                total_expected += state.expected_turns
                total_matched += state.matched_turns
                total_unmatched += state.unmatched_extra_turns
                tasks_stats[tid] = {
                    "expected_turns": state.expected_turns,
                    "matched_turns": state.matched_turns,
                    "unmatched_extra_turns": state.unmatched_extra_turns,
                    "unconsumed_turns": max(0, state.expected_turns - state.matched_turns),
                    "strategy_counts": dict(state.strategy_counts),
                }
            unknown_counts = dict(self._unknown_task_counts)
            g_counts = dict(self._global_strategy_counts)

        unknown_unmatched = sum(unknown_counts.values())
        total_unmatched += unknown_unmatched
        total_requests = total_matched + total_unmatched
        exact_hits = (
            g_counts.get("exact_branch_hash_temp", 0)
            + g_counts.get("exact_branch_hash", 0)
            + g_counts["exact_hash_temp"]
            + g_counts["exact_hash"]
        )
        return {
            "schema_version": ROUTER_STATS_SCHEMA_VERSION,
            "total_tasks": len(tasks_stats),
            "total_expected_turns": total_expected,
            "total_matched_turns": total_matched,
            "total_unmatched_extra_turns": total_unmatched,
            "total_unconsumed_turns": max(0, total_expected - total_matched),
            "unknown_task_ids": sorted(unknown_counts.keys()),
            "unknown_task_requests": unknown_unmatched,
            "exact_match_rate": round(exact_hits / total_requests, 6) if total_requests > 0 else None,
            "matched_rate": round(total_matched / total_requests, 6) if total_requests > 0 else None,
            "expected_consumption_rate": round(total_matched / total_expected, 6) if total_expected > 0 else None,
            "strategy_counts": g_counts,
            "tasks": tasks_stats,
        }

    def dump_stats(self, out_path: Path) -> None:
        """Atomically serialize routing statistics to ``out_path``."""
        dest = Path(out_path)
        with self._write_lock:
            payload = json.dumps(self.get_stats(), ensure_ascii=False, indent=2) + "\n"
            raw = payload.encode("utf-8")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.parent / f".tmp_{dest.name}.{os.getpid()}.{threading.get_ident()}"
            tmp.write_bytes(raw)
            tmp.replace(dest)