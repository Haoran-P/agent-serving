#!/usr/bin/env python3
"""Pure-CPU parallel K=3 determinism certification gate for v2 trajectories (SWE + SAB + TAC).

Runs the REAL benchmark plugin (`plugin.prepare()` -> `plugin.run_online()` -> `plugin.cleanup()`)
against an in-process zero-GPU mock OpenAI `/v1/chat/completions` + `/tokenize` + `/v1/models`
replay server that serves the EXACT recorded assistant turns and tokenizes EVERY live prompt
with the real HF AutoTokenizer of the target model (ZERO stdout sanitization, ZERO rewriting).

Certifies:
  - SWE (286): K=3 independent /dev/shm runs with single-core affinity (`BENCH_SWE_CORE_ID`),
    requiring exact turn count match AND `len_delta == 0` vs recorded AND across all K runs.
  - SAB (101): K=3 independent /dev/shm runs, enforcing ALL 5 physical predicates:
      (1) `no_cpu90_timeout` (no timed_out and no timeout RC in {255,-24,152,-9,137}),
      (2) `max_turn_le_45s` (max single-attempt execution duration <= 45.0s),
      (3) `exit_invariant` (identical returncode per attempt across K runs),
      (4) `outputs_invariant` (identical expected_outputs_present per attempt across K runs),
      (5) `len_delta_zero` (exact turn count AND `len_delta == 0` vs recorded & across K runs).
  - TAC (51): K=3 independent isolated-service /dev/shm runs (OwnCloud/RocketChat/Redis),
    requiring exact turn count match AND `len_delta == 0` vs recorded AND across all K runs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench.contracts import DEFAULT_MODEL_PATH, atomic_write_json
from bench.gateway.qwen3_normalizer import parse_qwen3_coder_tool_calls
from bench.plugins import get_plugin
from bench.replay.roster_646 import task_slug
from bench.replay.trajectory_loader import zstd_decompress_bytes

COLD_ROOT = Path("/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving")
DEFAULT_MANIFEST_CSV = COLD_ROOT / "curated_roster_v2/unified_master_roster_v2.csv"
_SAB_TIMEOUT_RCS = frozenset({255, -24, 152, -9, 137})

_TOKENIZER_CACHE: dict[str, Any] = {}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get_tokenizer(model_path: str) -> Any:
    tok = _TOKENIZER_CACHE.get(model_path)
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        _TOKENIZER_CACHE[model_path] = tok
    return tok


def _normalize_msgs_for_jinja(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        nm = dict(m)
        if nm.get("tool_calls"):
            new_tcs = []
            for tc in nm["tool_calls"]:
                ntc = dict(tc)
                fn = dict(ntc.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            fn["arguments"] = parsed
                    except Exception:
                        pass
                ntc["function"] = fn
                new_tcs.append(ntc)
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


def _sanitize_tools_for_template(tools: Any) -> Any:
    """Return a shallow copy of tools with non-standard `function.response` stripped."""
    if not isinstance(tools, list):
        return tools
    out: list[Any] = []
    for tool in tools:
        if isinstance(tool, dict):
            nt = dict(tool)
            fn = nt.get("function")
            if isinstance(fn, dict) and "response" in fn:
                nfn = dict(fn)
                nfn.pop("response", None)
                nt["function"] = nfn
            out.append(nt)
        else:
            out.append(tool)
    return out


def _hash_token_ids(ids: list[int] | None) -> str | None:
    if ids is None:
        return None
    h = hashlib.sha256()
    h.update(",".join(str(int(x)) for x in ids).encode("ascii"))
    return h.hexdigest()


def tokenize_prompt_ids(tok: Any, body: dict[str, Any]) -> list[int]:
    msgs = _normalize_msgs_for_jinja(body.get("messages") or [])
    kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if body.get("tools"):
        kw["tools"] = _sanitize_tools_for_template(body["tools"])
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for k, v in ctk.items():
            if k not in kw:
                kw[k] = v
    try:
        out = tok.apply_chat_template(msgs, **kw)
    except TypeError:
        kw.pop("preserve_thinking", None)
        out = tok.apply_chat_template(msgs, **kw)
    if hasattr(out, "input_ids"):
        ids = out.input_ids
    elif isinstance(out, dict) and "input_ids" in out:
        ids = out["input_ids"]
    elif isinstance(out, str):
        ids = tok.encode(out, add_special_tokens=False)
    else:
        ids = out
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def count_prompt_tokens(tok: Any, body: dict[str, Any]) -> int:
    return len(tokenize_prompt_ids(tok, body))


def _parse_body(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _decode_assistant_from_tokens(tok: Any, token_ids: list[int], has_tools: bool) -> dict[str, Any]:
    raw = tok.decode(token_ids or [], skip_special_tokens=False)
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if raw.endswith(stop_tok + "\n"):
            raw = raw[: -(len(stop_tok) + 1)]
        elif raw.endswith(stop_tok):
            raw = raw[: -len(stop_tok)]
    reasoning = None
    content = raw
    if "</think>" in raw:
        r_part, c_part = raw.split("</think>", 1)
        if r_part.startswith("<think>"):
            r_part = r_part[len("<think>") :]
        reasoning = r_part.strip()
        content = c_part.lstrip("\n")
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if has_tools and "<tool_call>" in content:
        cleaned, tcs = parse_qwen3_coder_tool_calls(content)
        if tcs:
            msg["content"] = cleaned
            msg["tool_calls"] = tcs
    return msg


def build_recorded_replay_plan(tok: Any, fam: str, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    n = len(turns)
    for i, t in enumerate(turns):
        rb = _parse_body(t.get("raw_body"))
        has_tools = bool(rb.get("tools"))
        rec_pt = int(t.get("prompt_tokens") or 0)
        asst_msg: dict[str, Any] | None = None

        if i + 1 < n:
            next_rb = _parse_body(turns[i + 1].get("raw_body"))
            next_msgs = next_rb.get("messages") or []
            if fam == "sab":
                # Check if next turn contains a valid python code block or format error
                next_user = str(next_msgs[-1].get("content") or "") if next_msgs else ""
                if "revision_format_error" not in next_user and len(next_msgs) >= 2 and next_msgs[1].get("role") == "assistant":
                    asst_msg = {"role": "assistant", "content": str(next_msgs[1].get("content") or "")}
            else:
                for m in reversed(next_msgs):
                    if m.get("role") == "assistant":
                        asst_msg = {"role": "assistant", "content": m.get("content")}
                        if m.get("tool_calls"):
                            asst_msg["tool_calls"] = m["tool_calls"]
                        if m.get("reasoning_content"):
                            asst_msg["reasoning_content"] = m["reasoning_content"]
                        break

        if asst_msg is None:
            asst_msg = _decode_assistant_from_tokens(tok, t.get("output_token_ids") or [], has_tools=has_tools)

        rec_p_ids = t.get("prompt_token_ids")
        plan.append(
            {
                "turn_idx": int(t.get("turn_idx") or (i + 1)),
                "recorded_prompt_tokens": rec_pt,
                "recorded_prompt_ids_sha256": _hash_token_ids(rec_p_ids) if isinstance(rec_p_ids, list) else None,
                "completion_tokens": int(t.get("completion_tokens") or len(t.get("output_token_ids") or [])),
                "assistant_message": asst_msg,
            }
        )
    return plan


class _MockReplayGateway:
    def __init__(self, tok: Any, fam: str, plan: list[dict[str, Any]], model_name: str) -> None:
        self.tok = tok
        self.fam = fam
        self.plan = plan
        self.model_name = model_name
        self.lock = threading.Lock()
        self.live_turns: list[dict[str, Any]] = []
        self.overflow_calls = 0
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": parent.model_name,
                                    "object": "model",
                                    "max_model_len": 65536,
                                }
                            ],
                        },
                    )
                    return
                if self.path.rstrip("/") == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                self._send_json(404, {"error": f"unknown GET {self.path}"})

            def do_POST(self) -> None:
                clen = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except Exception:
                    body = {}

                path = self.path.split("?", 1)[0].rstrip("/")
                if path == "/tokenize":
                    cnt = count_prompt_tokens(parent.tok, body)
                    self._send_json(200, {"count": cnt, "max_model_len": 65536})
                    return

                if path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send_json(404, {"error": f"unknown POST {self.path}"})
                    return

                live_ids = tokenize_prompt_ids(parent.tok, body)
                live_pt = len(live_ids)
                live_sha = _hash_token_ids(live_ids)
                with parent.lock:
                    idx = len(parent.live_turns)
                    if idx < len(parent.plan):
                        item = parent.plan[idx]
                        rec_pt = item["recorded_prompt_tokens"]
                        rec_sha = item.get("recorded_prompt_ids_sha256")
                        comp_tok = item["completion_tokens"]
                        asst = item["assistant_message"]
                    else:
                        parent.overflow_calls += 1
                        rec_pt = -1
                        rec_sha = None
                        comp_tok = 8
                        if parent.fam == "swe":
                            asst = {
                                "role": "assistant",
                                "content": "```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```",
                            }
                        else:
                            asst = {"role": "assistant", "content": "Done."}
                    parent.live_turns.append(
                        {
                            "call_idx": idx,
                            "live_prompt_tokens": live_pt,
                            "recorded_prompt_tokens": rec_pt,
                            "delta_vs_rec": (live_pt - rec_pt) if rec_pt >= 0 else None,
                            "live_prompt_ids_sha256": live_sha,
                            "recorded_prompt_ids_sha256": rec_sha,
                        }
                    )

                req_id = f"mock-k3-{idx}"
                tcs = asst.get("tool_calls") or []
                finish_reason = "tool_calls" if tcs else "stop"
                usage = {
                    "prompt_tokens": live_pt,
                    "completion_tokens": comp_tok,
                    "total_tokens": live_pt + comp_tok,
                }
                model_out = str(body.get("model") or parent.model_name)

                if bool(body.get("stream")):
                    delta_msg: dict[str, Any] = {"role": "assistant"}
                    if asst.get("content") is not None:
                        delta_msg["content"] = asst["content"]
                    if asst.get("reasoning_content"):
                        delta_msg["reasoning_content"] = asst["reasoning_content"]
                    if tcs:
                        delta_tcs = []
                        for ti, tc in enumerate(tcs):
                            ntc = dict(tc)
                            ntc.setdefault("index", ti)
                            delta_tcs.append(ntc)
                        delta_msg["tool_calls"] = delta_tcs

                    c1 = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": model_out,
                        "choices": [{"index": 0, "delta": delta_msg, "finish_reason": None}],
                    }
                    c2 = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": 1700000000,
                        "model": model_out,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    sse = (
                        f"data: {json.dumps(c1, ensure_ascii=False)}\n\n"
                        f"data: {json.dumps(c2, ensure_ascii=False)}\n\n"
                        "data: [DONE]\n\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return

                resp = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": model_out,
                    "choices": [
                        {
                            "index": 0,
                            "message": asst,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                }
                self._send_json(200, resp)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def stop(self) -> None:
        if self.server is not None:
            try:
                self.server.shutdown()
                self.server.server_close()
            except Exception:
                pass
            self.server = None


def _eval_single_task(
    fam: str,
    case_id: str,
    traj_path: str,
    model_path: str,
    model_name: str,
    shm_root: str,
    k_runs: int,
    core_id: int,
    max_sab_turn_s: float,
    timeout_s: float,
) -> dict[str, Any]:
    if k_runs < 1:
        raise ValueError(f"k_runs must be >= 1, got {k_runs!r}")
    env_updates = {
        "BENCH_SWE_SKIP_BASELINE_PYTEST": "1",
        "BENCH_SWE_CORE_ID": str(core_id),
        "BENCH_LIVE_TOOL_REPLAY": "1",
        "BENCH_MODEL_ID": model_name,
        "BENCH_MODEL_NAME": model_name,
        "VLLM_SERVED_MODEL_NAME": model_name,
    }
    prev_env = {k: os.environ.get(k) for k in env_updates}
    os.environ.update(env_updates)
    try:
        slug = task_slug(fam, case_id)
        t0 = time.monotonic()
        doc = json.loads(zstd_decompress_bytes(Path(traj_path).read_bytes()).decode("utf-8"))
        turns = (doc.get("dag") or {}).get("turns") or []
        if not turns:
            return {
                "benchmark": fam,
                "case_id": case_id,
                "slug": slug,
                "k_runs": k_runs,
                "recorded_turns": 0,
                "certified": False,
                "reason": "no_recorded_turns",
                "max_abs_len_delta": -1,
                "prompt_ids_sha256_equal": False,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }

        tok = _get_tokenizer(model_path)
        plan = build_recorded_replay_plan(tok, fam, turns)
        rec_lens = [p["recorded_prompt_tokens"] for p in plan]
        rec_shas = [p.get("recorded_prompt_ids_sha256") for p in plan]
        plugin = get_plugin(fam)

        def _run_teardown() -> None:
            teardown_fn = getattr(plugin, "teardown_run", None)
            if callable(teardown_fn):
                try:
                    teardown_fn()
                except Exception:
                    pass

        try:
            return _eval_single_task_loop(
                fam=fam,
                case_id=case_id,
                slug=slug,
                k_runs=k_runs,
                tok=tok,
                plan=plan,
                rec_lens=rec_lens,
                rec_shas=rec_shas,
                plugin=plugin,
                model_name=model_name,
                shm_root=shm_root,
                max_sab_turn_s=max_sab_turn_s,
                timeout_s=timeout_s,
                t0=t0,
            )
        finally:
            _run_teardown()
    finally:
        for k, prev_v in prev_env.items():
            if prev_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev_v

def _eval_single_task_loop(
    *,
    fam: str,
    case_id: str,
    slug: str,
    k_runs: int,
    tok: Any,
    plan: list[dict[str, Any]],
    rec_lens: list[int],
    rec_shas: list[str | None],
    plugin: Any,
    model_name: str,
    shm_root: str,
    max_sab_turn_s: float,
    timeout_s: float,
    t0: float,
) -> dict[str, Any]:
    per_run_lens: list[list[int]] = []
    per_run_shas: list[list[str | None]] = []
    per_run_sab_attempts: list[list[dict[str, Any]]] = []
    max_sab_obs_s = 0.0
    any_sab_timeout = False
    first_mismatch: dict[str, Any] | None = None
    max_delta = 0
    turn_count_mismatch = False
    runs_executed = 0

    for k in range(k_runs):
        runs_executed = k + 1
        wdir = Path(shm_root) / f"k3_{fam}_{slug}_r{k}_{os.getpid()}"
        shutil.rmtree(wdir, ignore_errors=True)
        gw = _MockReplayGateway(tok, fam, plan, model_name=model_name)
        gw_url = gw.start()
        try:
            plugin.prepare(case_id, wdir)
            res = plugin.run_online(
                run_task_id=f"k3_{slug}_r{k}",
                case_id=case_id,
                priority="normal",
                workdir=wdir,
                gateway_url=gw_url,
                timeout_s=timeout_s,
            )
            if getattr(res, "status", None) not in ("completed", "ok"):
                raise RuntimeError(f"online_status={res.status} err={getattr(res, 'error', '')}")

            if fam == "sab":
                attempts_info: list[dict[str, Any]] = []
                for ex_path in sorted(wdir.glob("sab/**/online-execution.json")):
                    ex = json.loads(ex_path.read_text(encoding="utf-8"))
                    e_sub = ex.get("execution") or {}
                    dur = float(e_sub.get("duration_s") or 0.0)
                    rc = e_sub.get("returncode")
                    to = bool(e_sub.get("timed_out"))
                    if dur > max_sab_obs_s:
                        max_sab_obs_s = dur
                    if to or (rc in _SAB_TIMEOUT_RCS):
                        any_sab_timeout = True
                    attempts_info.append(
                        {
                            "attempt": int(ex.get("attempt") or 0),
                            "returncode": rc,
                            "timed_out": to,
                            "duration_s": round(dur, 3),
                            "expected_outputs_present": ex.get("expected_outputs_present"),
                        }
                    )
                attempts_info.sort(key=lambda x: x["attempt"])
                per_run_sab_attempts.append(attempts_info)

            live_lens = [x["live_prompt_tokens"] for x in gw.live_turns]
            live_shas = [x.get("live_prompt_ids_sha256") for x in gw.live_turns]
            per_run_lens.append(live_lens)
            per_run_shas.append(live_shas)
            if len(live_lens) != len(rec_lens) or gw.overflow_calls > 0:
                turn_count_mismatch = True
                if first_mismatch is None:
                    first_mismatch = {
                        "run": k,
                        "kind": "turn_count_mismatch",
                        "live_turns": len(live_lens),
                        "recorded_turns": len(rec_lens),
                        "overflow_calls": gw.overflow_calls,
                    }

            cmp_n = min(len(live_lens), len(rec_lens))
            for i in range(cmp_n):
                d_rec = abs(live_lens[i] - rec_lens[i])
                d_r0 = abs(live_lens[i] - per_run_lens[0][i]) if (k > 0 and i < len(per_run_lens[0])) else 0
                d_step = max(d_rec, d_r0)
                if d_step > max_delta:
                    max_delta = d_step
                if d_step != 0 and first_mismatch is None:
                    first_mismatch = {
                        "run": k,
                        "turn_idx": i + 1,
                        "live_len": live_lens[i],
                        "rec_len": rec_lens[i],
                        "r0_len": per_run_lens[0][i] if (k > 0 and i < len(per_run_lens[0])) else live_lens[i],
                    }
        except Exception as exc:
            return {
                "benchmark": fam,
                "case_id": case_id,
                "slug": slug,
                "k_runs": k_runs,
                "recorded_turns": len(rec_lens),
                "certified": False,
                "reason": f"exec_error_run_{k}: {type(exc).__name__}: {str(exc)[:220]}",
                "max_abs_len_delta": -1,
                "prompt_ids_sha256_equal": False,
                "max_turn_s": round(max_sab_obs_s, 3) if fam == "sab" else None,
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
        finally:
            gw.stop()
            try:
                plugin.cleanup(case_id, wdir)
            except Exception:
                pass
            shutil.rmtree(wdir, ignore_errors=True)

        # Mathematically equivalent short-circuit: if run k already violated an
        # irreversible predicate (vs recorded prompt tokens, turn count, or SAB
        # timeout / >45s turn bound), remaining runs cannot turn certified True.
        if turn_count_mismatch or max_delta != 0:
            break
        if fam == "sab" and (any_sab_timeout or max_sab_obs_s > max_sab_turn_s):
            break

    p_len = (not turn_count_mismatch) and (max_delta == 0)
    prompt_ids_sha256_equal = bool(
        p_len
        and runs_executed == k_runs
        and len(per_run_shas) == k_runs
        and all(
            per_run_shas[k][i] is not None
            and per_run_shas[k][i] == per_run_shas[0][i]
            and (rec_shas[i] is None or per_run_shas[k][i] == rec_shas[i])
            for k in range(k_runs)
            for i in range(len(rec_lens))
        )
    )
    if fam == "sab":
        p_no_timeout = not any_sab_timeout
        p_turn_bound = max_sab_obs_s <= max_sab_turn_s
        p_exit = (
            len(per_run_sab_attempts) == k_runs
            and all(len(a) == len(per_run_sab_attempts[0]) for a in per_run_sab_attempts)
            and all(
                per_run_sab_attempts[k][i]["returncode"] == per_run_sab_attempts[0][i]["returncode"]
                for k in range(1, k_runs)
                for i in range(len(per_run_sab_attempts[0]))
            )
        )
        p_out = (
            len(per_run_sab_attempts) == k_runs
            and all(len(a) == len(per_run_sab_attempts[0]) for a in per_run_sab_attempts)
            and all(
                per_run_sab_attempts[k][i]["expected_outputs_present"]
                == per_run_sab_attempts[0][i]["expected_outputs_present"]
                for k in range(1, k_runs)
                for i in range(len(per_run_sab_attempts[0]))
            )
        )
        preds = {
            "no_cpu90_timeout": p_no_timeout,
            "max_turn_le_45s": p_turn_bound,
            "exit_invariant": p_exit if runs_executed == k_runs else None,
            "outputs_invariant": p_out if runs_executed == k_runs else None,
            "len_delta_zero": p_len,
        }
        certified = (runs_executed == k_runs) and all(bool(v) for v in preds.values())
        failed_preds = [k for k, v in preds.items() if v is False]
        reason = "ok" if certified else ("sab_failed:" + ",".join(failed_preds))
        return {
            "benchmark": fam,
            "case_id": case_id,
            "slug": slug,
            "k_runs": k_runs,
            "runs_executed": runs_executed,
            "recorded_turns": len(rec_lens),
            "certified": certified,
            "reason": reason,
            "predicates": preds,
            "max_abs_len_delta": max_delta,
            "prompt_ids_sha256_equal": prompt_ids_sha256_equal,
            "max_turn_s": round(max_sab_obs_s, 3),
            "first_mismatch": first_mismatch,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    certified = (runs_executed == k_runs) and p_len
    reason = "ok" if certified else ("turn_count_mismatch" if turn_count_mismatch else f"{fam}_len_delta_nonzero")
    return {
        "benchmark": fam,
        "case_id": case_id,
        "slug": slug,
        "k_runs": k_runs,
        "runs_executed": runs_executed,
        "recorded_turns": len(rec_lens),
        "certified": certified,
        "reason": reason,
        "max_abs_len_delta": max_delta,
        "prompt_ids_sha256_equal": prompt_ids_sha256_equal,
        "first_mismatch": first_mismatch,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pure-CPU live-plugin K=3 determinism gate (SWE + SAB + TAC)")
    ap.add_argument("--trajectory-dir", type=Path, required=True)
    ap.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST_CSV)
    ap.add_argument("--model-path", type=Path, default=Path(DEFAULT_MODEL_PATH))
    ap.add_argument("--model-name", default="Qwen3.6-35B-A3B")
    ap.add_argument("--families", default="swe,sab,tac")
    ap.add_argument("--k-runs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-sab-turn-s", type=float, default=45.0)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--shm-root",
        type=Path,
        default=Path(f"/dev/shm/r_k3_gate_{os.getuid()}_{os.getpid()}"),
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-tasks-per-family", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    if args.k_runs < 1:
        ap.error("--k-runs must be >= 1")
    return args


def _interleave_heavy_tasks(items: list[tuple[dict[str, str], Path]]) -> list[tuple[dict[str, str], Path]]:
    heavy, normal = [], []
    for r, mp in items:
        cid = r["case_id"]
        if r["benchmark"].lower() == "swe" and (cid.startswith("matplotlib__") or cid.startswith("pydata__")):
            heavy.append((r, mp))
        else:
            normal.append((r, mp))
    if not heavy or not normal:
        return items
    step = max(1, len(normal) // len(heavy))
    out: list[tuple[dict[str, str], Path]] = []
    hi = 0
    for ni, item in enumerate(normal):
        out.append(item)
        if hi < len(heavy) and (ni % step == 0):
            out.append(heavy[hi])
            hi += 1
    out.extend(heavy[hi:])
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target_fams = [x.strip().lower() for x in args.families.split(",") if x.strip()]
    target_set = set(target_fams)
    all_rows = list(csv.DictReader(args.manifest_csv.open("r", newline="", encoding="utf-8")))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_jsonl = args.out_dir / "k3_progress.jsonl"
    existing_results: dict[str, dict[str, Any]] = {}
    if args.resume and progress_jsonl.is_file():
        for line in progress_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("slug"):
                    existing_results[obj["slug"]] = obj
            except Exception:
                pass

    # Filter Qwen3.6 active rows (exclude TAC union-only row if not recorded)
    runnable: list[tuple[dict[str, str], Path]] = []
    missing_traj: list[str] = []
    per_fam_cnt: dict[str, int] = {}
    for r in all_rows:
        fam = r["benchmark"].lower()
        if fam not in target_set:
            continue
        slug = task_slug(fam, r["case_id"])
        mp = args.trajectory_dir / "meta_tokens" / f"{slug}.json.zst"
        if not mp.is_file():
            missing_traj.append(slug)
            continue
        if args.max_tasks_per_family > 0 and per_fam_cnt.get(fam, 0) >= args.max_tasks_per_family:
            continue
        per_fam_cnt[fam] = per_fam_cnt.get(fam, 0) + 1
        if slug in existing_results:
            continue
        runnable.append((r, mp))

    runnable = _interleave_heavy_tasks(runnable)

    print(
        json.dumps(
            {
                "utc": utc_now(),
                "families": target_fams,
                "per_family_total": per_fam_cnt,
                "already_done": len(existing_results),
                "pending_runnable": len(runnable),
                "k_runs": args.k_runs,
                "workers": args.workers,
                "model_path": str(args.model_path),
                "missing_traj": len(missing_traj),
            },
            indent=2,
        ),
        flush=True,
    )

    args.shm_root.mkdir(parents=True, exist_ok=True)
    avail_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(24))
    results: list[dict[str, Any]] = list(existing_results.values())
    mode = "a" if (args.resume and existing_results) else "w"
    try:
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool, progress_jsonl.open(
            mode, encoding="utf-8"
        ) as pfh:
            futs = {}
            for idx, (row, mp) in enumerate(runnable):
                fam = row["benchmark"].lower()
                cid = row["case_id"]
                core_id = avail_cpus[idx % len(avail_cpus)]
                fut = pool.submit(
                    _eval_single_task,
                    fam,
                    cid,
                    str(mp),
                    str(args.model_path),
                    str(args.model_name),
                    str(args.shm_root),
                    int(args.k_runs),
                    int(core_id),
                    float(args.max_sab_turn_s),
                    float(args.timeout_s),
                )
                futs[fut] = (fam, cid)

            base_done = len(existing_results)
            tot_all = base_done + len(runnable)
            for done_i, fut in enumerate(as_completed(futs), start=base_done + 1):
                res = fut.result()
                results.append(res)
                pfh.write(json.dumps(res, ensure_ascii=False) + "\n")
                pfh.flush()
                extra = f" max_turn_s={res['max_turn_s']}" if res.get("max_turn_s") is not None else ""
                print(
                    f"[{utc_now()}] ({done_i}/{tot_all}) {res['slug']}: "
                    f"certified={res['certified']} runs={res.get('runs_executed', args.k_runs)}/{args.k_runs} "
                    f"turns={res['recorded_turns']} max_delta={res['max_abs_len_delta']}{extra} "
                    f"reason={res['reason']} ({res['elapsed_s']}s)",
                    flush=True,
                )
    finally:
        shutil.rmtree(args.shm_root, ignore_errors=True)

    results.sort(key=lambda r: (r["benchmark"], r["case_id"]))
    by_fam_summary: dict[str, dict[str, int]] = {}
    for r in results:
        b = by_fam_summary.setdefault(r["benchmark"], {"total": 0, "certified": 0, "failed": 0})
        b["total"] += 1
        if r["certified"]:
            b["certified"] += 1
        else:
            b["failed"] += 1

    report = {
        "utc": utc_now(),
        "k_runs": args.k_runs,
        "model_path": str(args.model_path),
        "trajectory_dir": str(args.trajectory_dir),
        "families": target_fams,
        "by_family": by_fam_summary,
        "gated_total": len(results),
        "gated_certified": sum(1 for r in results if r["certified"]),
        "gated_failed": sum(1 for r in results if not r["certified"]),
        "missing_traj": missing_traj,
        "results": results,
    }
    atomic_write_json(args.out_dir / "k3_gate_report.json", report)
    print(
        f"[{utc_now()}] K={args.k_runs} GATE COMPLETE: "
        f"certified={report['gated_certified']}/{report['gated_total']} by_family={by_fam_summary}",
        flush=True,
    )
    return 1 if report["gated_failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
