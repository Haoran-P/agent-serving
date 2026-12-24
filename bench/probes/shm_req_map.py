"""Cross-process lock-free request ID mapper and Replay Plan Store (`/dev/shm` backed)."""
from __future__ import annotations

from collections import defaultdict, deque
import contextvars
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import threading
from typing import Any

import numpy as np

CURRENT_CANONICAL_RID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "bench_current_canonical_rid", default=None
)

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]")


def canonicalize_request_id(x_request_id: str | None) -> str | None:
    if not x_request_id or not x_request_id.strip():
        return None
    s = x_request_id.strip()
    return s if s.startswith("chatcmpl-") else f"chatcmpl-{s}"


def prompt_tokens_digest(token_ids: list[int]) -> str:
    arr = np.asarray(token_ids, dtype=np.int32)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def _safe_key(internal_id: Any) -> str:
    return _SAFE_ID_RE.sub("_", str(internal_id))


class ShmRequestRegistry:
    """Maps engine internal request/session IDs <-> canonical `chatcmpl-<x_rid>` across IPC/ZMQ/MPI."""

    def __init__(self, trace_dir: Path | None) -> None:
        eff_dir = Path(trace_dir) if trace_dir is not None else None
        if eff_dir is None:
            batch_trace = os.environ.get("AGENT_BATCH_TRACE", "").strip()
            if batch_trace:
                eff_dir = Path(batch_trace).resolve().parent
        self.trace_dir = eff_dir
        self.map_dir = (self.trace_dir / "req_map") if self.trace_dir is not None else None
        if self.map_dir is not None:
            self.map_dir.mkdir(parents=True, exist_ok=True)
        self._local_cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def clear_map_files(self) -> None:
        with self._lock:
            self._local_cache.clear()
        if self.map_dir is not None and self.map_dir.is_dir():
            for fp in self.map_dir.glob("id_*"):
                fp.unlink(missing_ok=True)

    def register(self, internal_id: Any, canonical_rid: str) -> None:
        key = str(internal_id)
        with self._lock:
            self._local_cache[key] = canonical_rid
        if self.map_dir is not None:
            skey = _safe_key(key)
            tmp = self.map_dir / f".tmp_{skey}.{os.getpid()}"
            dst = self.map_dir / f"id_{skey}"
            tmp.write_text(canonical_rid, encoding="utf-8")
            tmp.replace(dst)

    def resolve(self, internal_id: Any) -> str | None:
        key = str(internal_id)
        with self._lock:
            hit = self._local_cache.get(key)
            if hit is not None:
                return hit
        if self.map_dir is not None:
            dst = self.map_dir / f"id_{_safe_key(key)}"
            if dst.is_file():
                try:
                    val = dst.read_text(encoding="utf-8").strip()
                    if val:
                        with self._lock:
                            self._local_cache[key] = val
                        return val
                except OSError:
                    pass
        # If engine preserved string `chatcmpl-...` directly
        if isinstance(internal_id, str) and internal_id.startswith("chatcmpl-"):
            return internal_id
        return None


class ReplayBundleStore:
    """Loads unpacked replay bundle (`turn_output_lens`, `worker_tokens`, `dense_experts`) in RAM."""

    def __init__(self, trace_dir: Path, *, load_moe: bool = False) -> None:
        self.trace_dir = Path(trace_dir)
        self.turn_output_lens: dict[str, dict[str, Any]] = {}
        self.worker_tokens: dict[str, dict[str, Any]] = {}
        self.dense_experts: np.ndarray | None = None
        self.dense_offsets: dict[str, list[int]] = {}
        self._hash_queues: dict[str, deque[str]] = defaultdict(deque)
        self._lock = threading.Lock()

        lens_p = self.trace_dir / "turn_output_lens.json"
        if lens_p.is_file():
            raw_lens = json.loads(lens_p.read_text(encoding="utf-8"))
            self.turn_output_lens = {
                str(k): (v if isinstance(v, dict) else {"completion_tokens": int(v), "stopped_by_eos": False})
                for k, v in raw_lens.items()
            }

        wt_p = self.trace_dir / "worker_tokens.pkl"
        if wt_p.is_file():
            self.worker_tokens = pickle.loads(wt_p.read_bytes())
            for rid, rec in self.worker_tokens.items():
                x_ids = rec.get("X")
                if x_ids:
                    self._hash_queues[prompt_tokens_digest(x_ids)].append(str(rid))

        if load_moe:
            de_p = self.trace_dir / "dense_experts.npy"
            do_p = self.trace_dir / "dense_offsets.json"
            if de_p.is_file() and do_p.is_file():
                self.dense_experts = np.load(de_p, mmap_mode="r")
                self.dense_offsets = json.loads(do_p.read_text(encoding="utf-8"))

    def get_turn_spec(self, canonical_rid: str | None) -> tuple[list[int] | None, list[int] | None, dict[str, Any] | None]:
        if not canonical_rid:
            return None, None, None
        wt = self.worker_tokens.get(canonical_rid)
        sp = self.turn_output_lens.get(canonical_rid)
        if wt is None and sp is None:
            return None, None, None
        x_ids = list(wt["X"]) if (wt and "X" in wt) else None
        y_ids = list(wt["Y"]) if (wt and "Y" in wt) else None
        return x_ids, y_ids, sp

    def pop_by_prompt_hash(self, actual_X: list[int]) -> str | None:
        digest = prompt_tokens_digest(actual_X)
        with self._lock:
            q = self._hash_queues.get(digest)
            if q:
                return q.popleft() if len(q) > 1 else q[0]
        return None


def install_asgi_request_id_capture(app: Any) -> Any:
    """Wrap FastAPI/Starlette ASGI app to capture `X-Request-Id` into `CURRENT_CANONICAL_RID`."""
    if getattr(app, "_bench_xrid_wrapped", False):
        return app

    class _XRequestIdMiddleware:
        _bench_xrid_wrapped = True

        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.inner(scope, receive, send)
                return
            x_rid: str | None = None
            for hk, hv in scope.get("headers") or ():
                if hk.lower() == b"x-request-id":
                    x_rid = hv.decode("latin-1", errors="replace").strip()
                    break
            tok = CURRENT_CANONICAL_RID.set(canonicalize_request_id(x_rid))
            try:
                await self.inner(scope, receive, send)
            finally:
                CURRENT_CANONICAL_RID.reset(tok)

    return _XRequestIdMiddleware(app)
