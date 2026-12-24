"""Non-invasive L2 runtime RLIMIT_NOFILE & HTTP chat-completion timeout floor for M3 v2 (`m3_pure_v2`).
Active only when `BENCH_M3P_CHAT_TIMEOUT_S > 0`. Standard-library safe across Python 3.11/3.12 subprocesses.
Preserves fast healthcheck timeouts (<= 15s) while unlocking >= 30s chat-completion socket timeouts (e.g. TAC 300s).
"""
from __future__ import annotations

import os

_CHAT_FLOOR_S = float(os.environ.get("BENCH_M3P_CHAT_TIMEOUT_S", "0") or "0")

if _CHAT_FLOOR_S > 0 and not os.environ.get("BENCH_TRTLLM_SHIM_ACTIVE"):
    # 1. Raise RLIMIT_NOFILE soft limit for concurrent SWE/TAC/BFCL/Tau sandboxes + Gateway sockets
    try:
        import resource

        _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        _target = min(65536, _hard) if _hard > 0 else 65536
        if _soft < _target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (_target, _hard))
    except Exception:
        pass

    # 2. Unlock urllib.request.OpenerDirector.open 300s clamp used by TAC `_tac_services.py` on `/v1/chat/completions`
    try:
        import urllib.request as _urlreq

        _orig_opener_open = _urlreq.OpenerDirector.open

        def _patched_opener_open(self, fullurl, data=None, timeout=_urlreq.socket._GLOBAL_DEFAULT_TIMEOUT):
            try:
                url_str = fullurl.full_url if hasattr(fullurl, "full_url") else str(fullurl)
                if "/chat/completions" in url_str and isinstance(timeout, (int, float)) and 15.0 < float(timeout) < _CHAT_FLOOR_S:
                    timeout = _CHAT_FLOOR_S
            except Exception:
                pass
            return _orig_opener_open(self, fullurl, data, timeout)

        _urlreq.OpenerDirector.open = _patched_opener_open
    except Exception:
        pass

    # 3. Unlock httpx AsyncClient / Client pool & read timeouts (skipping <= 15s health probes)
    try:
        import httpx

        _orig_async_init = httpx.AsyncClient.__init__

        def _patched_async_init(self, *args, **kwargs):
            try:
                lim = kwargs.get("limits")
                if lim is not None and getattr(lim, "max_connections", None) in (100, 256, 1024, 2048):
                    kwargs["limits"] = httpx.Limits(max_connections=4096, max_keepalive_connections=1024)
                to = kwargs.get("timeout")
                if isinstance(to, (int, float)) and 15.0 < float(to) < _CHAT_FLOOR_S:
                    kwargs["timeout"] = httpx.Timeout(connect=120.0, read=_CHAT_FLOOR_S, write=1200.0, pool=_CHAT_FLOOR_S)
                elif isinstance(to, httpx.Timeout) and to.read is not None and 15.0 < float(to.read) < _CHAT_FLOOR_S:
                    kwargs["timeout"] = httpx.Timeout(
                        connect=max(60.0, float(to.connect or 60.0)),
                        read=_CHAT_FLOOR_S,
                        write=max(600.0, float(to.write or 600.0)),
                        pool=max(_CHAT_FLOOR_S, float(to.pool or _CHAT_FLOOR_S)),
                    )
            except Exception:
                pass
            _orig_async_init(self, *args, **kwargs)

        httpx.AsyncClient.__init__ = _patched_async_init
    except Exception:
        pass
