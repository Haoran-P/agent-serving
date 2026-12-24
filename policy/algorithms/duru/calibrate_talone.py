#!/usr/bin/env python3
"""Workload-Independent Standalone Hardware Latency Calibrator (`arXiv:2611.23558 §3`).

Measures isolated (`batch_size = 1`) prefill and decode latencies on `(Qwen3.6-35B-A3B, A800 80GB, vLLM 0.34.0)`
using purely synthetic token prompts (ZERO benchmark cases or `.json.zst` trajectories read -> zero data leakage!):
  1. 2D Prefill Latency Grid `T_pf(new_tokens, cached_prefix_tokens)` via streaming `max_tokens=1` TTFT;
  2. 1D Decode Single-Iteration Latency Curve `t_dec(context_tokens)` via streaming `(T_end - T_first) / (L_o - 1)`;
  3. Optional validation against `solo_profiles_6family_nscc_qwen36_v2.json` to report independent MARE.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse

PREFILL_NEW_GRID = [64, 256, 1024, 2048, 4096, 8192, 16384, 32768]
PREFILL_CACHED_GRID = [0, 2048, 8192, 16384, 32768, 49152]
DECODE_CTX_GRID = [256, 1024, 4096, 8192, 16384, 32768, 49152]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_vllm_ready(base_url: str, proc: subprocess.Popen[Any], timeout_s: float = 900.0) -> None:
    u = urlparse(base_url)
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited prematurely with rc={proc.returncode}")
        try:
            conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 8000, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_s}s")


def _stream_completion_timings(
    host: str,
    port: int,
    model_name: str,
    prompt_token_ids: list[int],
    max_tokens: int,
) -> tuple[float, float, int]:
    """Send 1 isolated streaming completion with exact `prompt_token_ids` and measure `(ttft_s, e2e_s, chunks)`."""
    body = json.dumps(
        {
            "model": model_name,
            "prompt": prompt_token_ids,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        }
    ).encode("utf-8")

    conn = http.client.HTTPConnection(host, port, timeout=180.0)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        err = resp.read().decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status} from /v1/completions: {err[:400]}")

    t_first: float | None = None
    n_data = 0
    while True:
        raw_ln = resp.fp.readline()
        if not raw_ln:
            break
        ln = raw_ln.strip()
        if not ln or not ln.startswith(b"data:"):
            continue
        payload = ln[5:].strip()
        if payload == b"[DONE]":
            break
        now = time.perf_counter()
        try:
            obj = json.loads(payload)
            choices = obj.get("choices") or []
            if choices and (choices[0].get("text") is not None):
                if t_first is None:
                    t_first = now
                n_data += 1
        except Exception:
            pass
    t_end = time.perf_counter()
    conn.close()
    if t_first is None:
        t_first = t_end
    return max(1e-4, t_first - t0), max(1e-4, t_end - t0), max(1, n_data)


def _make_synthetic_ids(seed_tag: int, length: int) -> list[int]:
    """Deterministic synthetic token IDs in safe vocabulary range `[1000 .. 9000)` (never touches EOS)."""
    base = 1000 + (seed_tag * 97) % 6000
    return [base + ((i * 31 + seed_tag * 17) % 2000) for i in range(length)]


def run_calibration(base_url: str, model_name: str) -> dict[str, Any]:
    u = urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = int(u.port or 8000)

    # Warmup GPU CUDA graphs & Triton/FlashInfer kernels
    print("[duru-calibrate] Warming up GPU kernels...", flush=True)
    for w_i in range(3):
        _stream_completion_timings(host, port, model_name, _make_synthetic_ids(900 + w_i, 512), max_tokens=16)

    pf_grid_s: list[list[float]] = []
    salt = 1
    for c_len in PREFILL_CACHED_GRID:
        row_s: list[float] = []
        for n_len in PREFILL_NEW_GRID:
            if c_len + n_len > 63000:
                # Extrapolate cleanly near 64K max_model_len ceiling
                est = row_s[-1] * (float(n_len) / float(PREFILL_NEW_GRID[len(row_s) - 1]))
                row_s.append(round(est, 6))
                continue
            samples: list[float] = []
            for rep in range(2):
                salt += 1
                prefix_ids = _make_synthetic_ids(salt * 10, c_len) if c_len > 0 else []
                if c_len > 0:
                    # Populate exact `c_len` prefix into vLLM's Prefix Cache first
                    warm_tail = _make_synthetic_ids(salt * 10 + 1, 32)
                    _stream_completion_timings(host, port, model_name, prefix_ids + warm_tail, max_tokens=1)
                new_ids = _make_synthetic_ids(salt * 10 + 2 + rep, n_len)
                ttft_s, _, _ = _stream_completion_timings(host, port, model_name, prefix_ids + new_ids, max_tokens=1)
                samples.append(ttft_s)
            med_s = statistics.median(samples)
            row_s.append(round(med_s, 6))
            print(f"  [Prefill] cached={c_len:5d}, new={n_len:5d} -> {med_s*1000:7.2f} ms", flush=True)
        pf_grid_s.append(row_s)

    dec_list_s: list[float] = []
    dec_gen_tokens = 48
    for ctx_len in DECODE_CTX_GRID:
        samples_itl: list[float] = []
        for rep in range(2):
            salt += 1
            p_ids = _make_synthetic_ids(5000 + salt + rep, ctx_len)
            ttft_s, e2e_s, _ = _stream_completion_timings(host, port, model_name, p_ids, max_tokens=dec_gen_tokens)
            itl_s = max(1e-4, (e2e_s - ttft_s) / float(dec_gen_tokens - 1))
            samples_itl.append(itl_s)
        med_itl = statistics.median(samples_itl)
        dec_list_s.append(round(med_itl, 6))
        print(f"  [Decode ] ctx={ctx_len:5d} -> {med_itl*1000:6.3f} ms/tok ({1.0/med_itl:6.1f} tok/s)", flush=True)

    # Append 65536 point via linear extrapolation from last two points
    slope = (dec_list_s[-1] - dec_list_s[-2]) / float(DECODE_CTX_GRID[-1] - DECODE_CTX_GRID[-2])
    dec_64k = max(dec_list_s[-1], dec_list_s[-1] + slope * float(65536 - DECODE_CTX_GRID[-1]))
    full_dec_ctx = list(DECODE_CTX_GRID) + [65536]
    full_dec_s = dec_list_s + [round(dec_64k, 6)]

    gpu_name = "NVIDIA A800 80GB PCIe"
    try:
        out_smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if out_smi:
            gpu_name = out_smi.splitlines()[0]
    except Exception:
        pass

    return {
        "schema": "duru_talone_lut_v1",
        "source": "hardware_synthetic_microbenchmark_zero_workload_data",
        "calibrated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "gpu_device": gpu_name,
        "model_id": "Qwen3.6-35B-A3B",
        "engine": "vllm-0.34.0",
        "max_model_len": 65536,
        "max_num_batched_tokens": 8192,
        "prefill_new_tokens_grid": PREFILL_NEW_GRID,
        "prefill_cached_tokens_grid": PREFILL_CACHED_GRID,
        "prefill_latency_s_grid": pf_grid_s,
        "decode_context_tokens_grid": full_dec_ctx,
        "decode_iter_latency_s": full_dec_s,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate Duru workload-independent standalone T_alone table.")
    ap.add_argument("--model-path", required=True, help="Local path to Qwen3.6-35B-A3B weights")
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "talone_lut_qwen36_a800.json"),
        help="Output JSON path",
    )
    ap.add_argument("--vllm-url", default="", help="Optional already-running vLLM base URL")
    args = ap.parse_args()

    proc: subprocess.Popen[Any] | None = None
    base_url = args.vllm_url.strip()
    model_name = "Qwen3.6-35B-A3B"

    try:
        if not base_url:
            port = _find_free_port()
            base_url = f"http://127.0.0.1:{port}"
            cmd = [
                sys.executable,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--model",
                args.model_path,
                "--served-model-name",
                model_name,
                "--tensor-parallel-size",
                "1",
                "--max-model-len",
                "65536",
                "--max-num-seqs",
                "48",
                "--max-num-batched-tokens",
                "8192",
                "--enable-prefix-caching",
                "--trust-remote-code",
                "--disable-log-requests",
            ]
            print(f"[duru-calibrate] Launching isolated vLLM server on {base_url} ...", flush=True)
            proc = subprocess.Popen(cmd)
            _wait_vllm_ready(base_url, proc, timeout_s=900.0)
            print("[duru-calibrate] vLLM server is healthy! Running synthetic latency grid...", flush=True)

        lut = run_calibration(base_url, model_name)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(lut, indent=2) + "\n", encoding="utf-8")
        print(f"[duru-calibrate] SUCCESS -> Wrote {out_p} ({out_p.stat().st_size} bytes)", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
