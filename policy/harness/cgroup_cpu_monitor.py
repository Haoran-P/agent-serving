#!/usr/bin/env python3
"""Lightweight 1 Hz cgroup v2 CPU & memory monitor (pure stdlib, <0.01% CPU)."""
import json
import os
import signal
import sys
import time

stop = False


def _handle(signum, frame):
    global stop
    stop = True


signal.signal(signal.SIGTERM, _handle)
signal.signal(signal.SIGINT, _handle)


def read_cpu_stat():
    d = {}
    with open("/sys/fs/cgroup/cpu.stat", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                d[parts[0]] = int(parts[1])
    return d


def read_quota_cores():
    try:
        with open("/sys/fs/cgroup/cpu.max", "r", encoding="utf-8") as f:
            q, p = f.read().split()[:2]
        if q == "max":
            return float(os.cpu_count() or 1)
        return float(int(q)) / float(int(p))
    except Exception:
        return float(os.cpu_count() or 1)


def read_mem_bytes():
    try:
        with open("/sys/fs/cgroup/memory.current", "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except Exception:
        return 0


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: cgroup_cpu_monitor.py <out_jsonl> [interval_s]\n")
        sys.exit(2)
    out_path = sys.argv[1]
    interval = float(sys.argv[2]) if len(sys.argv) >= 3 else 1.0
    quota_cores = read_quota_cores()
    t0_mono = time.monotonic_ns()
    prev_mono = t0_mono
    prev_stat = read_cpu_stat()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "a", encoding="utf-8", buffering=1) as out:
        next_tick = time.monotonic() + interval
        while not stop:
            now_m = time.monotonic()
            sleep_s = next_tick - now_m
            if sleep_s > 0:
                time.sleep(min(sleep_s, 0.25))
                if time.monotonic() < next_tick - 0.002 and not stop:
                    continue
            next_tick += interval
            if next_tick < time.monotonic():
                next_tick = time.monotonic() + interval
            cur_mono = time.monotonic_ns()
            ts_ns = time.time_ns()
            cur_stat = read_cpu_stat()
            mem_b = read_mem_bytes()
            dt_us = max(1.0, (cur_mono - prev_mono) / 1000.0)
            d_usage = cur_stat.get("usage_usec", 0) - prev_stat.get("usage_usec", 0)
            d_user = cur_stat.get("user_usec", 0) - prev_stat.get("user_usec", 0)
            d_sys = cur_stat.get("system_usec", 0) - prev_stat.get("system_usec", 0)
            d_nr_th = cur_stat.get("nr_throttled", 0) - prev_stat.get("nr_throttled", 0)
            d_th_us = cur_stat.get("throttled_usec", 0) - prev_stat.get("throttled_usec", 0)
            d_nr_p = cur_stat.get("nr_periods", 0) - prev_stat.get("nr_periods", 0)
            rec = {
                "ts_ns": ts_ns,
                "rel_s": round((cur_mono - t0_mono) / 1e9, 3),
                "dt_s": round(dt_us / 1e6, 4),
                "cpu_pct": round(100.0 * d_usage / dt_us, 2),
                "user_pct": round(100.0 * d_user / dt_us, 2),
                "sys_pct": round(100.0 * d_sys / dt_us, 2),
                "quota_cores": round(quota_cores, 3),
                "util_quota_pct": round(100.0 * d_usage / (dt_us * max(0.01, quota_cores)), 2),
                "d_nr_periods": d_nr_p,
                "d_nr_throttled": d_nr_th,
                "throttled_pct": round(100.0 * d_th_us / dt_us, 2),
                "mem_gib": round(mem_b / (1024.0**3), 3),
            }
            out.write(json.dumps(rec, separators=(",", ":")) + "\n")
            prev_mono = cur_mono
            prev_stat = cur_stat


if __name__ == "__main__":
    main()
