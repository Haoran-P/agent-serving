#!/usr/bin/env python3
"""Record same-host GPU telemetry as an append-safe sequence of complete JSON lines."""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen


def metric(key, label, unit, source, description):
    return dict(id=key, label=label, unit=unit, source=source, description=description)


NVML = "NVIDIA NVML"
METRICS = [
    metric("memory_active_pct", "显存读写活跃时间", "%", NVML, "驱动采样窗口内设备显存发生读取或写入的时间占比。该值不含传输字节数。"),
    metric("kernel_active_pct", "GPU 核执行活跃时间", "%", NVML, "驱动采样窗口内至少一个 CUDA 核在执行的时间占比。该值不含执行的浮点运算数。"),
    metric("board_power_w", "板卡功率", "W", NVML, "NVML 报告的 GPU 板卡功率。"),
    metric("memory_used_gib", "已用显存", "GiB", NVML, "物理 GPU 的已用设备显存。"),
]



PCIE_METRICS = [
    metric("pcie_rx_kbs", "PCIe 接收吞吐量", "KB/s", NVML, "从 GPU 视角接收。数值使用 NVML 原始 KB/s，采样时读取驱动的短时间窗口。"),
    metric("pcie_tx_kbs", "PCIe 发送吞吐量", "KB/s", NVML, "从 GPU 视角发送。数值使用 NVML 原始 KB/s，采样时读取驱动的短时间窗口。"),
]

class Util(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


class Memory(ct.Structure):
    _fields_ = [(key, ct.c_ulonglong) for key in ("total", "free", "used")]


class Device:
    def __init__(self, selector):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = ct.c_char_p
        self.check(self.lib.nvmlInit_v2())
        self.h = ct.c_void_p()
        if selector.isdigit():
            self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(int(selector), ct.byref(self.h)))
        else:
            self.check(self.lib.nvmlDeviceGetHandleByUUID(selector.encode(), ct.byref(self.h)))
        self.uuid = self.string("nvmlDeviceGetUUID")
        self.name = self.string("nvmlDeviceGetName")
        self.driver = self.string("nvmlSystemGetDriverVersion", device=False)

    def check(self, rc):
        if rc:
            raise RuntimeError(self.lib.nvmlErrorString(rc).decode(errors="replace"))

    def string(self, method, device=True):
        buf = ct.create_string_buffer(128)
        args = [self.h] if device else []
        self.check(getattr(self.lib, method)(*args, buf, len(buf)))
        return buf.value.decode()

    def read_pcie(self):
        values = {}
        for key, counter in (("pcie_rx_kbs", 1), ("pcie_tx_kbs", 0)):
            rate = ct.c_uint()
            rc = self.lib.nvmlDeviceGetPcieThroughput(self.h, counter, ct.byref(rate))
            values[key] = rate.value if rc == 0 else None
        return values

    def read(self):
        util, memory, power = Util(), Memory(), ct.c_uint()
        util_ok = self.lib.nvmlDeviceGetUtilizationRates(self.h, ct.byref(util)) == 0
        power_ok = self.lib.nvmlDeviceGetPowerUsage(self.h, ct.byref(power)) == 0
        memory_ok = self.lib.nvmlDeviceGetMemoryInfo(self.h, ct.byref(memory)) == 0
        return dict(memory_active_pct=util.memory if util_ok else None,
                    kernel_active_pct=util.gpu if util_ok else None,
                    board_power_w=power.value / 1000 if power_ok else None,
                    memory_used_gib=memory.used / (1024**3) if memory_ok else None)


class MultiDevice:
    """Polls 1 or N NVML devices; single-GPU output stays byte-compatible while TP>1 aggregates + adds per_gpu."""

    def __init__(self, selector_csv):
        selectors = [s.strip() for s in str(selector_csv).split(",") if s.strip()]
        if not selectors:
            raise ValueError("Empty --gpu selector")
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.lib.nvmlErrorString.restype = ct.c_char_p
        self.check(self.lib.nvmlInit_v2())
        self.handles = []
        self.uuids = []
        self.names = []
        for sel in selectors:
            h = ct.c_void_p()
            if sel.isdigit():
                self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(int(sel), ct.byref(h)))
            else:
                self.check(self.lib.nvmlDeviceGetHandleByUUID(sel.encode(), ct.byref(h)))
            self.handles.append(h)
            self.uuids.append(self._string(h, "nvmlDeviceGetUUID"))
            self.names.append(self._string(h, "nvmlDeviceGetName"))
        self.driver = self._string(None, "nvmlSystemGetDriverVersion", device=False)
        self.uuid = self.uuids[0]
        self.name = self.names[0]

    def check(self, rc):
        if rc:
            raise RuntimeError(self.lib.nvmlErrorString(rc).decode(errors="replace"))

    def _string(self, h, method, device=True):
        buf = ct.create_string_buffer(128)
        args = [h] if device else []
        self.check(getattr(self.lib, method)(*args, buf, len(buf)))
        return buf.value.decode()

    def _read_one(self, h, with_pcie=False):
        util, memory, power = Util(), Memory(), ct.c_uint()
        util_ok = self.lib.nvmlDeviceGetUtilizationRates(h, ct.byref(util)) == 0
        power_ok = self.lib.nvmlDeviceGetPowerUsage(h, ct.byref(power)) == 0
        memory_ok = self.lib.nvmlDeviceGetMemoryInfo(h, ct.byref(memory)) == 0
        row = dict(
            memory_active_pct=util.memory if util_ok else None,
            kernel_active_pct=util.gpu if util_ok else None,
            board_power_w=power.value / 1000 if power_ok else None,
            memory_used_gib=memory.used / (1024**3) if memory_ok else None,
        )
        if with_pcie:
            for key, counter in (("pcie_rx_kbs", 1), ("pcie_tx_kbs", 0)):
                rate = ct.c_uint()
                rc = self.lib.nvmlDeviceGetPcieThroughput(h, counter, ct.byref(rate))
                row[key] = rate.value if rc == 0 else None
        return row

    def read_all(self, with_pcie=False):
        if len(self.handles) == 1:
            return self._read_one(self.handles[0], with_pcie=with_pcie), None
        rows = []
        for idx, (h, uid) in enumerate(zip(self.handles, self.uuids)):
            r = self._read_one(h, with_pcie=with_pcie)
            rows.append({"rank": idx, "gpu_uuid": uid, **r})

        def _mean(k):
            vals = [r[k] for r in rows if r.get(k) is not None]
            return (sum(vals) / len(vals)) if vals else None

        def _sum(k):
            vals = [r[k] for r in rows if r.get(k) is not None]
            return sum(vals) if vals else None

        agg = dict(
            memory_active_pct=_mean("memory_active_pct"),
            kernel_active_pct=_mean("kernel_active_pct"),
            board_power_w=_sum("board_power_w"),
            memory_used_gib=_sum("memory_used_gib"),
        )
        if with_pcie:
            agg["pcie_rx_kbs"] = _sum("pcie_rx_kbs")
            agg["pcie_tx_kbs"] = _sum("pcie_tx_kbs")
        return agg, rows


# Exported fractions of busy cycles. Each input field has a different hardware definition.
DCGM_FIELDS = {
    "DCGM_FI_PROF_DRAM_ACTIVE": ("dram_active_pct", "DRAM 接口活跃周期", "显存接口发生数据传输的周期占比。"),
    "DCGM_FI_PROF_SM_ACTIVE": ("sm_active_pct", "SM 活跃周期", "SM 至少有一个活跃 warp 的周期占比，跨 SM 平均。"),
    "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE": ("tensor_active_pct", "Tensor 管线活跃周期", "Tensor 管线活跃的周期占比。"),
}
RATE_FIELDS = {
    "hbm_read": ("B/s", "hbm_read_gbs", "HBM 读取带宽", "GB/s", 1e9),
    "hbm_write": ("B/s", "hbm_write_gbs", "HBM 写入带宽", "GB/s", 1e9),
    "flops": ("FLOP/s", "compute_tflops", "浮点运算吞吐", "TFLOP/s", 1e12),
}
PROM_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)\{(.*?)\}\s+([^\s]+)(?:\s|$)')
PROM_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


class Exporter:
    """Optionally import authorized profiler gauges filtered to the same physical GPU."""

    def __init__(self, url, config, uuid, timeout):
        self.url, self.uuid, self.timeout = url, uuid, timeout
        self.uuid_label = config.get("gpu_label", "UUID")
        self.labels = config.get("labels", {})
        self.window = (config.get("window_start_label", "window_start_ns"),
                       config.get("window_end_label", "window_end_ns"))
        self.rates = config.get("rates", {})
        self.last_published_window = {}
        if not isinstance(self.rates, dict) or not isinstance(self.labels, dict):
            raise ValueError("rates and labels must be objects")
        all_names = set(DCGM_FIELDS)
        for key, spec in self.rates.items():
            if key not in RATE_FIELDS or not isinstance(spec, dict) or spec.get("unit") != RATE_FIELDS[key][0]:
                raise ValueError(f"invalid hardware rate or source unit for {key}")
            name = spec.get("metric")
            if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", name) or name in all_names:
                raise ValueError(f"invalid or repeated exporter metric for {key}")
            all_names.add(name)
        self.names = all_names
        first = self.scrape()
        self.dcgm = {n: spec for n, spec in DCGM_FIELDS.items() if n in first}
        if not self.dcgm and not self.rates:
            raise ValueError("exporter has no supported profiling metrics for this GPU UUID")
        self.metrics = [metric(key, label, "%", n, description)
                        for n, (key, label, description) in self.dcgm.items()]
        for role, spec in self.rates.items():
            unit, key, label, out_unit, _ = RATE_FIELDS[role]
            self.metrics.append(metric(key, label, out_unit, spec["metric"], f"采集端报告的 {unit} 区间速率，十进制换算。"))
        if {"hbm_read", "hbm_write"} <= self.rates.keys():
            self.metrics.append(metric("hbm_total_gbs", "HBM 实际读写带宽", "GB/s", "hardware rate gauges",
                                       "同一观测窗口的 DRAM 读、写字节速率之和，采用十进制 GB。"))
        if RATE_FIELDS.keys() <= self.rates.keys():
            self.metrics.append(metric("flop_per_byte", "算术强度", "FLOP/B", "hardware rate gauges",
                                       "同一窗口的浮点运算率除以 HBM 读写字节率之和。分母为零或窗口缺失时留空。"))

    def scrape(self):
        selected = {}
        with urlopen(self.url, timeout=self.timeout) as response:
            for line in response:
                match = PROM_LINE.match(line.decode())
                if not match or match[1] not in self.names:
                    continue
                name, labels_raw, raw = match.groups()
                labels = dict(PROM_LABEL.findall(labels_raw))
                if labels.get(self.uuid_label) != self.uuid or any(labels.get(k) != v for k, v in self.labels.items()):
                    continue
                if any(labels.get(k) for k in ("GPU_I_ID", "GPU_I_PROFILE", "MIG_UUID")):
                    continue
                # Ambiguous duplicate gauges (e.g. from different jobs) have no device-level attribution.
                if name in selected:
                    selected[name] = (None, None)
                    continue
                value = float(raw)
                if not math.isfinite(value) or value < 0:
                    value = None
                bounds = tuple(labels.get(k, "") for k in self.window)
                valid_window = all(re.fullmatch(r"[0-9]+", x) for x in bounds) and int(bounds[0]) < int(bounds[1])
                selected[name] = (value, bounds if valid_window else None)
        return selected

    def read(self):
        gauges = self.scrape()
        result = {}
        windows = {}
        series_windows = {}
        for n, (key, _, _) in self.dcgm.items():
            value, pair = gauges.get(n, (None, None))
            result[key] = 100 * value if value is not None and value <= 1 else None
            if pair is not None:
                series_windows[key] = pair
        for role, spec in self.rates.items():
            _, key, _, _, scale = RATE_FIELDS[role]
            value, pair = gauges.get(spec["metric"], (None, None))
            result[key] = None if value is None else value / scale
            windows[role] = pair
            series_windows[key] = pair
        if {"hbm_read", "hbm_write"} <= self.rates.keys():
            pair = windows["hbm_read"]
            read, write = result["hbm_read_gbs"], result["hbm_write_gbs"]
            matched = pair is not None and windows["hbm_write"] == pair
            total = read + write if matched and None not in (read, write) else None
            result["hbm_total_gbs"] = total
            series_windows["hbm_total_gbs"] = pair if matched else None
            if "flops" in self.rates:
                flops = result["compute_tflops"]
                result["flop_per_byte"] = (flops * 1000 / total
                                           if total and windows["flops"] == pair and flops is not None else None)
                series_windows["flop_per_byte"] = pair if matched and windows["flops"] == pair else None
        # Polling faster than an exporter can return the same counter window repeatedly.
        # Keep a point for the first observation only. Never deduplicate by value alone.
        repeated = []
        for key, pair in series_windows.items():
            if pair is None or result[key] is None:
                continue
            previous = self.last_published_window.get(key)
            if previous is not None and int(pair[1]) <= int(previous[1]):
                result[key] = None
                repeated.append(key)
            else:
                self.last_published_window[key] = pair
        return result, series_windows, repeated


def jsonline(stream, **record):
    stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", required=True, help="physical NVML index or GPU UUID")
    p.add_argument("--interval", type=float, default=0.5, help="poll interval in seconds")
    p.add_argument("--pcie", action="store_true", help="record NVML PCIe RX and TX throughput in native KB/s")
    p.add_argument("--output", type=Path, required=True, help="new JSONL file")
    p.add_argument("--duration", type=float, help="duration in seconds; default until SIGINT/SIGTERM")
    p.add_argument("--exporter-url", "--dcgm-url", help="optional Prometheus metrics endpoint for this GPU")
    p.add_argument("--rates-config", type=Path, help="optional hardware rate gauge mapping JSON for exporter-url")
    args = p.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0 or (args.duration is not None and
            (not math.isfinite(args.duration) or args.duration <= 0)):
        p.error("interval and duration must be positive finite seconds")
    device = MultiDevice(args.gpu)
    if args.rates_config and not args.exporter_url:
        p.error("--rates-config requires --exporter-url")
    config = json.loads(args.rates_config.read_text(encoding="utf-8")) if args.rates_config else {}
    exporter = Exporter(args.exporter_url, config, device.uuid, max(0.2, args.interval)) if args.exporter_url else None
    metrics = METRICS + (PCIE_METRICS if args.pcie else []) + (exporter.metrics if exporter else [])
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    interval_ns = max(1, round(args.interval * 1e9))
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    header_extra = {}
    if len(device.uuids) > 1:
        header_extra["gpu_uuids"] = device.uuids
        header_extra["gpu_count"] = len(device.uuids)
    try:
        with args.output.open("x", encoding="utf-8", buffering=1) as stream:
            jsonline(stream, type="header", format_version=1, hostname=socket.gethostname(),
                     boot_id=boot_id, gpu_uuid=device.uuid, gpu_name=device.name,
                     driver_version=device.driver, interval_ns=interval_ns, pid=os.getpid(), metrics=metrics,
                     clock="host time.monotonic_ns, midpoint of sampling read",
                     source_window="NVML utilization uses the driver sampling window; repeated polls can see one window.",
                     **header_extra)
            start = target = time.monotonic_ns()
            deadline = None if args.duration is None else start + round(args.duration * 1e9)
            count = 0
            while not stop.is_set():
                a = time.monotonic_ns()
                values, per_gpu = device.read_all(with_pcie=args.pcie)
                extra = {"per_gpu": per_gpu} if per_gpu is not None else {}
                if exporter:
                    try:
                        measured, windows, repeated = exporter.read()
                        values.update(measured)
                        if windows:
                            extra["exporter_windows_ns"] = windows
                        if repeated:
                            extra["unchanged_or_stale_exporter_windows"] = repeated
                    except (OSError, URLError, ValueError) as error:
                        values.update({m["id"]: None for m in exporter.metrics})
                        extra["exporter_error"] = str(error)
                b = time.monotonic_ns()
                jsonline(stream, type="sample", monotonic_ns=(a+b)//2, read_duration_ns=b-a, values=values, **extra)
                count += 1
                target += interval_ns * max(1, (b-target)//interval_ns + 1)
                if deadline is not None and target >= deadline:
                    break
                stop.wait(max(0, (target-time.monotonic_ns())/1e9))
            jsonline(stream, type="end", monotonic_ns=time.monotonic_ns(), count=count)
    finally:
        device.lib.nvmlShutdown()


if __name__ == "__main__":
    main()
