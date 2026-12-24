#!/bin/bash
set -eu
probe_dir=$(cd "$(dirname "$0")" && pwd)
cd "${1:?pass a fresh run directory}"
if [ -e gpu-worker-steps.jsonl ] || [ -e http-requests.jsonl ]; then exit 2; fi
# The run manifest is the only opt-in for a first-request rendezvous.
# Serving may start alongside native environment preparation, before a manifest exists.
export AGENT_INITIAL_REQUESTS
AGENT_INITIAL_REQUESTS=$(python3 - <<'PY'
import json
from pathlib import Path
manifest = Path("manifest.json")
count = json.loads(manifest.read_text()).get("initial_gate", 0) if manifest.is_file() else 0
if type(count) is not int or count < 0:
    raise ValueError("initial_gate must be a nonnegative integer")
print(count)
PY
)
rt_root="${BENCH_RUNTIME_ROOT:-/var/tmp/${USER:-hitsz_miaozhang_1}/agent_serving_rt}"
envdir="${BENCH_CONDA_ENV_DIR:-${BENCH_ENVS_ROOT:-$rt_root/envs}/thunderagent}"
model="${BENCH_MODEL_PATH:-${BENCH_HOME:-$rt_root/hot_bench}/models/Qwen3.6-35B-A3B}"
if [ -d "$envdir/lib/python3.11/site-packages/nvidia/cu13" ]; then
    export CUDA_HOME="$envdir/lib/python3.11/site-packages/nvidia/cu13"
    export PATH="$CUDA_HOME/bin:$envdir/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
else
    export PATH="$envdir/bin:$PATH"
fi
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -n 1 | tr -d '[:space:]')
    export CUDA_VISIBLE_DEVICES
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="${BENCH_XDG_CACHE_HOME:-$rt_root/cache}"
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits > gpu-initial.csv
awk -F, 'NF!=3 || $3>500 {bad=1} END {exit (bad || NR!=1)}' gpu-initial.csv
python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",18120));s.close()'
printf '{"initial_gate":%s}\n' "$AGENT_INITIAL_REQUESTS" > serving-policy.json
echo "$$" >serve.pid
export AGENT_HTTP_TRACE="$PWD/http-requests.jsonl"
export PYTHONPATH="$probe_dir${PYTHONPATH:+:$PYTHONPATH}"
export AGENT_BATCH_TRACE="$PWD/gpu-worker-steps.jsonl"
extra_util=()
if [ -n "${VLLM_GPU_MEMORY_UTILIZATION:-}" ]; then
    extra_util=(--gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION")
fi
exec "$envdir/bin/vllm" serve "$model" --served-model-name Qwen3.6-35B-A3B \
    --host 127.0.0.1 --port 18120 --dtype bfloat16 --language-model-only --max-model-len 32768 \
    "${extra_util[@]}" --worker-cls serving_batch_worker.BatchTraceWorker --middleware serving_probe.ChatTiming \
    --enable-force-include-usage --enable-prefix-caching --max-num-seqs 48 --max-num-batched-tokens 8192 \
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --enable-per-request-metrics >vllm.log 2>&1
