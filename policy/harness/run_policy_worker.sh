#!/usr/bin/env bash
# Unified Single-GPU Policy Evaluation Worker for `/XYAIFS00/.../replays/qwen3.6/policy`
# Engine: vllm (0.34.0) | Model: Qwen3.6-35B-A3B
# Usage:
#   benchctl run --by hitsz_miaozhang_1 --desc "policy_duru_..." -- \
#     bash run_policy_worker.sh <M0|M1|M2|M3|M5|M6> <duru|duru_router_only|duru_sched_only|duru_adm_only> [VAR1 ...]
set -euo pipefail

export PYTHONUNBUFFERED=1
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export OPENBLAS_NUM_THREADS=6
export NUMEXPR_MAX_THREADS=6
export RAYON_NUM_THREADS=6
export BENCH_BFCL_REQUEST_TIMEOUT=1800
export BENCH_M3P_CHAT_TIMEOUT_S=1800
export BENCH_MODEL_ID="Qwen3.6-35B-A3B"

SCEN_ARG="${1:?Usage: run_policy_worker.sh <M0|M1|M2|M3|M5|M6> <policy_key> [VAR1 ...]}"
POL_KEY="${2:?Usage: run_policy_worker.sh <M0|M1|M2|M3|M5|M6> <policy_key> [VAR1 ...]}"
shift 2

COLD_ROOT="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving"
REPO_ROOT="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/repos/agent_serving_benchmark"
PY_BIN="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/envs/thunderagent/bin/python"
TRAJ_V2="${COLD_ROOT}/new_trajectories_v034_qwen36_64k"
WARM_CACHE_TAR="${COLD_ROOT}/packages/warm_jit_cache_a800_sm80.tar.gz"

HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_ROOT="$(cd "${HARNESS_DIR}/.." && pwd)"
ARR_DIR="${POLICY_ROOT}/arrivals/${SCEN_ARG}"
RUNNER="${HARNESS_DIR}/run_l2_policy_replay_wrapper.py"
SHIM_DIR="${HARNESS_DIR}/m3p_sitecustomize"
MON_PY="${HARNESS_DIR}/cgroup_cpu_monitor.py"

case "${SCEN_ARG}" in
  M6)
    USE_TAC=0
    export SKIP_TAC_SEEDS=1
    TASK_TIMEOUT_S=2100
    DEFAULT_VARS=(M6P_T01 M6P_T02 M6P_T03)
    ;;
  M1)
    USE_TAC=1
    export TAC_MAX_LIVE_SLOTS=8
    TASK_TIMEOUT_S=2400
    DEFAULT_VARS=(M1D_T01 M1D_T02 M1D_T03)
    ;;
  M2)
    USE_TAC=1
    export TAC_MAX_LIVE_SLOTS=10
    TASK_TIMEOUT_S=2400
    DEFAULT_VARS=(M2P_T01 M2P_T02 M2P_T03)
    ;;
  M5)
    USE_TAC=0
    export SKIP_TAC_SEEDS=1
    TASK_TIMEOUT_S=3600
    DEFAULT_VARS=(M5V2_T01 M5V2_T02 M5V2_T03)
    ;;
  M0)
    USE_TAC=1
    export TAC_MAX_LIVE_SLOTS=12
    TASK_TIMEOUT_S=2700
    DEFAULT_VARS=(M0_T01 M0_T02 M0_T03)
    ;;
  M3)
    USE_TAC=1
    export TAC_MAX_LIVE_SLOTS=10
    TASK_TIMEOUT_S=3600
    DEFAULT_VARS=(M3P_T01 M3P_T02 M3P_T03)
    ;;
  *)
    echo "[ERROR] Unsupported SCEN_ARG: ${SCEN_ARG}" >&2
    exit 2
    ;;
esac

VARIANTS=("$@")
if [ "${#VARIANTS[@]}" -eq 0 ]; then
  VARIANTS=("${DEFAULT_VARS[@]}")
fi

# Enforce 6-core single-card CPU affinity with disjoint core slices across multi-pod motherboards
if [ "${POLICY_AFFINITY_LOCKED:-0}" != "1" ]; then
  TARGET_CPUS="$("${PY_BIN}" -c '
import os, socket
aff = sorted(os.sched_getaffinity(0))
if len(aff) > 6:
    h = socket.gethostname()
    off = 0
    if "11121824" in h or "14144424" in h:
        off = 12
    elif "14125335" in h:
        off = 24
    if off + 6 > len(aff):
        off = 0
    print(",".join(str(c) for c in aff[off : off + 6]))
' 2>/dev/null || true)"
  if [ -n "${TARGET_CPUS}" ]; then
    echo "[single-card-sim] Pinning process tree to 6 physical cores (${TARGET_CPUS})..."
    export POLICY_AFFINITY_LOCKED=1
    exec /usr/bin/taskset -c "${TARGET_CPUS}" "$0" "${SCEN_ARG}" "${POL_KEY}" "${VARIANTS[@]}"
  fi
fi

export PYTHONPATH="${SHIM_DIR}:${POLICY_ROOT}:${HARNESS_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

unset POLICY_KERNEL_SHIM_DIR DURU_VLLM_KERNEL_SCHED DURU_WORKER_FCFS_ONLY DURU_RUNTIME_PROOF_PATH DURU_GATEWAY_STATS_PATH DURU_SHM_PATH BENCH_STRICT_STORAGE_LAYOUT 2>/dev/null || true
EXTRA_VLLM_FLAGS=()

case "${POL_KEY}" in
  duru|duru_full)
    POLICY_SPEC="algorithms.duru.policy:DuruPolicy"
    DURU_MODE="duru_full"
    export DURU_VLLM_KERNEL_SCHED=1
    export DURU_WORKER_FCFS_ONLY=0
    export POLICY_KERNEL_SHIM_DIR="${POLICY_ROOT}/algorithms/duru/vllm_shim"
    EXTRA_VLLM_FLAGS=(--extra-engine-arg=--scheduling-policy --extra-engine-arg=priority)
    ;;
  duru_router_only)
    POLICY_SPEC="algorithms.duru.policy:DuruPolicy"
    DURU_MODE="duru_router_only"
    export DURU_VLLM_KERNEL_SCHED=1
    export DURU_WORKER_FCFS_ONLY=1
    export POLICY_KERNEL_SHIM_DIR="${POLICY_ROOT}/algorithms/duru/vllm_shim"
    EXTRA_VLLM_FLAGS=(--extra-engine-arg=--scheduling-policy --extra-engine-arg=priority)
    ;;
  duru_sched_only)
    POLICY_SPEC="algorithms.duru.policy:DuruPolicy"
    DURU_MODE="duru_sched_only"
    export DURU_VLLM_KERNEL_SCHED=1
    export DURU_WORKER_FCFS_ONLY=0
    export POLICY_KERNEL_SHIM_DIR="${POLICY_ROOT}/algorithms/duru/vllm_shim"
    EXTRA_VLLM_FLAGS=(--extra-engine-arg=--scheduling-policy --extra-engine-arg=priority)
    ;;
  duru_adm_only)
    POLICY_SPEC="algorithms.duru.policy:DuruPolicy"
    DURU_MODE="duru_adm_only"
    export DURU_VLLM_KERNEL_SCHED=1
    export DURU_WORKER_FCFS_ONLY=1
    export POLICY_KERNEL_SHIM_DIR="${POLICY_ROOT}/algorithms/duru/vllm_shim"
    EXTRA_VLLM_FLAGS=(--extra-engine-arg=--scheduling-policy --extra-engine-arg=priority)
    ;;
  *)
    echo "[ERROR] Unsupported POL_KEY: ${POL_KEY}" >&2
    exit 2
    ;;
esac

DURU_ALPHA="${DURU_ALPHA:-1.0}"
DURU_WS_RATIO="${DURU_WS_RATIO:-1.0}"
LUT_PATH="${POLICY_ROOT}/algorithms/duru/talone_lut_qwen36_a800.json"
if [ ! -f "${LUT_PATH}" ]; then
  echo "[CRITICAL] Missing calibrated standalone T_alone LUT: ${LUT_PATH}. Run calibrate_talone.py first!" >&2
  exit 5
fi
export DURU_TALONE_LUT_PATH="${LUT_PATH}"

GPU_IDX="${GPU_IDX:-0}"
BENCH_USER_ID="${BENCH_USER:-hitsz_miaozhang_1}"
HOST_SHORT="$(hostname)"

mkdir -p "${POLICY_ROOT}/runs/vllm/${POL_KEY}/${SCEN_ARG}/runs" \
  "${POLICY_ROOT}/_aux/failed/${POL_KEY}/${SCEN_ARG}" \
  "${POLICY_ROOT}/_aux/logs"

# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/env_nscc.sh"
unset BENCH_STRICT_STORAGE_LAYOUT 2>/dev/null || true
export CUDA_VISIBLE_DEVICES="${GPU_IDX}"
export BENCH_SOLO_PROFILES_PATH="${TRAJ_V2}/solo_profiles_6family_nscc_qwen36_v2.json"
unset BENCH_SWE_CORE_ID || true

CACHE_DIR="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/cache"
TRITON_MB=$(du -sm "${CACHE_DIR}/triton" 2>/dev/null | awk '{print $1}' || echo 0)
FI_MB=$(du -sm "${CACHE_DIR}/flashinfer" 2>/dev/null | awk '{print $1}' || echo 0)
if [ "${TRITON_MB:-0}" -lt 100 ] || [ "${FI_MB:-0}" -lt 10 ]; then
  if [ -f "${WARM_CACHE_TAR}" ]; then
    mkdir -p "${CACHE_DIR}"
    tar -xzf "${WARM_CACHE_TAR}" -C "${CACHE_DIR}"
  fi
fi

STAGED_SHM_SAB=0
INIT_AVAIL_ROOT_GB=$(df -BG /var/tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
SAB_VARTMP_SEED="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/seeds/sab/runtime-store-v3"
if [ "${INIT_AVAIL_ROOT_GB}" -ge 130 ]; then
  rm -rf /dev/shm/sab_store_v3 /dev/shm/sab_store_v3_m2p 2>/dev/null || true
  export BENCH_SAB_RUNTIME_STORE="${SAB_VARTMP_SEED}"
  WORK_BASE="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/tmp"
else
  WORK_BASE="/dev/shm"
  rm -rf /dev/shm/sab_store_v3_m2p 2>/dev/null || true
  if grep -q ',sab,' "${ARR_DIR}"/*_arrivals.csv 2>/dev/null; then
    if [ ! -d "/dev/shm/sab_store_v3/rootfs" ]; then
      rm -rf /dev/shm/sab_store_v3.tmp /dev/shm/sab_store_v3
      cp -a "${SAB_VARTMP_SEED}" /dev/shm/sab_store_v3.tmp
      mv /dev/shm/sab_store_v3.tmp /dev/shm/sab_store_v3
    fi
    STAGED_SHM_SAB=1
    export BENCH_SAB_RUNTIME_STORE="/dev/shm/sab_store_v3"
  else
    rm -rf /dev/shm/sab_store_v3 2>/dev/null || true
    export BENCH_SAB_RUNTIME_STORE="${SAB_VARTMP_SEED}"
  fi
fi

if [ "${USE_TAC}" -eq 1 ]; then
  bash "${REPO_ROOT}/scripts/mount_tac_seeds.sh" isolated
else
  bash "${REPO_ROOT}/scripts/mount_tac_seeds.sh" unmount all >/dev/null 2>&1 || true
fi

MODEL_PATH="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models/Qwen3.6-35B-A3B"
for CAND_MODEL in \
  "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/models/Qwen3.6-35B-A3B" \
  "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/local_models/Qwen3.6-35B-A3B"; do
  if [ -f "${CAND_MODEL}/model-00026-of-00026.safetensors" ] || [ -f "${CAND_MODEL}/config.json" ]; then
    if ls "${CAND_MODEL}"/*.safetensors >/dev/null 2>&1; then
      MODEL_PATH="${CAND_MODEL}"
      break
    fi
  fi
done
export DURU_MODEL_PATH="${MODEL_PATH}"

POLICY_CFG_JSON="{\"mode\":\"${DURU_MODE}\",\"alpha\":${DURU_ALPHA},\"working_set_budget_ratio\":${DURU_WS_RATIO},\"talone_lut_path\":\"${LUT_PATH}\",\"model_path\":\"${MODEL_PATH}\"}"

echo "[policy-worker:${HOST_SHORT}] Scen=${SCEN_ARG} | Pol=${POL_KEY} (${POLICY_SPEC}) | Model=${MODEL_PATH} | Targets=${VARIANTS[*]}"

CURRENT_SHM_DIR=""
CURRENT_DURU_SHM_FILE=""
CURRENT_CLAIM_DIR=""
MON_PID=""

cleanup_tac_slots() {
  pkill -TERM -f '[/]dev/shm/tac_t/' 2>/dev/null || true
  pkill -TERM -f '[a]pache2 -DFOREGROUND' 2>/dev/null || true
  pkill -TERM -f 'seed_redi[s]/opt/redis-stack/bin/redis-server' 2>/dev/null || true
  sleep 1
  pkill -9 -f '[/]dev/shm/tac_t/' 2>/dev/null || true
  pkill -9 -f '[a]pache2 -DFOREGROUND' 2>/dev/null || true
  pkill -9 -f 'seed_redi[s]/opt/redis-stack/bin/redis-server' 2>/dev/null || true
  rm -rf /dev/shm/tac_t 2>/dev/null || true
}

cleanup_procs_and_scratch() {
  if [ -n "${MON_PID:-}" ]; then
    kill -TERM "${MON_PID}" 2>/dev/null || true
    wait "${MON_PID}" 2>/dev/null || true
    MON_PID=""
  fi
  pkill -TERM -f '[s]glang\.srt|[s]glang::|[v]llm\.entrypoints|[V]LLM::EngineCore|[b]ench\.gateway|tensorrt_llm\.commands\.serve|trtllmWorker|[l]mdeploy.*api_server' 2>/dev/null || true
  sleep 1
  pkill -9 -f '[s]glang\.srt|[s]glang::|[v]llm\.entrypoints|[V]LLM::EngineCore|[b]ench\.gateway|tensorrt_llm\.commands\.serve|trtllmWorker|[l]mdeploy.*api_server' 2>/dev/null || true
  cleanup_tac_slots
  if [ -n "${CURRENT_SHM_DIR:-}" ] && [ -d "${CURRENT_SHM_DIR}" ]; then
    unshare -Ur --map-auto rm -rf "${CURRENT_SHM_DIR}" 2>/dev/null || rm -rf "${CURRENT_SHM_DIR}" || true
    CURRENT_SHM_DIR=""
  fi
  if [ -n "${CURRENT_DURU_SHM_FILE:-}" ] && [ -f "${CURRENT_DURU_SHM_FILE}" ]; then
    rm -f "${CURRENT_DURU_SHM_FILE}" || true
    CURRENT_DURU_SHM_FILE=""
  fi
  rm -rf /dev/shm/r_pol_* /dev/shm/duru_state_* /dev/shm/swe_shm_* /var/tmp/hitsz_miaozhang_1/agent_serving_rt/tmp/r_pol_* 2>/dev/null || true
}

cleanup_on_exit() {
  if [ -n "${CURRENT_CLAIM_DIR:-}" ] && [ -d "${CURRENT_CLAIM_DIR}" ]; then
    rm -rf "${CURRENT_CLAIM_DIR}" || true
    CURRENT_CLAIM_DIR=""
  fi
  cleanup_procs_and_scratch
  if [ "${STAGED_SHM_SAB:-0}" = "1" ]; then
    rm -rf /dev/shm/sab_store_v3 2>/dev/null || true
  fi
}
trap cleanup_on_exit EXIT INT TERM

check_safety_watermarks() {
  local tag="$1"
  local avail_root_gb avail_shm_gb
  avail_root_gb=$(df -BG /var/tmp | awk 'NR==2 {gsub("G","",$4); print $4}')
  avail_shm_gb=$(df -BG /dev/shm | awk 'NR==2 {gsub("G","",$4); print $4}')
  if [ "${avail_root_gb}" -le 75 ]; then
    echo "[CRITICAL-DISK-GUARD] (${tag}) /var/tmp avail=${avail_root_gb}G <= 75G! Aborting." >&2
    exit 3
  fi
  local nonrec_gb tot_mem_gb
  read -r nonrec_gb tot_mem_gb < <("${PY_BIN}" -c '
import os
st = {}
for p in ("/sys/fs/cgroup/memory.stat", "/sys/fs/cgroup/memory/memory.stat"):
    if os.path.exists(p):
        for ln in open(p):
            parts = ln.split()
            if len(parts) >= 2:
                st[parts[0]] = int(parts[1])
        break
nonrec = (st.get("anon", 0) + st.get("shmem", 0) + st.get("slab", 0)) // (1024**3)
tot = int(open("/sys/fs/cgroup/memory.current").read().strip()) // (1024**3) if os.path.exists("/sys/fs/cgroup/memory.current") else nonrec
print(f"{nonrec} {tot}")
')
  echo "[GUARDRAIL] (${tag}) /var/tmp avail=${avail_root_gb}G | /dev/shm avail=${avail_shm_gb}G | nonrec_RAM=${nonrec_gb}G (total_incl_pagecache=${tot_mem_gb}G / 120G)"
  if [ "${nonrec_gb}" -ge 45 ]; then
    echo "[CRITICAL-RAM-GUARD] (${tag}) Idle non-reclaimable RAM=${nonrec_gb}G >= 45G! Aborting." >&2
    exit 4
  fi
}

check_gate() {
  local exp_dir="$1"
  local src_csv="$2"
  "${PY_BIN}" - "${exp_dir}" "${src_csv}" <<'PYEOF'
import hashlib, json, os, sys
from pathlib import Path

d = Path(sys.argv[1])
src_csv = Path(sys.argv[2])

# Gate 4: SHA-256 arrival table match
run_csv = d / "arrivals.csv"
if not run_csv.is_file():
    print(f"[gate] MISSING arrivals.csv in {d}", file=sys.stderr)
    sys.exit(14)
h_src = hashlib.sha256(src_csv.read_bytes()).hexdigest()
h_run = hashlib.sha256(run_csv.read_bytes()).hexdigest()
if h_src != h_run:
    print(f"[gate-CRITICAL] arrivals.csv SHA mismatch: {h_src} != {h_run}", file=sys.stderr)
    sys.exit(15)

# Gate 3: 4-way ledger audit + direct data-path-audit.json inspection (fixes Codex P1-14!)
s_p = d / "multi-engine-replay-summary.json"
dpa_p = d / "data-path-audit.json"
if not s_p.is_file() or not dpa_p.is_file():
    print(f"[gate] MISSING summary or data-path-audit.json in {d}", file=sys.stderr)
    sys.exit(10)

s = json.loads(s_p.read_text(encoding="utf-8"))
dpa = json.loads(dpa_p.read_text(encoding="utf-8"))
wra = s.get("worker_replay_audit") or {}
audit_ok = bool(s.get("audit_passed")) and bool(dpa.get("audit_passed", True))
raw_od = wra.get("output_len_drift_reqs")
if raw_od is None:
    raw_od = wra.get("output_token_drift_mismatches", 0)
od = len(raw_od) if isinstance(raw_od, list) else int(raw_od or 0)
fb = int(wra.get("replay_moe_fallback_rows") or 0)
inc = dpa.get("incomplete_or_failed_requests") or []
unattr = dpa.get("unattributed_worker_request_ids") or []
prom_ok = dpa.get("prometheus_counter_match") is not False

print(f"[gate] {d.name}: audit={audit_ok} drift={od} fb={fb} inc={len(inc)} unattr={len(unattr)} prom={prom_ok} sha={h_run[:12]}")
if not (audit_ok and od == 0 and fb == 0 and len(inc) == 0 and len(unattr) == 0 and prom_ok):
    sys.exit(11)

# Gate 2: Mandatory Duru Runtime Kernel Proof & Gateway Stats verification
if os.environ.get("DURU_VLLM_KERNEL_SCHED", "0") == "1":
    kp = d / "duru-runtime-proof.json"
    gp = d / "duru-gateway-stats.json"
    if not kp.is_file():
        print(f"[gate-CRITICAL] MISSING duru-runtime-proof.json in {d} (kernel shim did NOT load!)", file=sys.stderr)
        sys.exit(12)
    if not gp.is_file():
        print(f"[gate-CRITICAL] MISSING duru-gateway-stats.json in {d}!", file=sys.stderr)
        sys.exit(16)
    kd = json.loads(kp.read_text(encoding="utf-8"))
    gd = json.loads(gp.read_text(encoding="utf-8"))
    steps = int(kd.get("schedule_steps") or 0)
    reqs = int(gd.get("total_requests_arrived") or 0)
    print(
        f"[gate-duru-proof] {d.name}: pid={kd.get('hook_pid')} steps={steps} "
        f"reorders={kd.get('waiting_reorder_steps')} shm_reads={kd.get('shm_live_score_reads')} "
        f"backfill_defers={kd.get('kv_backfill_defer_steps')} | "
        f"gw_reqs={reqs} norm_adm={gd.get('normal_budget_admissions')} "
        f"exc_adm={gd.get('exception_force_admissions')} bf_adm={gd.get('backfill_admissions')} "
        f"pauses={gd.get('tool_phase_pauses')} tok_mae={gd.get('prompt_tok_mae')}"
    )
    if not (kd.get("hook_active") is True and steps > 0 and reqs > 0):
        print(f"[gate-CRITICAL] Invalid Duru proof counters: kd={kd}, gd={gd}", file=sys.stderr)
        sys.exit(13)
PYEOF
}

run_one_table() {
  local V="$1"
  local VL="$(echo "${V}" | tr '[:upper:]' '[:lower:]')"
  local CSV="${ARR_DIR}/${V}_arrivals.csv"
  local META="${ARR_DIR}/${V}_arrivals_meta.json"
  local RUN_ID="${POL_KEY}-live-vllm-${VL}"
  local EXP_DIR="${POLICY_ROOT}/runs/vllm/${POL_KEY}/${SCEN_ARG}/runs/${RUN_ID}"

  if [ ! -f "${CSV}" ]; then
    echo "[ERROR] Missing arrivals CSV: ${CSV}" >&2
    return 1
  fi

  if [ -f "${EXP_DIR}/multi-engine-replay-summary.json" ] && [ -f "${EXP_DIR}/duru-runtime-proof.json" ]; then
    if check_gate "${EXP_DIR}" "${CSV}" >/dev/null 2>&1; then
      echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] SKIP (already completed and passed all 5 gates)"
      return 0
    fi
  fi

  local claim_dir="${EXP_DIR}.claim_lock"
  if ! mkdir "${claim_dir}" 2>/dev/null; then
    local owner
    owner="$(cat "${claim_dir}/owner.txt" 2>/dev/null || echo 'unknown')"
    echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] SKIP (claimed by ${owner})"
    return 0
  fi
  CURRENT_CLAIM_DIR="${claim_dir}"
  echo "${HOST_SHORT} pid=$$ utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${claim_dir}/owner.txt"

  cleanup_procs_and_scratch
  check_safety_watermarks "pre-${SCEN_ARG}-${POL_KEY}-${V}"

  local SHM_DIR="${WORK_BASE}/r_pol_${SCEN_ARG}_${POL_KEY}_${VL}_g${GPU_IDX}"
  rm -rf "${SHM_DIR}"
  mkdir -p "$(dirname "${SHM_DIR}")"
  CURRENT_SHM_DIR="${SHM_DIR}"

  CURRENT_DURU_SHM_FILE="/dev/shm/duru_state_${SCEN_ARG}_${POL_KEY}_${VL}_g${GPU_IDX}.bin"
  rm -f "${CURRENT_DURU_SHM_FILE}"

  rm -rf "${EXP_DIR}"
  mkdir -p "${EXP_DIR}"
  cp -f "${CSV}" "${EXP_DIR}/arrivals.csv"
  if [ -f "${META}" ]; then
    cp -f "${META}" "${EXP_DIR}/arrivals_meta.json"
  fi

  export DURU_SHM_PATH="${CURRENT_DURU_SHM_FILE}"
  export DURU_RUNTIME_PROOF_PATH="${EXP_DIR}/duru-runtime-proof.json"
  export DURU_GATEWAY_STATS_PATH="${EXP_DIR}/duru-gateway-stats.json"

  echo ""
  echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] START $(date -u +%Y-%m-%dT%H:%M:%SZ) | work_dir=${SHM_DIR} -> ${EXP_DIR}"

  if [ -f "${MON_PY}" ]; then
    "${PY_BIN}" "${MON_PY}" "${EXP_DIR}/cgroup-cpu-samples.jsonl" 1.0 &
    MON_PID=$!
  fi

  local t0 t1 elapsed rc
  t0=$(date +%s)

  set +e
  timeout --signal=TERM --kill-after=45 4500 \
    "${PY_BIN}" "${RUNNER}" \
      --user "${BENCH_USER_ID}" \
      --engine "vllm" \
      --scenario "${SCEN_ARG}" \
      --replay-mode replay_moe \
      --tool-exec-mode live \
      --prompt-replay-mode live \
      --tac-shared-mode live \
      --model-id "Qwen3.6-35B-A3B" \
      --model-path "${MODEL_PATH}" \
      --traj-root "${TRAJ_V2}" \
      --arrivals-csv "${CSV}" \
      --policy "${POLICY_SPEC}" \
      --policy-config "${POLICY_CFG_JSON}" \
      --max-num-seqs 48 \
      --max-num-batched-tokens 8192 \
      --task-timeout-s "${TASK_TIMEOUT_S}" \
      --prepare-workers 4 \
      --keep-raw-traces \
      --gpu "${GPU_IDX}" \
      --shm-work-dir "${SHM_DIR}" \
      --export-dir "${EXP_DIR}" \
      "${EXTRA_VLLM_FLAGS[@]}" \
      --out-json "${EXP_DIR}/cli_result.json"
  rc=$?
  set -e

  t1=$(date +%s)
  elapsed=$((t1 - t0))
  cleanup_procs_and_scratch

  if [ "${rc}" -eq 0 ] && check_gate "${EXP_DIR}" "${CSV}"; then
    rm -rf "${claim_dir}" || true
    CURRENT_CLAIM_DIR=""
    echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] COMPLETED PASS in ${elapsed}s"
    return 0
  else
    local fail_dst="${POLICY_ROOT}/_aux/failed/${POL_KEY}/${SCEN_ARG}/${RUN_ID}_$(date -u +%H%M%S)"
    mkdir -p "$(dirname "${fail_dst}")"
    mv "${EXP_DIR}" "${fail_dst}" 2>/dev/null || true
    rm -rf "${claim_dir}" || true
    CURRENT_CLAIM_DIR=""
    echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] FAILED (rc=${rc}, elapsed=${elapsed}s) -> ${fail_dst}" >&2
    return 1
  fi
}

FAILS=0
for V in "${VARIANTS[@]}"; do
  if ! run_one_table "${V}"; then
    FAILS=$((FAILS + 1))
  fi
done

echo "=== [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}] ALL REQUESTED TABLES FINISHED $(date -u +%Y-%m-%dT%H:%M:%SZ) (fails=${FAILS}) ==="
exit "${FAILS}"
