#!/usr/bin/env bash
# Hardened Scheme-A Ablation Worker for `replays/qwen3.6/ablations/jitserve_policy_v1`
# Engine: vllm (0.34.0) | Model: Qwen3.6-35B-A3B | Policies: jitserve, edf, las
# Usage:
#   benchctl run --by hitsz_miaozhang_1 --desc "jitserve_abl_..." -- \
#     bash run_jitserve_ablation_worker.sh <M0|M1|M3|M5|M6> <jitserve|edf|las> [VAR1 VAR2 VAR3]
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

SCEN_ARG="${1:?Usage: run_jitserve_ablation_worker.sh <M0|M1|M3|M5|M6> <jitserve|edf|las> [VAR1 ...]}"
POL_KEY="${2:?Usage: run_jitserve_ablation_worker.sh <M0|M1|M3|M5|M6> <jitserve|edf|las> [VAR1 ...]}"
shift 2

COLD_ROOT="/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving"
REPO_ROOT="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/repos/agent_serving_benchmark"
PY_BIN="/var/tmp/hitsz_miaozhang_1/agent_serving_rt/envs/thunderagent/bin/python"
TRAJ_V2="${COLD_ROOT}/new_trajectories_v034_qwen36_64k"
WARM_CACHE_TAR="${COLD_ROOT}/packages/warm_jit_cache_a800_sm80.tar.gz"

case "${POL_KEY}" in
  jitserve|jitserve_v2|jitserve_vanilla|jit_no_qrf|jit_no_graph|jit_no_cliff|jit_no_group)
    POLICY_SPEC="jitserve_ext.policy:JITServePolicy"
    ;;
  jit_urgent_edf)
    POLICY_SPEC="jitserve_ext.policy:UrgentEDFKernelPolicy"
    ;;
  edf)
    POLICY_SPEC="jitserve_ext.policy:EDFPolicy"
    ;;
  las)
    POLICY_SPEC="jitserve_ext.policy:LASPolicy"
    ;;
  fcfs_gated)
    POLICY_SPEC="jitserve_ext.policy:FCFSGatedPolicy"
    ;;
  *)
    echo "[ERROR] Unsupported policy key: ${POL_KEY}" >&2
    exit 2
    ;;
esac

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
    DEFAULT_VARS=(M2P_T01 M2P_T02)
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
if [ "${JITSERVE_AFFINITY_LOCKED:-0}" != "1" ]; then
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
    export JITSERVE_AFFINITY_LOCKED=1
    exec /usr/bin/taskset -c "${TARGET_CPUS}" "$0" "${SCEN_ARG}" "${POL_KEY}" "${VARIANTS[@]}"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ARR_DIR="${EXP_ROOT}/arrivals/${SCEN_ARG}"
RUNNER="${SCRIPT_DIR}/run_m3p_l2_replay_wrapper.py"
SHIM_DIR="${SCRIPT_DIR}/m3p_sitecustomize"
JITS_SHIM_DIR="${SCRIPT_DIR}/jitserve_vllm_shim"
MON_PY="${SCRIPT_DIR}/cgroup_cpu_monitor.py"
export PYTHONPATH="${SHIM_DIR}:${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

INJECT_PRIO_BOOL="false"
GW_PASSTHROUGH_BOOL="false"
ENABLE_TRACKER_BOOL="true"
CUTOFF_P_VAL="0.85"
ADAPTIVE_P_BOOL="true"
DISABLE_QRF_BOOL="false"
DISABLE_GRAPH_BOOL="false"
DISABLE_CLIFF_BOOL="false"
unset JITSERVE_VLLM_KERNEL_SCHED JITSERVE_ABL_NO_CLIFF JITSERVE_ABL_NO_GROUP 2>/dev/null || true
EXTRA_VLLM_FLAGS=()

if { [ "${POL_KEY}" = "jitserve" ] || [ "${POL_KEY}" = "jitserve_v2" ] || [ "${POL_KEY}" = "jitserve_vanilla" ] || \
     [ "${POL_KEY}" = "jit_urgent_edf" ] || [ "${POL_KEY}" = "jit_no_qrf" ] || [ "${POL_KEY}" = "jit_no_graph" ] || \
     [ "${POL_KEY}" = "jit_no_cliff" ] || [ "${POL_KEY}" = "jit_no_group" ] || [ "${JITSERVE_INJECT_VLLM_PRIO:-0}" = "1" ]; } && \
   [ "${JITSERVE_STATIC_LEGACY:-0}" != "1" ]; then
  INJECT_PRIO_BOOL="true"
  GW_PASSTHROUGH_BOOL="true"
  # 100% symmetric chunked-prefill engine config with vLLM NoOp baseline (NO `--long-prefill-token-threshold 4352`!)
  EXTRA_VLLM_FLAGS=(
    --extra-engine-arg=--scheduling-policy
    --extra-engine-arg=priority
  )
  if [ "${POL_KEY}" = "jit_urgent_edf" ]; then
    export JITSERVE_VLLM_KERNEL_SCHED=0
    ENABLE_TRACKER_BOOL="false"
    DISABLE_QRF_BOOL="true"
    DISABLE_GRAPH_BOOL="true"
  else
    export JITSERVE_VLLM_KERNEL_SCHED=1
    export PYTHONPATH="${JITS_SHIM_DIR}:${PYTHONPATH}"
    case "${POL_KEY}" in
      jit_no_qrf)
        DISABLE_QRF_BOOL="true"
        ENABLE_TRACKER_BOOL="false"
        ;;
      jit_no_graph)
        DISABLE_GRAPH_BOOL="true"
        ;;
      jit_no_cliff)
        DISABLE_CLIFF_BOOL="true"
        export JITSERVE_ABL_NO_CLIFF=1
        ;;
      jit_no_group)
        CUTOFF_P_VAL="1.0"
        ADAPTIVE_P_BOOL="false"
        export JITSERVE_ABL_NO_GROUP=1
        ;;
    esac
  fi
fi

POLICY_CFG_JSON="{\"frame_ms\":80.0,\"batch_size\":32,\"max_batch_size\":48,\"gateway_passthrough\":${GW_PASSTHROUGH_BOOL},\"kv_elastic_admission\":false,\"inject_vllm_priority\":${INJECT_PRIO_BOOL},\"enable_slo_tracker\":${ENABLE_TRACKER_BOOL},\"cutoff_p\":${CUTOFF_P_VAL},\"adaptive_p\":${ADAPTIVE_P_BOOL},\"penalty_factor\":100.0,\"aging_delta\":0.0,\"goodput_mode\":\"token\",\"disable_qrf\":${DISABLE_QRF_BOOL},\"disable_pattern_graph\":${DISABLE_GRAPH_BOOL},\"disable_cliff_abandon\":${DISABLE_CLIFF_BOOL}}"

GPU_IDX="${GPU_IDX:-0}"
BENCH_USER_ID="${BENCH_USER:-hitsz_miaozhang_1}"
HOST_SHORT="$(hostname)"

mkdir -p "${EXP_ROOT}/vllm/${SCEN_ARG}/runs" \
  "${EXP_ROOT}/vllm/${SCEN_ARG}/_aux/failed" \
  "${EXP_ROOT}/_aux/logs"

# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/env_nscc.sh"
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
echo "[jitserve-worker:${HOST_SHORT}] Scen=${SCEN_ARG} | Pol=${POL_KEY} (${POLICY_SPEC}) | Model=${MODEL_PATH} | Targets=${VARIANTS[*]}"

CURRENT_SHM_DIR=""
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
  rm -rf /dev/shm/r_jits_* /dev/shm/swe_shm_* /var/tmp/hitsz_miaozhang_1/agent_serving_rt/tmp/r_jits_* 2>/dev/null || true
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
  "${PY_BIN}" - "${exp_dir}" <<'PYEOF'
import json, os, sys
from pathlib import Path

d = Path(sys.argv[1])
s_p = d / "multi-engine-replay-summary.json"
if not s_p.is_file():
    print(f"[gate] MISSING summary in {d}", file=sys.stderr)
    sys.exit(10)
s = json.loads(s_p.read_text(encoding="utf-8"))
audit = s.get("data_audit") or {}
wra = s.get("worker_replay_audit") or {}
audit_ok = bool(s.get("audit_passed"))
raw_od = wra.get("output_len_drift_reqs")
if raw_od is None:
    raw_od = wra.get("output_token_drift_mismatches", 0)
od = len(raw_od) if isinstance(raw_od, list) else int(raw_od or 0)
fb = int(wra.get("replay_moe_fallback_rows") or 0)
err = len(audit.get("incomplete_or_failed_requests") or [])
print(f"[gate] {d.name}: audit={audit_ok} drift={od} fb={fb} err={err}")
if not (audit_ok and od == 0 and fb == 0 and err == 0):
    sys.exit(11)

if os.environ.get("JITSERVE_VLLM_KERNEL_SCHED", "0") == "1":
    kp = d / "jitserve-kernel-hook-proof.json"
    if not kp.is_file():
        print(f"[gate-CRITICAL] MISSING jitserve-kernel-hook-proof.json in {d} (kernel shim did NOT load!)", file=sys.stderr)
        sys.exit(12)
    kd = json.loads(kp.read_text(encoding="utf-8"))
    steps = int(kd.get("schedule_steps") or 0)
    print(
        f"[gate-kernel-proof] {d.name}: pid={kd.get('hook_pid')} steps={steps} "
        f"capped={kd.get('window_capped_steps')} grouped={kd.get('gmax_grouped_steps')} "
        f"demotions={kd.get('recheck_demotions')} paused={kd.get('doomed_paused_steps')} "
        f"p_updates={kd.get('cutoff_p_updates')} no_cliff={kd.get('abl_no_cliff')} no_group={kd.get('abl_no_group')}"
    )
    if not (kd.get("hook_active") is True and steps > 0):
        print(f"[gate-CRITICAL] Invalid kernel hook proof in {kp}: {kd}", file=sys.stderr)
        sys.exit(13)
PYEOF
}

run_one_table() {
  local V="$1"
  local VL="$(echo "${V}" | tr '[:upper:]' '[:lower:]')"
  local CSV="${ARR_DIR}/${V}_arrivals.csv"
  local META="${ARR_DIR}/${V}_arrivals_meta.json"
  local RUN_ID="${POL_KEY}-live-vllm-${VL}"
  local EXP_DIR="${EXP_ROOT}/vllm/${SCEN_ARG}/runs/${RUN_ID}"

  if [ -f "${EXP_DIR}/multi-engine-replay-summary.json" ]; then
    local prev_ok
    prev_ok=$("${PY_BIN}" -c "import json; d=json.load(open('${EXP_DIR}/multi-engine-replay-summary.json')); print('1' if d.get('audit_passed') else '0')" 2>/dev/null || echo "0")
    if [ "${prev_ok}" = "1" ]; then
      echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] SKIP (already completed with audit_passed=True)"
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

  local SHM_DIR="${WORK_BASE}/r_jits_${SCEN_ARG}_${POL_KEY}_${VL}_g${GPU_IDX}"
  rm -rf "${SHM_DIR}"
  mkdir -p "$(dirname "${SHM_DIR}")"
  CURRENT_SHM_DIR="${SHM_DIR}"

  rm -rf "${EXP_DIR}"
  mkdir -p "${EXP_DIR}"
  cp -f "${CSV}" "${EXP_DIR}/arrivals.csv"
  if [ -f "${META}" ]; then
    cp -f "${META}" "${EXP_DIR}/arrivals_meta.json"
  fi

  echo ""
  echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] START $(date -u +%Y-%m-%dT%H:%M:%SZ) | work_dir=${SHM_DIR} -> ${EXP_DIR}"

  if [ -f "${MON_PY}" ]; then
    "${PY_BIN}" "${MON_PY}" "${EXP_DIR}/cgroup-cpu-samples.jsonl" 1.0 &
    MON_PID=$!
  fi

  local t0 t1 elapsed rc
  t0=$(date +%s)
  if [ "${JITSERVE_VLLM_KERNEL_SCHED:-0}" = "1" ]; then
    export JITSERVE_KERNEL_PROOF_PATH="${EXP_DIR}/jitserve-kernel-hook-proof.json"
  else
    unset JITSERVE_KERNEL_PROOF_PATH 2>/dev/null || true
  fi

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
      --replay-model qwen3.6 \
      --replay-category ablations \
      --replay-exp jitserve_policy_v1 \
      --replay-scenario-subdir "${SCEN_ARG}" \
      --run-id "${RUN_ID}" \
      --strict-storage-layout \
      "${EXTRA_VLLM_FLAGS[@]}" \
      --out-json "${EXP_DIR}/cli_result.json"
  rc=$?
  set -e

  t1=$(date +%s)
  elapsed=$((t1 - t0))
  cleanup_procs_and_scratch

  if [ "${rc}" -eq 0 ] && check_gate "${EXP_DIR}"; then
    rm -rf "${claim_dir}" || true
    CURRENT_CLAIM_DIR=""
    echo ">>> [${HOST_SHORT}][${SCEN_ARG}/${POL_KEY}/${V}] COMPLETED PASS in ${elapsed}s"
    return 0
  else
    local fail_dst="${EXP_ROOT}/vllm/${SCEN_ARG}/_aux/failed/${RUN_ID}_$(date -u +%H%M%S)"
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
exit 0
