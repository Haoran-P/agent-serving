#!/usr/bin/env bash
# Zero-interference 6x A800 Parallel Solo Calibration Launcher (vLLM 0.34.0)
# Usage:
#    On nscc  (1x A800): bash scripts/launch_6gpu_solo_v034.sh phase_a_nscc
#    On nscc2 (1x A800): bash scripts/launch_6gpu_solo_v034.sh phase_a_nscc2
#    On nscc3 (4x A800): bash scripts/launch_6gpu_solo_v034.sh phase_a_nscc3
#    After Phase A ends on nscc3: bash scripts/launch_6gpu_solo_v034.sh phase_b_tac_shared
#    Final merge:                 bash scripts/launch_6gpu_solo_v034.sh merge_all
set -euo pipefail

MODE="${1:?Usage: $0 <phase_a_nscc|phase_a_nscc2|phase_a_nscc3|phase_b_tac_shared|merge_all> [run_tag]}"
RUN_TAG="${2:-solo_v034_$(date -u +%Y%m%d)}"

export BENCH_COLD_ROOT="${BENCH_COLD_ROOT:-/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving}"
export BENCH_RUNTIME_ROOT="${BENCH_RUNTIME_ROOT:-/var/tmp/${USER:-hitsz_miaozhang_1}/agent_serving_rt}"
export HOME="$BENCH_RUNTIME_ROOT/home"
mkdir -p "$HOME"

# shellcheck disable=SC1091
source "$BENCH_RUNTIME_ROOT/hot_bench/repos/agent_serving_benchmark/scripts/env_nscc.sh"
cd "$BENCH_HOME/repos/agent_serving_benchmark"

COLD_EXPORT_DIR="$BENCH_COLD_ROOT/exports/$RUN_TAG"
PKG_DIR="$BENCH_COLD_ROOT/packages"
ZSTD_BIN="$BENCH_HOME/bin/zstd"

# Enforce strict thread caps so client/sandbox libraries never oversubscribe container CPUs
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

_prepare_worker_env_and_dirs() {
    local wtag="$1"
    local shm_root="/dev/shm/${USER:-hitsz_miaozhang_1}_${RUN_TAG}/${wtag}"
    mkdir -p "$shm_root"/{out/workspaces,tmp,proot_tmp,cache,config/vllm}
    # Clone pre-warmed FlashInfer & Triton kernel caches so co-located workers never contend on JIT locks
    if [[ -d "$BENCH_XDG_CACHE_HOME/flashinfer" ]] && [[ ! -d "$shm_root/cache/flashinfer" ]]; then
        cp -a "$BENCH_XDG_CACHE_HOME/flashinfer" "$shm_root/cache/" 2>/dev/null || true
    fi
    if [[ -d "$BENCH_XDG_CACHE_HOME/triton" ]] && [[ ! -d "$shm_root/cache/triton" ]]; then
        cp -a "$BENCH_XDG_CACHE_HOME/triton" "$shm_root/cache/" 2>/dev/null || true
    fi
    printf '%s\n' "$shm_root"
}

_stage_tac_isolated_seeds_in_shm() {
    local dst="/dev/shm/${USER:-hitsz_miaozhang_1}_tac_isolated_seeds"
    mkdir -p "$dst"
    for pkg in \
        tac_01_core_and_tools.tar.zst \
        tac_02_services_seeds.tar.zst \
        tac_03_service_free_rootfs.tar.zst \
        tac_04_turn30_deps.tar.zst \
        tac_05_rocketchat_mongo_bins.tar.zst; do
        local marker="$dst/.extracted_${pkg}"
        if [[ ! -f "$marker" ]]; then
            echo "[tac-stage] Extracting $pkg into $dst (/dev/shm) ..."
            if [[ "$pkg" == "tac_05_rocketchat_mongo_bins.tar.zst" ]]; then
                mkdir -p "$dst/seed_rocketchat"
                rm -f "$dst/seed_rocketchat"/{db.dump,mongo,mongo-tools}
                "$ZSTD_BIN" -dc -T0 "$PKG_DIR/$pkg" | tar -xf - -C "$dst/seed_rocketchat"
            else
                "$ZSTD_BIN" -dc -T0 "$PKG_DIR/$pkg" | tar --sparse -xf - -C "$dst"
            fi
            touch "$marker"
        fi
    done
    export BENCH_FAST_SEEDS_ROOT_TAC="$dst"
    rm -rf "$BENCH_FAST_SEEDS_ROOT/tac"
    ln -sfn "$dst" "$BENCH_FAST_SEEDS_ROOT/tac"
}

_stage_tac_full_seeds_in_shm() {
    local dst="/dev/shm/${USER:-hitsz_miaozhang_1}_tac_full_seeds"
    mkdir -p "$dst"
    for pkg in \
        tac_01_core_and_tools.tar.zst \
        tac_02_services_seeds.tar.zst \
        tac_03_service_free_rootfs.tar.zst \
        tac_04_turn30_deps.tar.zst \
        tac_05_rocketchat_mongo_bins.tar.zst \
        tac_06_gitlab_host_and_kernel.tar.zst \
        tac_07_gitlab_qcow2.tar.zst \
        tac_08_plane_exact_seeds.tar.zst; do
        local marker="$dst/.extracted_${pkg}"
        if [[ ! -f "$marker" ]]; then
            echo "[tac-stage] Extracting $pkg into $dst (/dev/shm) ..."
            if [[ "$pkg" == "tac_05_rocketchat_mongo_bins.tar.zst" ]]; then
                mkdir -p "$dst/seed_rocketchat"
                rm -f "$dst/seed_rocketchat"/{db.dump,mongo,mongo-tools}
                "$ZSTD_BIN" -dc -T0 "$PKG_DIR/$pkg" | tar -xf - -C "$dst/seed_rocketchat"
            elif [[ "$pkg" == "tac_08_plane_exact_seeds.tar.zst" ]]; then
                mkdir -p "$dst/seed_plane/exact"
                rm -f "$dst/seed_plane/exact"/{pgdata.tar.gz,redisdata.tar.gz,uploads.tar.gz}
                "$ZSTD_BIN" -dc -T0 "$PKG_DIR/$pkg" | tar -xf - -C "$dst"
            else
                "$ZSTD_BIN" -dc -T0 "$PKG_DIR/$pkg" | tar --sparse -xf - -C "$dst"
            fi
            touch "$marker"
        fi
    done
    rm -rf "$BENCH_FAST_SEEDS_ROOT/tac"
    ln -sfn "$dst" "$BENCH_FAST_SEEDS_ROOT/tac"
}

case "$MODE" in
    phase_a_nscc)
        _stage_tac_isolated_seeds_in_shm
        wroot="$(_prepare_worker_env_and_dirs nscc_gpu0)"
        TMPDIR="$wroot/tmp" PROOT_TMP_DIR="$wroot/proot_tmp" XDG_CACHE_HOME="$wroot/cache" VLLM_CONFIG_ROOT="$wroot/config/vllm" \
        FLASHINFER_WORKSPACE_BASE="$wroot/cache/flashinfer" TRITON_CACHE_DIR="$wroot/cache/triton" TORCHINDUCTOR_CACHE_DIR="$wroot/cache/inductor" \
            taskset -c 0-5 python scripts/run_nscc_full_solo.py \
                --worker-tag nscc_gpu0_swe_tac_iso \
                --slice-spec "swe:0/1,tac_isolated:0/1" \
                --gpu 0 --gateway-port 18110 --vllm-port 18120 \
                --out-dir "$wroot/out" --cold-export-dir "$COLD_EXPORT_DIR"
        ;;
    phase_a_nscc2)
        wroot="$(_prepare_worker_env_and_dirs nscc2_gpu0)"
        TMPDIR="$wroot/tmp" PROOT_TMP_DIR="$wroot/proot_tmp" XDG_CACHE_HOME="$wroot/cache" VLLM_CONFIG_ROOT="$wroot/config/vllm" \
        FLASHINFER_WORKSPACE_BASE="$wroot/cache/flashinfer" TRITON_CACHE_DIR="$wroot/cache/triton" TORCHINDUCTOR_CACHE_DIR="$wroot/cache/inductor" \
            taskset -c 0-5 python scripts/run_nscc_full_solo.py \
                --worker-tag nscc2_gpu0_sab \
                --slice-spec "sab:0/1" \
                --gpu 0 --gateway-port 18110 --vllm-port 18120 \
                --out-dir "$wroot/out" --cold-export-dir "$COLD_EXPORT_DIR"
        ;;
    phase_a_nscc3)
        BARRIER_DIR="/dev/shm/${USER:-hitsz_miaozhang_1}_${RUN_TAG}/nscc3_warmup_barrier"
        rm -rf "$BARRIER_DIR" && mkdir -p "$BARRIER_DIR"
        SLICES=("bfcl:0/2" "bfcl:1/2" "hotpotqa:0/2,tau:0/2" "hotpotqa:1/2,tau:1/2")
        CPUS=("0-5" "6-11" "12-17" "18-23")
        PIDS=()
        for gpu in 0 1 2 3; do
            wtag="nscc3_gpu${gpu}"
            wroot="$(_prepare_worker_env_and_dirs "$wtag")"
            gw_port=$((18110 + gpu * 100))
            vl_port=$((18120 + gpu * 100))
            (
                sleep $((gpu * 25))
                TMPDIR="$wroot/tmp" PROOT_TMP_DIR="$wroot/proot_tmp" XDG_CACHE_HOME="$wroot/cache" VLLM_CONFIG_ROOT="$wroot/config/vllm" \
                FLASHINFER_WORKSPACE_BASE="$wroot/cache/flashinfer" TRITON_CACHE_DIR="$wroot/cache/triton" TORCHINDUCTOR_CACHE_DIR="$wroot/cache/inductor" \
                    taskset -c "${CPUS[$gpu]}" python scripts/run_nscc_full_solo.py \
                        --worker-tag "$wtag" \
                        --slice-spec "${SLICES[$gpu]}" \
                        --gpu "$gpu" --gateway-port "$gw_port" --vllm-port "$vl_port" \
                        --warmup-barrier-dir "$BARRIER_DIR" --warmup-barrier-count 4 \
                        --out-dir "$wroot/out" --cold-export-dir "$COLD_EXPORT_DIR"
            ) > "$wroot/worker.log" 2>&1 &
            PIDS+=("$!")
            echo "[nscc3] Launched $wtag (GPU $gpu, CPUs ${CPUS[$gpu]}, slice=${SLICES[$gpu]}, pid=${PIDS[-1]}) -> $wroot/worker.log"
        done
        fail=0
        for pid in "${PIDS[@]}"; do
            wait "$pid" || fail=1
        done
        exit "$fail"
        ;;
    phase_b_tac_shared)
        _stage_tac_full_seeds_in_shm
        wroot="$(_prepare_worker_env_and_dirs nscc3_tac_shared)"
        TMPDIR="$wroot/tmp" PROOT_TMP_DIR="$wroot/proot_tmp" XDG_CACHE_HOME="$wroot/cache" VLLM_CONFIG_ROOT="$wroot/config/vllm" \
        FLASHINFER_WORKSPACE_BASE="$wroot/cache/flashinfer" TRITON_CACHE_DIR="$wroot/cache/triton" TORCHINDUCTOR_CACHE_DIR="$wroot/cache/inductor" \
            python scripts/run_nscc_full_solo.py \
                --worker-tag nscc3_gpu0_tac_shared \
                --slice-spec "tac_shared:0/1" \
                --gpu 0 --gateway-port 18110 --vllm-port 18120 \
                --out-dir "$wroot/out" --cold-export-dir "$COLD_EXPORT_DIR"
        ;;
    merge_all)
        MERGE_OUT="/dev/shm/${USER:-hitsz_miaozhang_1}_${RUN_TAG}/merged_final"
        mkdir -p "$MERGE_OUT/raw_runs"
        python scripts/run_nscc_full_solo.py \
            --out-dir "$MERGE_OUT" \
            --cold-export-dir "$COLD_EXPORT_DIR" \
            --merge-raw-dirs "$COLD_EXPORT_DIR/raw_runs" \
            --finalize-only \
            --write-repo-profiles
        ;;
    *)
        echo "Unknown mode: $MODE" >&2
        exit 2
        ;;
esac
