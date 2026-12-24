#!/usr/bin/env bash
# Environment configuration for NSCC-GZ (deeplearni-* / H100 / A800 non-root containers)
export BENCH_COLD_ROOT="${BENCH_COLD_ROOT:-/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving}"
export BENCH_RUNTIME_ROOT="${BENCH_RUNTIME_ROOT:-/var/tmp/${USER:-hitsz_miaozhang_1}/agent_serving_rt}"
export BENCH_HOME="${BENCH_HOME:-$BENCH_RUNTIME_ROOT/hot_bench}"
export BENCH_ASSETS_ROOT="${BENCH_ASSETS_ROOT:-$BENCH_HOME/assets}"
export BENCH_RUNTIME_TMP="${BENCH_RUNTIME_TMP:-$BENCH_RUNTIME_ROOT/tmp}"
export BENCH_FAST_SEEDS_ROOT="${BENCH_FAST_SEEDS_ROOT:-$BENCH_RUNTIME_ROOT/seeds}"
export BENCH_ENVS_ROOT="${BENCH_ENVS_ROOT:-$BENCH_RUNTIME_ROOT/envs}"
export BENCH_XDG_CACHE_HOME="${BENCH_XDG_CACHE_HOME:-$BENCH_RUNTIME_ROOT/cache}"

export BENCH_SAB_ASSETS_DIR="$BENCH_ASSETS_ROOT/sab"
export BENCH_SAB_CATALOG_DATA="$BENCH_FAST_SEEDS_ROOT/sab/catalog-data"
export SAB_VERIFIED_ARCHIVE="$BENCH_ASSETS_ROOT/sab/benchmark_verified.zip"
export BENCH_SAB_RUNTIME_STORE="$BENCH_FAST_SEEDS_ROOT/sab/runtime-store-v3"

export BENCH_PROOT_BIN="$BENCH_HOME/bin/proot"
export BENCH_UMOCI_BIN="$BENCH_HOME/bin/umoci"
export PROOT_TMP_DIR="${PROOT_TMP_DIR:-/dev/shm/proot_tmp_$(id -u)}"
export PROOT_NO_SECCOMP=1
export TMPDIR="$BENCH_RUNTIME_TMP"

mkdir -p "$BENCH_RUNTIME_TMP" "$BENCH_XDG_CACHE_HOME" "$PROOT_TMP_DIR"

# Ensure Stage 2 online benchmark runs NEVER route loopback Gateway/vLLM calls through cluster Squid proxy!
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"

# Scoped external proxy ONLY consumed by Stage 3 external judge clients (e.g. api.deepseek.com):
if [ -z "${BENCH_EXTERNAL_PROXY+x}" ] && [ -f /app/bin/proxy.sh ]; then
    if ! (command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi h100); then
        _nscc_proxy_addr="$(sed -n 's/^[[:space:]]*export[[:space:]]\+SL_PROXY_ADDR="\([^"]*\)".*/\1/p' /app/bin/proxy.sh | tail -n 1)"
        if [ -n "$_nscc_proxy_addr" ]; then
            export BENCH_EXTERNAL_PROXY="http://${_nscc_proxy_addr}"
        fi
        unset _nscc_proxy_addr
    fi
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

_bench_path_prepend() {
    local _var="$1" _dir="$2" _cur
    [ -n "$_dir" ] || return 0
    eval "_cur=\"\${${_var}:-}\""
    case ":${_cur}:" in
        *":${_dir}:"*) return 0 ;;
    esac
    if [ -n "$_cur" ]; then
        eval "export ${_var}=\"\${_dir}:\${_cur}\""
    else
        eval "export ${_var}=\"\${_dir}\""
    fi
}
_bench_path_append() {
    local _var="$1" _dir="$2" _cur
    [ -n "$_dir" ] || return 0
    eval "_cur=\"\${${_var}:-}\""
    case ":${_cur}:" in
        *":${_dir}:"*) return 0 ;;
    esac
    if [ -n "$_cur" ]; then
        eval "export ${_var}=\"\${_cur}:\${_dir}\""
    else
        eval "export ${_var}=\"\${_dir}\""
    fi
}
_bench_path_prepend PATH "$BENCH_HOME/bin"
_bench_path_prepend PATH "$BENCH_ENVS_ROOT/thunderagent/bin"

# Guardrail (Rule 6.2): Strip blacklisted legacy single-engine shims from PYTHONPATH
_clean_py_path="$BENCH_HOME/repos/agent_serving_benchmark"
if [ -n "${PYTHONPATH:-}" ]; then
    IFS=':' read -r -a _py_parts <<< "$PYTHONPATH"
    for _p in "${_py_parts[@]}"; do
        [ -z "$_p" ] && continue
        [ "$_p" = "$_clean_py_path" ] && continue
        if [ "${ALLOW_LEGACY_SHIM:-0}" != "1" ]; then
            case "$_p" in
                *collector_src*|*suite_src*|*waveform_shim*|*moe_replay_probe*)
                    echo "[WARN][env_nscc] Blocked deprecated wild path from PYTHONPATH: $_p" >&2
                    continue
                    ;;
            esac
        fi
        _clean_py_path="${_clean_py_path}:${_p}"
    done
    unset _py_parts _p
fi
export PYTHONPATH="$_clean_py_path"
unset _clean_py_path

export BENCH_BFCL_OFFICIAL="$BENCH_ASSETS_ROOT/bfcl/official"
export BENCH_BFCL_GLUE_DIR="$BENCH_HOME/repos/agent_serving_benchmark/external_glue/bfcl"
export TAU2_DATA_DIR="$BENCH_ASSETS_ROOT/tau/source/upstream/data"
export GIT_CONFIG_NOSYSTEM=1
if [ -f /etc/ssl/certs/ca-certificates.crt ]; then
    export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
    export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-/etc/ssl/certs/ca-certificates.crt}"
fi

_bench_path_prepend LD_LIBRARY_PATH "$BENCH_HOME/lib"

export XDG_CACHE_HOME="$BENCH_XDG_CACHE_HOME"
export XDG_CONFIG_HOME="$BENCH_RUNTIME_ROOT/config"
export VLLM_CONFIG_ROOT="$BENCH_RUNTIME_ROOT/config/vllm"
export TRITON_CACHE_DIR="$BENCH_XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$BENCH_XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$BENCH_XDG_CACHE_HOME/nv"
export FLASHINFER_WORKSPACE_BASE="$BENCH_XDG_CACHE_HOME/flashinfer"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$BENCH_XDG_CACHE_HOME/pip}"
export HF_HOME="${HF_HOME:-$BENCH_XDG_CACHE_HOME/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$BENCH_XDG_CACHE_HOME/torch}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$BENCH_XDG_CACHE_HOME/uv}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$BENCH_XDG_CACHE_HOME/modelscope}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$BENCH_XDG_CACHE_HOME/matplotlib}"
export INSTANTTENSOR_BACKEND="${INSTANTTENSOR_BACKEND:-AIO,AIO_BUFFERED}"
mkdir -p "$XDG_CONFIG_HOME" "$VLLM_CONFIG_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$FLASHINFER_WORKSPACE_BASE" "$PIP_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$UV_CACHE_DIR" "$MODELSCOPE_CACHE" "$MPLCONFIGDIR"

if [ -d "$BENCH_ENVS_ROOT/thunderagent/lib/python3.11/site-packages/nvidia/cu13" ]; then
    export CUDA_HOME="$BENCH_ENVS_ROOT/thunderagent/lib/python3.11/site-packages/nvidia/cu13"
    if [ -d "$CUDA_HOME/bin" ]; then
        _bench_path_prepend PATH "$CUDA_HOME/bin"
    fi
    if [ -d "$CUDA_HOME/lib" ]; then
        _bench_path_prepend LD_LIBRARY_PATH "$CUDA_HOME/lib"
    fi
else
    export CUDA_HOME="/app/nvhpc/Linux_x86_64/24.3/cuda/12.3"
    if [ -d "$CUDA_HOME/bin" ]; then
        _bench_path_append PATH "$CUDA_HOME/bin"
    fi
    if [ -d "$CUDA_HOME/lib64" ]; then
        _bench_path_append LD_LIBRARY_PATH "$CUDA_HOME/lib64"
    fi
fi

export LITELLM_LOCAL_MODEL_COST_MAP="True"
export BENCH_HOTPOT_VIA_DIR="$BENCH_HOME/repos/agent_serving_benchmark/external_glue/hotpotqa/via_agentbench"
export BENCH_HOTPOT_RETRIEVER_DIR="$BENCH_HOME/repos/agent_serving_benchmark/external_glue/hotpotqa/offline_wiki"
export BENCH_HOTPOT_DATASET_PATH="$BENCH_ASSETS_ROOT/hotpotqa/dataset/hotpot_dev_fullwiki_v1.json"
export BENCH_HOTPOT_SQLITE_PATH="$BENCH_ASSETS_ROOT/hotpotqa/offline_wiki/hotpot_wiki_2017.sqlite"
export HOTPOT_PYTHON="${HOTPOT_PYTHON:-$BENCH_ENVS_ROOT/hotpot-venv/bin/python}"

if [ -z "${BENCH_SOLO_PROFILES_PATH+x}" ]; then
    if [ -f "$BENCH_HOME/repos/agent_serving_benchmark/data/solo_profiles_6family_nscc_native.json" ]; then
        export BENCH_SOLO_PROFILES_PATH="$BENCH_HOME/repos/agent_serving_benchmark/data/solo_profiles_6family_nscc_native.json"
    else
        export BENCH_SOLO_PROFILES_PATH="$BENCH_HOME/repos/agent_serving_benchmark/data/solo_profiles_5family_nscc_native.json"
    fi
fi

# Guardrail (Rule 7.1): Warn immediately if node repo HEAD drifts from shared git_origin
_bare_repo_dir="$BENCH_COLD_ROOT/git_origin/agent_serving_benchmark.git"
if [ "${BENCH_SKIP_SYNC_CHECK:-0}" != "1" ] && [ -d "$_bare_repo_dir" ] && [ -d "$BENCH_HOME/repos/agent_serving_benchmark/.git" ]; then
    _bare_full="$(git --git-dir="$_bare_repo_dir" rev-parse --verify refs/heads/feat/multi-engine-64k 2>/dev/null || true)"
    _loc_full="$(git --git-dir="$BENCH_HOME/repos/agent_serving_benchmark/.git" rev-parse HEAD 2>/dev/null || true)"
    if [ -n "$_bare_full" ] && [ -n "$_loc_full" ] && [ "$_bare_full" != "$_loc_full" ]; then
        echo "[WARN][env_nscc] Node $(hostname) repo (${_loc_full:0:7}) != shared git_origin (${_bare_full:0:7})! Run: $BENCH_COLD_ROOT/bin/sync_bench_repo.sh pull" >&2
    fi
    unset _bare_full _loc_full
fi
unset _bare_repo_dir
unset -f _bench_path_prepend _bench_path_append
