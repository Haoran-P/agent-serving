#!/usr/bin/env bash
# Zero-drift node bootstrapper (vLLM 0.34.0 stack): materializes node-local hot_bench,
# Python envs, model links, and sandbox seeds strictly from healthy /XYAIFS00 archives.
set -euo pipefail

export BENCH_COLD_ROOT="${BENCH_COLD_ROOT:-/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving}"
export BENCH_MODELS_COLD_ROOT="${BENCH_MODELS_COLD_ROOT:-/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/models}"
export BENCH_RUNTIME_ROOT="${BENCH_RUNTIME_ROOT:-/var/tmp/${USER:-hitsz_miaozhang_1}/agent_serving_rt}"
export BENCH_HOME="${BENCH_HOME:-$BENCH_RUNTIME_ROOT/hot_bench}"
export SKIP_TAC_SEEDS="${SKIP_TAC_SEEDS:-1}"

ZSTD_BIN="zstd"
if [[ -x "$BENCH_HOME/bin/zstd" ]]; then
    ZSTD_BIN="$BENCH_HOME/bin/zstd"
elif [[ -x "$BENCH_COLD_ROOT/packages/zstd" ]]; then
    ZSTD_BIN="$BENCH_COLD_ROOT/packages/zstd"
elif [[ -x "$BENCH_COLD_ROOT/bootstrap/zstd" ]]; then
    ZSTD_BIN="$BENCH_COLD_ROOT/bootstrap/zstd"
fi

_find_pkg() {
    local name="$1"
    for cand in \
        "$BENCH_COLD_ROOT/packages/$name" \
        "$BENCH_COLD_ROOT/envs_tar/$name" \
        "$BENCH_COLD_ROOT/assets_tar/$name"; do
        if [[ -f "$cand" ]]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

mkdir -p "$BENCH_HOME/assets/sab" "$BENCH_HOME/assets/swe" "$BENCH_HOME/models/Qwen3.6-35B-A3B"

echo "[bootstrap] 0/4 Materializing hot_bench core (repos, bin w/ proot v5.4.0, lib, light assets, model links) ..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -d "$BENCH_HOME/bin" ]]; then
    if core_pkg="$(_find_pkg hot_bench_core_v034.tar.zst)"; then
        "$ZSTD_BIN" -dc -T0 "$core_pkg" | tar -xf - -C "$BENCH_HOME"
    fi
fi
if [[ ! -d "$BENCH_HOME/repos/agent_serving_benchmark/.git" ]]; then
    if repo_pkg="$(_find_pkg agent_serving_benchmark_multi_engine_64k.tar.zst)"; then
        mkdir -p "$BENCH_HOME/repos"
        "$ZSTD_BIN" -dc -T0 "$repo_pkg" | tar -xf - -C "$BENCH_HOME/repos"
    fi
fi
if [[ -x "$BENCH_COLD_ROOT/bin/sync_bench_repo.sh" ]]; then
    bash "$BENCH_COLD_ROOT/bin/sync_bench_repo.sh" pull
fi

if [[ ! -d "$BENCH_HOME/assets/tau/source/upstream/data/tau2/multilingual" ]]; then
    if bfcl_pkg="$(_find_pkg 03_bfcl_tau_v2.tar.zst)"; then
        "$ZSTD_BIN" -dc -T0 "$bfcl_pkg" | tar -xf - -C "$BENCH_HOME/assets"
    fi
fi

if [[ ! -f "$BENCH_HOME/assets/swe/oci/index.json" ]]; then
    if swe_pkg="$(_find_pkg 04_swe_oci.tar.zst)"; then
        "$ZSTD_BIN" -dc -T0 "$swe_pkg" | tar -xf - -C "$BENCH_HOME/assets/swe"
    fi
fi

if sab_zip="$(_find_pkg benchmark_verified.zip)"; then
    ln -sfn "$sab_zip" "$BENCH_HOME/assets/sab/benchmark_verified.zip"
elif [[ -f "$BENCH_COLD_ROOT/assets/sab/benchmark_verified.zip" ]]; then
    ln -sfn "$BENCH_COLD_ROOT/assets/sab/benchmark_verified.zip" "$BENCH_HOME/assets/sab/benchmark_verified.zip"
fi

MODEL_SRC_DIR="$BENCH_MODELS_COLD_ROOT/Qwen3.6-35B-A3B"
if [[ ! -d "$MODEL_SRC_DIR" ]] && [[ -d "$BENCH_COLD_ROOT/models/Qwen3.6-35B-A3B" ]]; then
    MODEL_SRC_DIR="$BENCH_COLD_ROOT/models/Qwen3.6-35B-A3B"
fi
if [[ -d "$MODEL_SRC_DIR" ]]; then
    for mf in "$MODEL_SRC_DIR"/*; do
        [[ -e "$mf" ]] || continue
        bname="$(basename "$mf")"
        target_dst="$BENCH_HOME/models/Qwen3.6-35B-A3B/$bname"
        if [[ -L "$target_dst" ]]; then
            cur_link="$(readlink "$target_dst" || true)"
            if [[ "$cur_link" == /XYFS02/* ]] || [[ ! -e "$target_dst" ]]; then
                ln -sfn "$mf" "$target_dst"
            fi
        elif [[ ! -e "$target_dst" ]]; then
            ln -sfn "$mf" "$target_dst"
        fi
    done
fi

# shellcheck disable=SC1091
source "$BENCH_HOME/repos/agent_serving_benchmark/scripts/env_nscc.sh"
if [[ -x "$BENCH_HOME/bin/zstd" ]]; then
    ZSTD_BIN="$BENCH_HOME/bin/zstd"
fi
mkdir -p "$BENCH_ENVS_ROOT" "$BENCH_FAST_SEEDS_ROOT/sab" "$BENCH_FAST_SEEDS_ROOT/tac" "$BENCH_RUNTIME_TMP" "$BENCH_XDG_CACHE_HOME"

echo "[bootstrap] 1/4 Checking node-local Python environments (vLLM 0.34.0) in $BENCH_ENVS_ROOT ..."
need_envs_extract=0
if [[ ! -x "$BENCH_ENVS_ROOT/thunderagent/bin/python" ]]; then
    need_envs_extract=1
elif ! "$BENCH_ENVS_ROOT/thunderagent/bin/python" -c 'import sys, vllm; sys.exit(0 if vllm.__version__.startswith("0.34.") else 1)' >/dev/null 2>&1; then
    echo "  -> Detected non-0.34 vLLM in $BENCH_ENVS_ROOT/thunderagent; purging stale envs before in-place replacement ..."
    rm -rf "$BENCH_ENVS_ROOT/thunderagent" "$BENCH_ENVS_ROOT/swe-eval" "$BENCH_ENVS_ROOT/bfcl-venv" "$BENCH_ENVS_ROOT/tau-venv" "$BENCH_ENVS_ROOT/hotpot-venv" "$BENCH_ENVS_ROOT/cpython-3.12"
    need_envs_extract=1
fi

if [[ "$need_envs_extract" == "1" ]]; then
    if envs_pkg="$(_find_pkg python_envs_v034.tar.zst)"; then
        echo "  -> Extracting $(basename "$envs_pkg") to $BENCH_ENVS_ROOT ..."
        "$ZSTD_BIN" -dc -T0 "$envs_pkg" | tar -xf - -C "$BENCH_ENVS_ROOT"
        if [[ ! -x "$BENCH_ENVS_ROOT/cpython-3.12/bin/python3.12" ]]; then
            if py312_pkg="$(_find_pkg cpython-3.12.tar.zst)"; then
                "$ZSTD_BIN" -dc -T0 "$py312_pkg" | tar -xf - -C "$BENCH_ENVS_ROOT"
            fi
        fi
        RELOC_SCRIPT="$BENCH_HOME/repos/agent_serving_benchmark/scripts/relocate_envs.py"
        if [[ -f "$SCRIPT_DIR/relocate_envs.py" ]]; then
            RELOC_SCRIPT="$SCRIPT_DIR/relocate_envs.py"
        fi
        "$BENCH_ENVS_ROOT/thunderagent/bin/python" "$RELOC_SCRIPT" "$BENCH_ENVS_ROOT" "$BENCH_HOME" || python3 "$RELOC_SCRIPT" "$BENCH_ENVS_ROOT" "$BENCH_HOME"
    else
        echo "[bootstrap] ERROR: Required vLLM 0.34.0 archive python_envs_v034.tar.zst not found under $BENCH_COLD_ROOT" >&2
        exit 1
    fi
fi

echo "[bootstrap] 2/4 Checking node-local SAB runtime-store-v3 in $BENCH_FAST_SEEDS_ROOT/sab ..."
if [[ ! -f "$BENCH_FAST_SEEDS_ROOT/sab/runtime-store-v3/manifest.json" ]]; then
    if sab_rt_pkg="$(_find_pkg sab_runtime_v3.tar.zst)"; then
        echo "  -> Extracting sab_runtime_v3.tar.zst ..."
        "$ZSTD_BIN" -dc -T0 "$sab_rt_pkg" | tar -xf - -C "$BENCH_FAST_SEEDS_ROOT/sab"
    fi
fi
if [[ ! -f "$BENCH_FAST_SEEDS_ROOT/sab/catalog-data/index.json" ]]; then
    if sab_cat_pkg="$(_find_pkg 05b_sab_catalog_meta.tar.zst)"; then
        "$ZSTD_BIN" -dc -T0 "$sab_cat_pkg" | tar -xf - -C "$BENCH_FAST_SEEDS_ROOT/sab"
    fi
fi

if [[ "${SKIP_TAC_SEEDS}" != "1" ]]; then
    echo "[bootstrap] 3/4 Checking node-local TAC seeds in $BENCH_FAST_SEEDS_ROOT/tac ..."
    if tac_sf_pkg="$(_find_pkg tac_service_free_seeds.tar.zst)" && [[ "${TAC_SERVICE_FREE_ONLY:-0}" == "1" ]]; then
        echo "  -> Extracting lightweight tac_service_free_seeds.tar.zst ..."
        "$ZSTD_BIN" -dc -T0 "$tac_sf_pkg" | tar -xf - -C "$BENCH_FAST_SEEDS_ROOT/tac"
    else
        for tac_pkg in "$BENCH_COLD_ROOT/packages"/tac_*.tar.zst "$BENCH_COLD_ROOT/assets_tar"/tac_*.tar.zst; do
            [[ -e "$tac_pkg" ]] || continue
            bpkg="$(basename "$tac_pkg")"
            [[ "$bpkg" == "tac_service_free_seeds.tar.zst" ]] && continue
            marker="$BENCH_FAST_SEEDS_ROOT/tac/.extracted_${bpkg}"
            if [[ ! -f "$marker" ]]; then
                echo "  -> Extracting $bpkg ..."
                if [[ "$bpkg" == "tac_05_rocketchat_mongo_bins.tar.zst" ]]; then
                    mkdir -p "$BENCH_FAST_SEEDS_ROOT/tac/seed_rocketchat"
                    rm -f "$BENCH_FAST_SEEDS_ROOT/tac/seed_rocketchat"/{db.dump,mongo,mongo-tools}
                    "$ZSTD_BIN" -dc -T0 "$tac_pkg" | tar -xf - -C "$BENCH_FAST_SEEDS_ROOT/tac/seed_rocketchat"
                elif [[ "$bpkg" == "tac_08_plane_exact_seeds.tar.zst" ]]; then
                    mkdir -p "$BENCH_FAST_SEEDS_ROOT/tac/seed_plane/exact"
                    rm -f "$BENCH_FAST_SEEDS_ROOT/tac/seed_plane/exact"/{pgdata.tar.gz,redisdata.tar.gz,uploads.tar.gz}
                    "$ZSTD_BIN" -dc -T0 "$tac_pkg" | tar -xf - -C "$BENCH_FAST_SEEDS_ROOT/tac"
                else
                    "$ZSTD_BIN" -dc -T0 "$tac_pkg" | tar --sparse -xf - -C "$BENCH_FAST_SEEDS_ROOT/tac"
                fi
                touch "$marker"
            fi
        done
    fi
else
    if tac_sf_pkg="$(_find_pkg tac_service_free_seeds.tar.zst)" && [[ ! -d "$BENCH_FAST_SEEDS_ROOT/tac/turn30_deps" ]]; then
        echo "[bootstrap] 3/4 Staging lightweight service-free TAC seeds (~0.44G, SKIP_TAC_SEEDS=1 skips 62G VM services) ..."
        "$ZSTD_BIN" -dc -T0 "$tac_sf_pkg" | tar -xf - -C "$BENCH_FAST_SEEDS_ROOT/tac"
    else
        echo "[bootstrap] 3/4 Skipping heavy 62G TAC service seeds (SKIP_TAC_SEEDS=1)"
    fi
fi

if hotpot_pkg="$(_find_pkg 06_hotpotqa_offline.tar.gz)"; then
    if [[ ! -f "$BENCH_HOME/assets/hotpotqa/offline_wiki/hotpot_wiki_2017.sqlite" ]]; then
        echo "  -> Extracting 06_hotpotqa_offline.tar.gz (HotPotQA 2017 Wiki SQLite + dataset) ..."
        tar -xzf "$hotpot_pkg" -C "$BENCH_HOME" assets/hotpotqa
    fi
fi
if [[ -d "$BENCH_ENVS_ROOT/tau-venv" ]] && [[ ! -e "$BENCH_ENVS_ROOT/hotpot-venv" ]]; then
    ln -sfn "$BENCH_ENVS_ROOT/tau-venv" "$BENCH_ENVS_ROOT/hotpot-venv"
fi

echo "[bootstrap] 4/4 Node-local runtime tier ready at $BENCH_RUNTIME_ROOT"
