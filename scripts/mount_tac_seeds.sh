#!/usr/bin/env bash
# On-demand anti-eviction mounter for heavy TAC service seeds (isolated / plane / gitlab).
# Always stages archives into /dev/shm (ZERO overlayfs /var/tmp writes!) and exposes them
# at $BENCH_FAST_SEEDS_ROOT/tac (directly when already on /dev/shm, or via symlinks otherwise).
set -euo pipefail

DRY_RUN=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --dry-run|-n)
            DRY_RUN=1
            ;;
        -h|--help)
            cat <<'EOF'
Usage: mount_tac_seeds.sh [--dry-run] {status|isolated|plane|gitlab|unmount <isolated|plane|gitlab|all>}

Commands:
  status                         Show mounted TAC seed groups, resolved paths, and /dev/shm + /var/tmp free space
  isolated                       Stage owncloud + rocketchat + redis + mongo bins into /dev/shm (>= 20 GiB free)
  plane                          Stage plane exact seeds (plus isolated base if needed) into /dev/shm (>= 20 GiB free)
  gitlab                         Stage gitlab host/kernel + sparse qcow2 into /dev/shm (>= 50 GiB free)
  unmount {isolated|plane|gitlab|all}
                                 Remove staged TAC seed directories from /dev/shm (never touches envs or repos)

Options:
  --dry-run, -n                  Print planned checks and commands without modifying files
EOF
            exit 0
            ;;
        *)
            POSITIONAL+=("$arg")
            ;;
    esac
done

ACTION="${POSITIONAL[0]:-status}"
ARG2="${POSITIONAL[1]:-}"

export BENCH_COLD_ROOT="${BENCH_COLD_ROOT:-/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving}"
export BENCH_RUNTIME_ROOT="${BENCH_RUNTIME_ROOT:-/var/tmp/${USER:-hitsz_miaozhang_1}/agent_serving_rt}"
export BENCH_FAST_SEEDS_ROOT="${BENCH_FAST_SEEDS_ROOT:-$BENCH_RUNTIME_ROOT/seeds}"
export BENCH_SHM_TAC_SEEDS="${BENCH_SHM_TAC_SEEDS:-/dev/shm/${USER:-hitsz_miaozhang_1}/tac_seeds}"

TAC_SEEDS_DIR="$BENCH_FAST_SEEDS_ROOT/tac"
PKG_DIR="$BENCH_COLD_ROOT/packages"
if [[ -f "$PKG_DIR/lib/libzstd.so.1" ]]; then
    ZSTD_LIB="$PKG_DIR/lib"
elif [[ -f "/HOME/hitsz_miaozhang/hitsz_miaozhang_1/miniforge3/lib/libzstd.so.1" ]]; then
    ZSTD_LIB="/HOME/hitsz_miaozhang/hitsz_miaozhang_1/miniforge3/lib"
else
    ZSTD_LIB=""
fi

if [[ -x "$PKG_DIR/zstd" ]]; then
    ZSTD_BIN="$PKG_DIR/zstd"
elif command -v zstd >/dev/null 2>&1; then
    ZSTD_BIN="$(command -v zstd)"
else
    ZSTD_BIN="$PKG_DIR/zstd"
fi

_resolve_path() {
    local target="$1"
    if command -v realpath >/dev/null 2>&1; then
        realpath -m "$target"
    else
        python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$target"
    fi
}

RESOLVED_TAC_SEEDS_DIR="$(_resolve_path "$TAC_SEEDS_DIR")"
if [[ "$RESOLVED_TAC_SEEDS_DIR" == /dev/shm/* ]]; then
    STAGING_DIR="$RESOLVED_TAC_SEEDS_DIR"
    USE_SYMLINKS=0
else
    STAGING_DIR="$(_resolve_path "$BENCH_SHM_TAC_SEEDS")"
    USE_SYMLINKS=1
fi

_assert_staging_on_shm() {
    local resolved
    resolved="$(_resolve_path "$STAGING_DIR")"
    if [[ "$resolved" != /dev/shm/* ]]; then
        echo "[ERROR][mount_tac_seeds] Refusing to stage TAC seeds outside /dev/shm: $resolved" >&2
        exit 1
    fi
    case "$resolved" in
        /dev/shm|/dev/shm/|*/envs|*/envs/*|*/hot_bench/repos|*/hot_bench/repos/*)
            echo "[ERROR][mount_tac_seeds] Refusing unsafe staging target: $resolved" >&2
            exit 1
            ;;
    esac
}

_shm_avail_bytes() {
    df -PB1 /dev/shm | awk 'NR==2 {print $4}'
}

_check_shm_free_gib() {
    local required_gib="$1"
    local label="$2"
    local avail_bytes
    avail_bytes="$(_shm_avail_bytes)"
    local required_bytes=$(( required_gib * 1024 * 1024 * 1024 ))
    local avail_gib=$(( avail_bytes / 1024 / 1024 / 1024 ))
    echo "[mount_tac_seeds] /dev/shm free check for ${label}: ${avail_gib} GiB available (requires >= ${required_gib} GiB)"
    if (( avail_bytes < required_bytes )); then
        if [[ "$DRY_RUN" == "1" ]]; then
            echo "[DRY-RUN][WARN] Insufficient /dev/shm free space for ${label}: ${avail_gib} GiB < ${required_gib} GiB" >&2
            return 0
        fi
        echo "[ERROR][mount_tac_seeds] Insufficient /dev/shm free space for ${label}: ${avail_gib} GiB < ${required_gib} GiB" >&2
        exit 1
    fi
}

_find_pkg() {
    local name="$1"
    for cand in "$PKG_DIR/$name" "$BENCH_COLD_ROOT/assets_tar/$name"; do
        if [[ -f "$cand" ]]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    return 1
}

_is_isolated_mounted() {
    [[ -d "$TAC_SEEDS_DIR/seed_owncloud/bundle" ]] \
        && [[ -d "$TAC_SEEDS_DIR/seed_redis" ]] \
        && [[ -f "$TAC_SEEDS_DIR/seed_rocketchat/db.dump" ]] \
        && [[ -x "$TAC_SEEDS_DIR/seed_rocketchat/mongo/bin/mongod" ]]
}

_is_plane_mounted() {
    [[ -f "$TAC_SEEDS_DIR/seed_plane/tac-plane-original.env" ]] \
        && [[ -f "$TAC_SEEDS_DIR/seed_plane/exact/pgdata.tar.gz" && ! -L "$TAC_SEEDS_DIR/seed_plane/exact/pgdata.tar.gz" ]] \
        && [[ -f "$TAC_SEEDS_DIR/seed_plane/exact/redisdata.tar.gz" && ! -L "$TAC_SEEDS_DIR/seed_plane/exact/redisdata.tar.gz" ]] \
        && [[ -f "$TAC_SEEDS_DIR/seed_plane/exact/uploads.tar.gz" && ! -L "$TAC_SEEDS_DIR/seed_plane/exact/uploads.tar.gz" ]]
}

_is_gitlab_mounted() {
    [[ -d "$TAC_SEEDS_DIR/gitlab_host_and_kernel" ]] \
        && [[ -f "$TAC_SEEDS_DIR/gitlab_qcow2/full.qcow2" ]]
}

_ensure_symlink() {
    local leaf="$1"
    if [[ "$USE_SYMLINKS" != "1" ]]; then
        return 0
    fi
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] mkdir -p \"$TAC_SEEDS_DIR\" && ln -sfn \"$STAGING_DIR/$leaf\" \"$TAC_SEEDS_DIR/$leaf\""
        return 0
    fi
    mkdir -p "$TAC_SEEDS_DIR"
    if [[ -e "$TAC_SEEDS_DIR/$leaf" && ! -L "$TAC_SEEDS_DIR/$leaf" ]]; then
        echo "[ERROR][mount_tac_seeds] Refusing to overwrite non-symlink directory on non-shm path: $TAC_SEEDS_DIR/$leaf" >&2
        exit 1
    fi
    ln -sfn "$STAGING_DIR/$leaf" "$TAC_SEEDS_DIR/$leaf"
}

_ACTIVE_TMP_DIR=""
_cleanup_active_tmp() {
    local rc=$?
    if [[ -n "${_ACTIVE_TMP_DIR:-}" && -d "$_ACTIVE_TMP_DIR" ]]; then
        local resolved_tmp
        resolved_tmp="$(_resolve_path "$_ACTIVE_TMP_DIR" 2>/dev/null || true)"
        if [[ "$resolved_tmp" == /dev/shm/* && "$resolved_tmp" != "/dev/shm" && "$resolved_tmp" != "/dev/shm/${USER:-hitsz_miaozhang_1}" && "$resolved_tmp" != "/dev/shm/hitsz_miaozhang_1" ]]; then
            rm -rf "$resolved_tmp"
        fi
    fi
    _ACTIVE_TMP_DIR=""
    return "$rc"
}
trap '_cleanup_active_tmp' EXIT
trap '_cleanup_active_tmp; exit 130' INT
trap '_cleanup_active_tmp; exit 143' TERM

_extract_zst_tar() {
    local pkg_path="$1"
    local dest_dir="$2"
    local sparse="${3:-0}"
    if [[ "$DRY_RUN" == "1" ]]; then
        if [[ "$sparse" == "1" ]]; then
            echo "[DRY-RUN] \"$ZSTD_BIN\" -dc -T0 \"$pkg_path\" | tar --sparse -xf - -C \"$dest_dir\""
        else
            echo "[DRY-RUN] \"$ZSTD_BIN\" -dc -T0 \"$pkg_path\" | tar -xf - -C \"$dest_dir\""
        fi
        return 0
    fi
    mkdir -p "$dest_dir"
    local tmp_dir
    tmp_dir="$(mktemp -d "${dest_dir%/}/.tmp_extract_XXXXXX")"
    _ACTIVE_TMP_DIR="$tmp_dir"
    local -a tar_args=(-xf - -C "$tmp_dir")
    if [[ "$sparse" == "1" ]]; then
        tar_args=(--sparse "${tar_args[@]}")
    fi
    if [[ -n "$ZSTD_LIB" ]]; then
        LD_LIBRARY_PATH="$ZSTD_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$ZSTD_BIN" -dc -T0 "$pkg_path" | tar "${tar_args[@]}"
    else
        "$ZSTD_BIN" -dc -T0 "$pkg_path" | tar "${tar_args[@]}"
    fi
    # Hardlink-merge within the same /dev/shm tmpfs (zero extra RAM; preserves dest_dir mode)
    (
        shopt -s dotglob nullglob
        items=("$tmp_dir"/*)
        if (( ${#items[@]} > 0 )); then
            cp -a -l --remove-destination "${items[@]}" "$dest_dir"/
        fi
    )
    rm -rf "$tmp_dir"
    _ACTIVE_TMP_DIR=""
}

_mount_isolated() {
    _assert_staging_on_shm
    if _is_isolated_mounted; then
        echo "[mount_tac_seeds] isolated seeds already mounted at $TAC_SEEDS_DIR"
        return 0
    fi
    _check_shm_free_gib 20 "isolated"
    local pkg_svc pkg_rc
    pkg_svc="$(_find_pkg tac_02_services_seeds.tar.zst)" || {
        echo "[ERROR][mount_tac_seeds] Missing archive: tac_02_services_seeds.tar.zst" >&2
        exit 1
    }
    pkg_rc="$(_find_pkg tac_05_rocketchat_mongo_bins.tar.zst)" || {
        echo "[ERROR][mount_tac_seeds] Missing archive: tac_05_rocketchat_mongo_bins.tar.zst" >&2
        exit 1
    }
    echo "[mount_tac_seeds] Staging isolated seeds (owncloud, rocketchat, redis, mongo bins) -> $STAGING_DIR"
    _extract_zst_tar "$pkg_svc" "$STAGING_DIR" 1
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] mkdir -p \"$STAGING_DIR/seed_rocketchat\" && rm -f \"$STAGING_DIR/seed_rocketchat\"/{db.dump,mongo,mongo-tools}"
    else
        mkdir -p "$STAGING_DIR/seed_rocketchat"
        rm -rf "$STAGING_DIR/seed_rocketchat/db.dump" "$STAGING_DIR/seed_rocketchat/mongo" "$STAGING_DIR/seed_rocketchat/mongo-tools"
    fi
    _extract_zst_tar "$pkg_rc" "$STAGING_DIR/seed_rocketchat" 0
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] touch \"$STAGING_DIR/.extracted_tac_02_services_seeds.tar.zst\" \"$STAGING_DIR/.extracted_tac_05_rocketchat_mongo_bins.tar.zst\""
    else
        touch "$STAGING_DIR/.extracted_tac_02_services_seeds.tar.zst" "$STAGING_DIR/.extracted_tac_05_rocketchat_mongo_bins.tar.zst"
    fi
    _ensure_symlink seed_owncloud
    _ensure_symlink seed_redis
    _ensure_symlink seed_rocketchat
}

_mount_plane() {
    _assert_staging_on_shm
    if _is_plane_mounted; then
        echo "[mount_tac_seeds] plane exact seeds already mounted at $TAC_SEEDS_DIR/seed_plane"
        return 0
    fi
    if [[ ! -f "$STAGING_DIR/seed_plane/tac-plane-original.env" ]]; then
        echo "[mount_tac_seeds] plane base files absent; staging isolated/base seeds first ..."
        _mount_isolated
    else
        _check_shm_free_gib 20 "plane"
    fi
    local pkg_plane
    pkg_plane="$(_find_pkg tac_08_plane_exact_seeds.tar.zst)" || {
        echo "[ERROR][mount_tac_seeds] Missing archive: tac_08_plane_exact_seeds.tar.zst" >&2
        exit 1
    }
    echo "[mount_tac_seeds] Staging plane exact seeds -> $STAGING_DIR/seed_plane/exact"
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] mkdir -p \"$STAGING_DIR/seed_plane/exact\" && rm -f \"$STAGING_DIR/seed_plane/exact\"/{pgdata.tar.gz,redisdata.tar.gz,uploads.tar.gz}"
    else
        mkdir -p "$STAGING_DIR/seed_plane/exact"
        rm -f "$STAGING_DIR/seed_plane/exact/pgdata.tar.gz" "$STAGING_DIR/seed_plane/exact/redisdata.tar.gz" "$STAGING_DIR/seed_plane/exact/uploads.tar.gz"
    fi
    _extract_zst_tar "$pkg_plane" "$STAGING_DIR" 0
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] touch \"$STAGING_DIR/.extracted_tac_08_plane_exact_seeds.tar.zst\""
    else
        touch "$STAGING_DIR/.extracted_tac_08_plane_exact_seeds.tar.zst"
    fi
    _ensure_symlink seed_plane
}

_mount_gitlab() {
    _assert_staging_on_shm
    if _is_gitlab_mounted; then
        echo "[mount_tac_seeds] gitlab seeds already mounted at $TAC_SEEDS_DIR"
        return 0
    fi
    _check_shm_free_gib 50 "gitlab"
    local pkg_host pkg_qcow2
    pkg_host="$(_find_pkg tac_06_gitlab_host_and_kernel.tar.zst)" || {
        echo "[ERROR][mount_tac_seeds] Missing archive: tac_06_gitlab_host_and_kernel.tar.zst" >&2
        exit 1
    }
    pkg_qcow2="$(_find_pkg tac_07_gitlab_qcow2.tar.zst)" || {
        echo "[ERROR][mount_tac_seeds] Missing archive: tac_07_gitlab_qcow2.tar.zst" >&2
        exit 1
    }
    echo "[mount_tac_seeds] Staging gitlab host/kernel + sparse qcow2 -> $STAGING_DIR"
    _extract_zst_tar "$pkg_host" "$STAGING_DIR" 1
    _extract_zst_tar "$pkg_qcow2" "$STAGING_DIR" 1
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY-RUN] touch \"$STAGING_DIR/.extracted_tac_06_gitlab_host_and_kernel.tar.zst\" \"$STAGING_DIR/.extracted_tac_07_gitlab_qcow2.tar.zst\""
    else
        touch "$STAGING_DIR/.extracted_tac_06_gitlab_host_and_kernel.tar.zst" "$STAGING_DIR/.extracted_tac_07_gitlab_qcow2.tar.zst"
    fi
    _ensure_symlink gitlab_host_and_kernel
    _ensure_symlink gitlab_qcow2
}

_remove_staged_leaf() {
    local leaf="$1"
    case "$leaf" in
        seed_owncloud|seed_rocketchat|seed_redis|seed_plane|gitlab_host_and_kernel|gitlab_qcow2|\
        .extracted_tac_02_services_seeds.tar.zst|.extracted_tac_05_rocketchat_mongo_bins.tar.zst|\
        .extracted_tac_06_gitlab_host_and_kernel.tar.zst|.extracted_tac_07_gitlab_qcow2.tar.zst|\
        .extracted_tac_08_plane_exact_seeds.tar.zst)
            ;;
        *)
            echo "[ERROR][mount_tac_seeds] Refusing to remove non-whitelisted leaf: $leaf" >&2
            exit 1
            ;;
    esac
    _assert_staging_on_shm
    local link_path="$TAC_SEEDS_DIR/$leaf"
    local stage_path="$STAGING_DIR/$leaf"
    if [[ "$USE_SYMLINKS" == "1" && -L "$link_path" ]]; then
        if [[ "$DRY_RUN" == "1" ]]; then
            echo "[DRY-RUN] rm -f \"$link_path\""
        else
            rm -f "$link_path"
        fi
    fi
    if [[ -e "$stage_path" || -L "$stage_path" ]]; then
        local resolved_leaf
        resolved_leaf="$(_resolve_path "$stage_path")"
        if [[ "$resolved_leaf" != /dev/shm/* ]]; then
            echo "[ERROR][mount_tac_seeds] Refusing to remove non-/dev/shm path: $resolved_leaf" >&2
            exit 1
        fi
        if [[ "$DRY_RUN" == "1" ]]; then
            echo "[DRY-RUN] rm -rf \"$stage_path\""
        else
            rm -rf "$stage_path"
            echo "[mount_tac_seeds] Removed $stage_path"
        fi
    fi
}

_unmount_group() {
    local grp="$1"
    case "$grp" in
        isolated)
            _remove_staged_leaf seed_owncloud
            _remove_staged_leaf seed_rocketchat
            _remove_staged_leaf seed_redis
            _remove_staged_leaf .extracted_tac_02_services_seeds.tar.zst
            _remove_staged_leaf .extracted_tac_05_rocketchat_mongo_bins.tar.zst
            ;;
        plane)
            _remove_staged_leaf seed_plane
            _remove_staged_leaf .extracted_tac_08_plane_exact_seeds.tar.zst
            ;;
        gitlab)
            _remove_staged_leaf gitlab_host_and_kernel
            _remove_staged_leaf gitlab_qcow2
            _remove_staged_leaf .extracted_tac_06_gitlab_host_and_kernel.tar.zst
            _remove_staged_leaf .extracted_tac_07_gitlab_qcow2.tar.zst
            ;;
        all)
            _unmount_group isolated
            _unmount_group plane
            _unmount_group gitlab
            ;;
        *)
            echo "Usage: $0 [--dry-run] unmount {isolated|plane|gitlab|all}" >&2
            exit 2
            ;;
    esac
}

_print_status() {
    echo "[mount_tac_seeds] Host: $(hostname)"
    echo "  TAC_SEEDS_DIR : $TAC_SEEDS_DIR (resolved: $RESOLVED_TAC_SEEDS_DIR)"
    echo "  STAGING_DIR   : $STAGING_DIR (symlink_mode=$USE_SYMLINKS)"
    if _is_isolated_mounted; then
        echo "  - isolated (owncloud/rocketchat/redis/bins): MOUNTED ($TAC_SEEDS_DIR/{seed_owncloud,seed_rocketchat,seed_redis})"
    else
        echo "  - isolated (owncloud/rocketchat/redis/bins): not mounted"
    fi
    if _is_plane_mounted; then
        echo "  - plane    (seed_plane + exact seeds)      : MOUNTED ($(_resolve_path "$TAC_SEEDS_DIR/seed_plane"))"
    else
        echo "  - plane    (seed_plane + exact seeds)      : not mounted"
    fi
    if _is_gitlab_mounted; then
        echo "  - gitlab   (host_kernel + full.qcow2)      : MOUNTED ($(_resolve_path "$TAC_SEEDS_DIR/gitlab_qcow2/full.qcow2"))"
    else
        echo "  - gitlab   (host_kernel + full.qcow2)      : not mounted"
    fi
    df -h /dev/shm /var/tmp
}

case "$ACTION" in
    status)
        _print_status
        exit 0
        ;;
    isolated)
        _mount_isolated
        _print_status
        ;;
    plane)
        _mount_plane
        _print_status
        ;;
    gitlab)
        _mount_gitlab
        _print_status
        ;;
    unmount)
        _unmount_group "$ARG2"
        _print_status
        ;;
    *)
        echo "Usage: $0 [--dry-run] {status|isolated|plane|gitlab|unmount <isolated|plane|gitlab|all>}" >&2
        exit 2
        ;;
esac
