"""Lossless per-task trajectory packager & unpacker (Cold/Hot split: .json.zst + .moe.npy.zst)."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import re
import shutil
import statistics
import subprocess
from typing import Any

import numpy as np

ZSTD_BIN = Path(
    os.environ.get(
        "ZSTD_BIN",
        "/var/tmp/hitsz_miaozhang_1/agent_serving_rt/hot_bench/bin/zstd",
    )
)
QWEN_STOP_TOKEN_IDS = {248044, 248046}
_WORKER_HEX_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$")


def audit_single_task_traces(
    run_task_id: str | None,
    ores_dict: dict[str, Any] | None,
    gw_rows: list[dict[str, Any]] | None,
    vllm_rows: list[dict[str, Any]] | None,
    worker_steps: list[dict[str, Any]] | None = None,
    *,
    allow_empty: bool = False,
    require_worker_ids: bool = False,
) -> dict[str, Any]:
    """Strict per-task trace conservation audit across client, gateway, engine HTTP, and worker steps.

    Enforces:
      - Non-empty HTTP-200 request set unless ``allow_empty=True``;
      - Exact set equality ``client_200 == gw_200 == vllm_200`` (never ``issubset``);
      - No duplicate ``request_id`` entries in gateway or engine HTTP traces;
      - Exact ``worker_ids == client_200`` when worker steps exist (or ``require_worker_ids=True``);
      - Exact ``(prompt_tokens, completion_tokens)`` match across layers.
    """
    raw_gw = [r for r in (gw_rows or []) if isinstance(r, dict)]
    task_gw = [r for r in raw_gw if r.get("run_task_id") == run_task_id] if run_task_id is not None else raw_gw

    gw_200: dict[str, tuple[int | None, int | None]] = {}
    dup_gw: list[str] = []
    for r in task_gw:
        if int(r.get("http_status") or r.get("status_code") or 0) == 200 and r.get("request_id"):
            rid = str(r["request_id"]).strip()
            if rid in gw_200:
                dup_gw.append(rid)
            g_in = r.get("prompt_tokens")
            if g_in is None:
                g_in = r.get("input_tokens")
            g_out = r.get("completion_tokens")
            if g_out is None:
                g_out = r.get("output_tokens")
            gw_200[rid] = (
                int(g_in) if g_in is not None else None,
                int(g_out) if g_out is not None else None,
            )

    raw_vllm = [r for r in (vllm_rows or []) if isinstance(r, dict)]
    vllm_200: dict[str, tuple[int | None, int | None]] = {}
    dup_vllm: list[str] = []
    for r in raw_vllm:
        if int(r.get("http_status") or r.get("status_code") or 0) == 200 and r.get("request_id"):
            rid = str(r["request_id"]).strip()
            if rid in vllm_200:
                dup_vllm.append(rid)
            usage = r.get("usage") if isinstance(r.get("usage"), dict) else {}
            v_in = usage.get("prompt_tokens")
            v_out = usage.get("completion_tokens")
            vllm_200[rid] = (
                int(v_in) if v_in is not None else None,
                int(v_out) if v_out is not None else None,
            )

    client_200: dict[str, tuple[int | None, int | None]] = {}
    for r in ((ores_dict or {}).get("requests") or []):
        if not isinstance(r, dict):
            continue
        if r.get("status") == "completed" and r.get("request_id"):
            rid = str(r["request_id"]).strip()
            c_in = r.get("input_tokens")
            c_out = r.get("output_tokens")
            client_200[rid] = (
                int(c_in) if c_in is not None else None,
                int(c_out) if c_out is not None else None,
            )

    known_ids = set(client_200) | set(gw_200) | set(vllm_200)
    raw_steps = [s for s in (worker_steps or []) if isinstance(s, dict)]
    worker_ids: set[str] = set()
    for step in raw_steps:
        for internal_id in (step.get("tokens_by_request") or {}).keys():
            iid = str(internal_id)
            worker_ids.add(iid if iid in known_ids else _WORKER_HEX_SUFFIX_RE.sub("", iid))

    non_empty_ok = bool(len(client_200) > 0 or allow_empty)
    three_way_ok = bool(
        set(client_200) == set(gw_200) == set(vllm_200)
        and not dup_gw
        and not dup_vllm
    )
    check_worker = bool(len(raw_steps) > 0 or len(worker_ids) > 0 or (require_worker_ids and len(client_200) > 0))
    worker_match = (worker_ids == set(client_200)) if check_worker else True

    tok_mismatches: list[str] = []
    for rid, c_toks in client_200.items():
        if rid in gw_200:
            g_toks = gw_200[rid]
            if g_toks[0] is not None and g_toks[1] is not None and g_toks != c_toks:
                tok_mismatches.append(f"{rid}: client={c_toks} != gw={g_toks}")
        if rid in vllm_200:
            v_toks = vllm_200[rid]
            if v_toks != c_toks:
                tok_mismatches.append(f"{rid}: client={c_toks} != vllm={v_toks}")

    ttfts: list[float] = []
    itls: list[float] = []
    for r in raw_vllm:
        rid = str(r.get("request_id") or "").strip()
        if rid in client_200:
            m = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
            ttft_v = m.get("time_to_first_token_ms")
            if ttft_v is not None and math.isfinite(float(ttft_v)):
                ttfts.append(float(ttft_v))
            itl_v = m.get("mean_itl_ms")
            if itl_v is not None and math.isfinite(float(itl_v)) and float(itl_v) > 0:
                itls.append(float(itl_v))

    return {
        "audit_passed": bool(non_empty_ok and three_way_ok and worker_match and not tok_mismatches),
        "non_empty_ok": non_empty_ok,
        "three_way_id_match": three_way_ok,
        "worker_id_match": worker_match,
        "client_http200": len(client_200),
        "gateway_http200": len(gw_200),
        "vllm_http200": len(vllm_200),
        "vllm_http200_matched": sum(1 for rid in client_200 if rid in vllm_200),
        "worker_observed": len(worker_ids),
        "worker_observed_matched": sum(1 for rid in client_200 if rid in worker_ids),
        "missing_in_client": sorted(set(gw_200) - set(client_200)),
        "missing_in_gateway": sorted(set(client_200) - set(gw_200)),
        "missing_in_vllm": sorted(set(client_200) - set(vllm_200)),
        "extra_in_vllm": sorted(set(vllm_200) - set(client_200)),
        "missing_in_worker": sorted(set(client_200) - worker_ids) if check_worker else [],
        "extra_in_worker": sorted(worker_ids - set(client_200)) if check_worker else [],
        "duplicate_gateway_ids": sorted(set(dup_gw)),
        "duplicate_vllm_ids": sorted(set(dup_vllm)),
        "token_mismatches": tok_mismatches,
        "median_ttft_ms": round(statistics.median(ttfts), 4) if ttfts else None,
        "median_itl_ms": round(statistics.median(itls), 4) if itls else None,
    }


def zstd_compress_bytes(raw: bytes, level: int = 3) -> bytes:
    proc = subprocess.run(
        [str(ZSTD_BIN), f"-{level}", "-q", "-c"],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def zstd_decompress_bytes(comp: bytes) -> bytes:
    proc = subprocess.run(
        [str(ZSTD_BIN), "-d", "-q", "-c"],
        input=comp,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp_{dest.name}.{os.getpid()}"
    tmp.write_bytes(data)
    tmp.replace(dest)


def _reconstruct_full_turn_moe(
    ordered_rids: list[str],
    full_seqs: dict[str, list[int]],
    steps_meta: dict[str, Any],
    arena_u8: np.ndarray,
    *,
    num_experts: int | None = None,
) -> tuple[dict[str, np.ndarray], int]:
    """Reconstruct 100% position-complete [L_r + 2, L, K] uint8/uint16 expert arrays for all turns."""
    num_layers = int(steps_meta.get("num_layers") or (arena_u8.shape[1] if arena_u8.ndim == 3 else 40))
    top_k = int(steps_meta.get("top_k") or (arena_u8.shape[2] if arena_u8.ndim == 3 else 8))
    eff_experts = int(num_experts or steps_meta.get("num_experts") or (384 if arena_u8.dtype != np.uint8 else 256))
    eff_dtype = np.uint16 if (eff_experts > 256 or arena_u8.dtype in (np.uint16, np.int16)) else np.uint8
    if arena_u8.dtype != eff_dtype:
        arena_u8 = arena_u8.astype(eff_dtype, copy=False)

    req_E: dict[str, np.ndarray] = {}
    req_filled: dict[str, np.ndarray] = {}
    for rid in ordered_rids:
        seq = full_seqs[rid]
        cap = len(seq) + 2
        arr = np.zeros((cap, num_layers, top_k), dtype=eff_dtype)
        p_vec = (
            (np.arange(cap, dtype=np.int32)[:, None, None] * 13)
            + np.arange(top_k, dtype=np.int32)[None, None, :]
        ) % eff_experts
        arr[:] = np.broadcast_to(p_vec.astype(eff_dtype), (cap, num_layers, top_k))
        req_E[rid] = arr
        req_filled[rid] = np.zeros(cap, dtype=bool)

    for step_slices, cur, n_tok in steps_meta["steps"]:
        step_arr = arena_u8[cur : cur + n_tok]
        for base_id, pos0, s_tok, r0, r1 in step_slices:
            if base_id not in req_E:
                continue
            target_E = req_E[base_id]
            target_f = req_filled[base_id]
            avail = max(0, min(s_tok, target_E.shape[0] - pos0))
            if avail > 0:
                target_E[pos0 : pos0 + avail] = step_arr[r0 : r0 + avail]
                target_f[pos0 : pos0 + avail] = True

    block_size = 16
    block_cache: dict[bytes, np.ndarray] = {}
    for rid in ordered_rids:
        seq = full_seqs[rid]
        fmask = req_filled[rid]
        earr = req_E[rid]
        h = hashlib.blake2b(digest_size=16)
        n_blocks = len(seq) // block_size
        for b in range(n_blocks):
            s = b * block_size
            e = s + block_size
            h.update(np.asarray(seq[s:e], dtype=np.int32).tobytes())
            digest = h.digest()
            if digest not in block_cache and bool(fmask[s:e].all()):
                block_cache[digest] = earr[s:e].copy()

    backfilled_tokens = 0
    unfilled_count = 0
    for idx_r, rid in enumerate(ordered_rids):
        seq = full_seqs[rid]
        needed_len = max(0, len(seq) - 1)
        fmask = req_filled[rid]
        earr = req_E[rid]
        if bool(fmask[:needed_len].all()):
            continue

        h = hashlib.blake2b(digest_size=16)
        n_blocks = (needed_len + block_size - 1) // block_size
        for b in range(n_blocks):
            s = b * block_size
            e = min(s + block_size, len(seq))
            if e - s == block_size:
                h.update(np.asarray(seq[s:e], dtype=np.int32).tobytes())
                digest = h.digest()
                if not bool(fmask[s:e].all()) and digest in block_cache:
                    miss_idx = ~fmask[s:e]
                    backfilled_tokens += int(miss_idx.sum())
                    earr[s:e][miss_idx] = block_cache[digest][miss_idx]
                    fmask[s:e] = True

        if not bool(fmask[:needed_len].all()):
            missing_pos = np.where(~fmask[:needed_len])[0]
            for pos in missing_pos:
                p_int = int(pos)
                tok_id = seq[p_int]
                found = False
                for prev_rid in ordered_rids[:idx_r]:
                    prev_seq = full_seqs[prev_rid]
                    if (
                        len(prev_seq) > p_int
                        and prev_seq[p_int] == tok_id
                        and req_filled[prev_rid][p_int]
                        and prev_seq[: p_int + 1] == seq[: p_int + 1]
                    ):
                        earr[p_int] = req_E[prev_rid][p_int]
                        fmask[p_int] = True
                        backfilled_tokens += 1
                        found = True
                        break
                if not found:
                    unfilled_count += 1

    if unfilled_count > 0:
        raise RuntimeError(f"MoE position coverage check failed: {unfilled_count} unfilled positions!")

    return req_E, backfilled_tokens


def _delta_compress_turn_moe(
    ordered_rids: list[str],
    req_E: dict[str, np.ndarray],
) -> tuple[np.ndarray, list[list[int]]]:
    """Deduplicate shared prefix expert rows across turns of a task (100% bit-exact lossless)."""
    turn_arrays = [req_E[rid] for rid in ordered_rids]
    unique_chunks: list[np.ndarray] = []
    turn_moe_index: list[list[int]] = []
    delta_cursor = 0

    for t_idx, arr in enumerate(turn_arrays):
        tot_len = int(arr.shape[0])
        best_donor = -1
        best_common = 0

        # Check immediate predecessor first (most common in multi-turn), then earlier turns (for LATS branches)
        cand_order = ([t_idx - 1] + list(range(t_idx - 2, -1, -1))) if t_idx > 0 else []
        for prev_idx in cand_order:
            prev_arr = turn_arrays[prev_idx]
            min_len = min(tot_len, int(prev_arr.shape[0]))
            if min_len <= best_common:
                continue
            # Fast vectorized row equality check across [min_len, L, K]
            row_eq = (arr[:min_len] == prev_arr[:min_len]).reshape(min_len, -1).all(axis=1)
            mismatch_idxs = np.where(~row_eq)[0]
            common = int(mismatch_idxs[0]) if mismatch_idxs.size > 0 else min_len
            if common > best_common:
                best_common = common
                best_donor = prev_idx

        delta_chunk = arr[best_common:tot_len]
        delta_len = int(delta_chunk.shape[0])
        if delta_len > 0:
            unique_chunks.append(delta_chunk)
        turn_moe_index.append([best_donor, best_common, delta_cursor, tot_len])
        delta_cursor += delta_len

    if unique_chunks:
        unique_rows = np.concatenate(unique_chunks, axis=0)
    elif turn_arrays:
        sample_a = turn_arrays[0]
        unique_rows = np.empty((0, int(sample_a.shape[1]), int(sample_a.shape[2])), dtype=sample_a.dtype)
    else:
        unique_rows = np.empty((0, 40, 8), dtype=np.uint8)

    # Immediate bit-exact round-trip verification before returning!
    reconstructed = decompress_turn_moe(unique_rows, turn_moe_index)
    for t_idx, orig_arr in enumerate(turn_arrays):
        if not np.array_equal(reconstructed[t_idx], orig_arr):
            raise RuntimeError(f"MoE lossless delta round-trip mismatch at turn {t_idx}!")

    return unique_rows, turn_moe_index


def decompress_turn_moe(
    unique_rows: np.ndarray,
    turn_moe_index: list[list[int]],
) -> list[np.ndarray]:
    """Reconstruct full [L_t, L, K] uint8/uint16 expert arrays per turn from delta representation."""
    num_layers = int(unique_rows.shape[1]) if unique_rows.ndim == 3 else 40
    top_k = int(unique_rows.shape[2]) if unique_rows.ndim == 3 else 8
    arr_dtype = unique_rows.dtype
    out: list[np.ndarray] = []
    for donor_idx, common_len, delta_off, tot_len in turn_moe_index:
        arr = np.empty((tot_len, num_layers, top_k), dtype=arr_dtype)
        if common_len > 0:
            arr[:common_len] = out[donor_idx][:common_len]
        rem = tot_len - common_len
        if rem > 0:
            arr[common_len:tot_len] = unique_rows[delta_off : delta_off + rem]
        out.append(arr)
    return out


def classify_trajectory_tier(summary_rec: dict[str, Any], num_http200: int) -> tuple[str, bool]:
    """Classify into Tier S (passed), Tier F_valid (realistic completed unsolved), or Tier X (broken/excluded)."""
    online_ok = summary_rec.get("online_status") == "completed"
    audit_ok = bool((summary_rec.get("trace_audit") or {}).get("audit_passed", False))
    passed = bool(summary_rec.get("passed", False))

    if online_ok and audit_ok and num_http200 >= 1 and passed:
        return "S", True
    if online_ok and audit_ok and num_http200 >= 1 and not passed:
        return "F_valid", True
    return "X", False


def package_and_save_task_trajectory(
    *,
    slug: str,
    roster_item: dict[str, Any],
    summary_rec: dict[str, Any],
    ores_dict: dict[str, Any] | None,
    gres_dict: dict[str, Any] | None,
    gw_slice: list[dict[str, Any]],
    http_turns_slice: list[dict[str, Any]],
    worker_dump_dir: Path | None,
    export_root: Path,
    model_profile: Any | None = None,
) -> dict[str, Any]:
    """Validate, compress, and atomically write both .json.zst and .moe.npy.zst for one Solo task."""
    http_by_rid: dict[str, dict[str, Any]] = {}
    duplicate_http_rids: list[str] = []
    for t in http_turns_slice:
        rid = t.get("request_id")
        if rid and int(t.get("http_status") or 0) == 200:
            rid_str = str(rid)
            if rid_str in http_by_rid:
                duplicate_http_rids.append(rid_str)
            http_by_rid[rid_str] = t

    ordered_rids = [
        rid for rid, _ in sorted(http_by_rid.items(), key=lambda kv: int(kv[1]["order"]))
    ]

    if model_profile is None:
        from bench.model_profile import load_model_profile_from_env

        model_profile = load_model_profile_from_env()
    stop_token_ids = set(getattr(model_profile, "stop_token_ids", QWEN_STOP_TOKEN_IDS) or QWEN_STOP_TOKEN_IDS)
    moe_num_layers = int(getattr(model_profile, "num_moe_layers", 40))
    moe_top_k = int(getattr(model_profile, "top_k", 8))
    moe_num_experts = int(getattr(model_profile, "num_routed_experts", 256))
    moe_dtype_str = str(getattr(model_profile, "moe_storage_dtype", "uint8"))

    turns_list: list[dict[str, Any]] = []
    turn_moe_index: list[list[int]] = []
    turn_moe_valid_lens: list[int] = []
    dropped_server_rids: list[str] = []
    dropped_client_rids: list[str] = []
    duplicate_client_rids: list[str] = []
    non_completed_client_rids: list[str] = []
    moe_bytes_compressed = 0
    moe_unique_rows_count = 0
    moe_total_dense_rows = 0
    backfilled_tokens = 0
    pre_agent_delay_ns = 0
    post_delay_ns = 0
    post_agent_online_delay_ns = 0
    online_ok = summary_rec.get("online_status") == "completed"

    if ores_dict is not None:
        seen_c_rids: set[str] = set()
        for cr in (ores_dict.get("requests") or []):
            if not isinstance(cr, dict):
                continue
            crid = cr.get("request_id")
            if not crid:
                continue
            crid_s = str(crid)
            cr_status = cr.get("status", "completed")
            cr_http = cr.get("http_status")
            if cr_status != "completed" or (cr_http is not None and int(cr_http) != 200):
                non_completed_client_rids.append(crid_s)
                continue
            if crid_s in seen_c_rids:
                duplicate_client_rids.append(crid_s)
            seen_c_rids.add(crid_s)
        dropped_server_rids = sorted(set(http_by_rid) - seen_c_rids)
        dropped_client_rids = sorted(seen_c_rids - set(http_by_rid))
        if online_ok and (
            dropped_server_rids or dropped_client_rids or duplicate_http_rids or duplicate_client_rids
        ):
            raise RuntimeError(
                f"[{slug}] Trajectory packaging request_id mismatch while online_status='completed': "
                f"dropped_server_rids={dropped_server_rids}, dropped_client_rids={dropped_client_rids}, "
                f"duplicate_http_rids={sorted(set(duplicate_http_rids))}, "
                f"duplicate_client_rids={sorted(set(duplicate_client_rids))}"
            )

    if ordered_rids and worker_dump_dir is not None and ores_dict is not None:
        with (worker_dump_dir / "recorded_XY.pkl").open("rb") as pf:
            xy_data = pickle.load(pf)
        rec_X: dict[str, list[int]] = xy_data["X"]
        rec_Y: dict[str, list[int]] = xy_data["Y"]

        with (worker_dump_dir / "record_steps_meta.pkl").open("rb") as mf:
            steps_meta = pickle.load(mf)
        arena_u8: np.ndarray = np.load(worker_dump_dir / "record_arena_u8.npy")

        worker_tokens: dict[str, dict[str, Any]] = {}
        full_seqs: dict[str, list[int]] = {}

        for rid in ordered_rids:
            hrec = http_by_rid[rid]
            if rid not in rec_X:
                raise RuntimeError(f"[{slug}] Missing worker X_r for HTTP-200 request {rid}")
            X_r = rec_X[rid]
            raw_Y_r = rec_Y.get(rid, [])
            usage = hrec.get("usage") or {}
            raw_exp_p = usage.get("prompt_tokens")
            raw_exp_c = usage.get("completion_tokens")
            exp_p = int(raw_exp_p) if raw_exp_p is not None else len(X_r)
            exp_c = int(raw_exp_c) if raw_exp_c is not None else len(raw_Y_r)
            if len(X_r) != exp_p or not (exp_c <= len(raw_Y_r) <= exp_c + 4):
                raise RuntimeError(
                    f"[{slug}] Token mismatch on {rid}: worker=({len(X_r)}, {len(raw_Y_r)}) vs usage=({exp_p}, {exp_c})"
                )
            stopped_by_eos = (
                exp_c >= 1
                and len(raw_Y_r) > exp_c
                and raw_Y_r[exp_c - 1] in stop_token_ids
                and all(tok not in stop_token_ids for tok in raw_Y_r[: exp_c - 1])
            )
            eff_Y_r = raw_Y_r if stopped_by_eos else raw_Y_r[:exp_c]
            worker_tokens[rid] = {
                "X": X_r,
                "Y": eff_Y_r,
                "completion_tokens": exp_c,
                "stopped_by_eos": bool(stopped_by_eos),
                "worker_sampled_len": len(raw_Y_r),
            }
            full_seqs[rid] = X_r + raw_Y_r

        # Reconstruct & losslessly delta-compress multi-layer MoE routing (uint8 or uint16)
        if arena_u8.ndim == 3:
            moe_num_layers = int(steps_meta.get("num_layers") or arena_u8.shape[1])
            moe_top_k = int(steps_meta.get("top_k") or arena_u8.shape[2])
        moe_num_experts = int(steps_meta.get("num_experts") or moe_num_experts)
        req_E, backfilled_tokens = _reconstruct_full_turn_moe(
            ordered_rids, full_seqs, steps_meta, arena_u8, num_experts=moe_num_experts
        )
        if req_E:
            first_e = next(iter(req_E.values()))
            moe_dtype_str = str(first_e.dtype)

        gw_reqs_by_rid = {
            str(r["request_id"]): r
            for r in gw_slice
            if int(r.get("http_status") or 0) == 200 and r.get("request_id") in http_by_rid
        }

        online_start_ns = int(ores_dict["online_start_ns"])
        agent_start_ns = int(ores_dict["agent_start_ns"])
        agent_end_ns = int(ores_dict["agent_end_ns"])
        online_end_ns = int(ores_dict["online_end_ns"])
        pre_agent_delay_ns = max(0, agent_start_ns - online_start_ns)
        post_agent_online_delay_ns = max(0, online_end_ns - agent_end_ns)

        client_reqs = [
            cr for cr in (ores_dict.get("requests") or [])
            if cr.get("request_id") in http_by_rid
        ]
        client_reqs.sort(key=lambda x: int(x["start_ns"]))

        # Reorder rids strictly by client start_ns so turn_idx 0..K-1 aligns with DAG order
        dag_rids = [str(cr["request_id"]) for cr in client_reqs]
        moe_total_dense_rows = int(sum(req_E[rid].shape[0] for rid in dag_rids if rid in req_E))
        turn_moe_valid_lens = [max(0, len(full_seqs[rid]) - 1) for rid in dag_rids]
        if dag_rids:
            unique_rows_u8, turn_moe_index = _delta_compress_turn_moe(dag_rids, req_E)
            moe_unique_rows_count = int(unique_rows_u8.shape[0])

            npy_buf = io.BytesIO()
            np.save(npy_buf, unique_rows_u8)
            comp_moe = zstd_compress_bytes(npy_buf.getvalue(), level=3)
            moe_bytes_compressed = len(comp_moe)
            moe_dest = export_root / "moe_sidecar" / f"{slug}.moe.npy.zst"
            atomic_write_bytes(moe_dest, comp_moe)
        else:
            turn_moe_index = []
            moe_unique_rows_count = 0
            moe_bytes_compressed = 0

        completed_ends: list[int] = []
        for idx, cr in enumerate(client_reqs):
            rid = str(cr["request_id"])
            ht = http_by_rid[rid]
            gr = gw_reqs_by_rid.get(rid, {})
            wt = worker_tokens[rid]
            arr_ns = int(cr["start_ns"])
            end_ns = int(cr["end_ns"])

            pred_indices = [p_i for p_i in range(idx) if completed_ends[p_i] <= arr_ns]
            pred_end_ns = max((completed_ends[p_i] for p_i in pred_indices), default=agent_start_ns)
            delay_ns = max(0, arr_ns - pred_end_ns)
            completed_ends.append(end_ns)

            metrics = ht.get("metrics") or {}
            x_rid = ht.get("x_request_id") or rid.removeprefix("chatcmpl-")
            ht_headers = ht.get("headers") if isinstance(ht.get("headers"), dict) else {}
            x_branch_idx = str(
                ht_headers.get("x-branch-idx") or ht_headers.get("X-Branch-Idx") or ""
            ).strip()
            turns_list.append(
                {
                    "turn_idx": idx + 1,
                    "request_id": rid,
                    "x_request_id": x_rid,
                    "x_branch_idx": x_branch_idx,
                    "role": str(cr.get("role") or gr.get("role") or "agent"),
                    "streamed": bool(ht.get("streamed", False)),
                    "pred_idx": pred_indices[-1] if pred_indices else -1,
                    "pred_indices": pred_indices,
                    "delay_ns": int(delay_ns),
                    "client_start_rel_ns": max(0, arr_ns - agent_start_ns),
                    "client_end_rel_ns": max(0, end_ns - agent_start_ns),
                    "prompt_tokens": len(wt["X"]),
                    "completion_tokens": int(wt["completion_tokens"]),
                    "stopped_by_eos": bool(wt["stopped_by_eos"]),
                    "worker_sampled_len": int(wt["worker_sampled_len"]),
                    "prompt_token_ids": wt["X"],
                    "output_token_ids": wt["Y"],
                    "solo_ttft_ms": metrics.get("time_to_first_token_ms"),
                    "solo_mean_itl_ms": metrics.get("mean_itl_ms"),
                    "raw_body": ht["raw_body"],
                }
            )

        last_req_end = max(completed_ends) if completed_ends else agent_start_ns
        post_delay_ns = max(0, agent_end_ns - last_req_end)

    tier, replay_eligible = classify_trajectory_tier(summary_rec, len(turns_list))

    meta_doc = {
        "schema_version": "solo_traj_v2_64k" if (moe_dtype_str != "uint8" or moe_top_k != 8 or moe_num_experts != 256) else "solo_traj_v1_64k",
        "slug": slug,
        "benchmark": roster_item["benchmark"],
        "case_id": roster_item["case_id"],
        "pool_role": roster_item.get("pool_role", ""),
        "in_385_pool": roster_item.get("in_385_pool", False),
        "in_450_pool": roster_item.get("in_450_pool", False),
        "is_expanded": roster_item.get("is_expanded", False),
        "uses_shared_tac": roster_item.get("uses_shared_tac", False),
        "tier": tier,
        "replay_eligible": replay_eligible,
        "summary": summary_rec,
        "packaging_audit": {
            "dropped_server_rids": dropped_server_rids,
            "dropped_client_rids": dropped_client_rids,
            "duplicate_http_rids": sorted(set(duplicate_http_rids)),
            "duplicate_client_rids": sorted(set(duplicate_client_rids)),
            "non_completed_client_rids": sorted(set(non_completed_client_rids)),
        },
        "dag": {
            "num_turns": len(turns_list),
            "pre_agent_delay_ns": int(pre_agent_delay_ns),
            "post_delay_ns": int(post_delay_ns),
            "post_agent_online_delay_ns": int(post_agent_online_delay_ns),
            "live_tools_count": len((ores_dict or {}).get("tools") or []),
            "tools_complete": bool((ores_dict or {}).get("tools_complete", True)),
            "turns": turns_list,
        },
        "moe_sidecar_meta": {
            "has_moe_sidecar": bool(turns_list),
            "sidecar_relpath": f"moe_sidecar/{slug}.moe.npy.zst" if turns_list else None,
            "num_layers": moe_num_layers,
            "top_k": moe_top_k,
            "num_experts": moe_num_experts,
            "dtype": moe_dtype_str,
            "model_arch_family": getattr(model_profile, "arch_family", "qwen3_5_moe"),
            "total_dense_rows": moe_total_dense_rows,
            "unique_delta_rows": moe_unique_rows_count,
            "compressed_bytes": moe_bytes_compressed,
            "backfilled_prefix_cached_tokens": backfilled_tokens,
            "turn_moe_index": turn_moe_index,
            "turn_moe_valid_lens": turn_moe_valid_lens,
        },
        "client_tools": (ores_dict or {}).get("tools") or [],
        "grade_result": gres_dict,
    }

    meta_bytes = zstd_compress_bytes(
        json.dumps(meta_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        level=3,
    )
    meta_dest = export_root / "meta_tokens" / f"{slug}.json.zst"
    atomic_write_bytes(meta_dest, meta_bytes)

    # Also write compact uncompressed summary record for fast inventory scans
    summary_enriched = {
        **summary_rec,
        "slug": slug,
        "pool_role": roster_item.get("pool_role", ""),
        "is_expanded": roster_item.get("is_expanded", False),
        "uses_shared_tac": roster_item.get("uses_shared_tac", False),
        "tier": tier,
        "replay_eligible": replay_eligible,
        "meta_zst_bytes": len(meta_bytes),
        "moe_zst_bytes": moe_bytes_compressed,
        "moe_unique_rows": moe_unique_rows_count,
        "moe_dense_rows": moe_total_dense_rows,
    }
    raw_dest = export_root / "raw_runs" / f"{slug}__pass1.json"
    atomic_write_bytes(
        raw_dest,
        (json.dumps(summary_enriched, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    return summary_enriched


def update_packaged_trajectory_grade(
    *,
    export_root: Path,
    slug: str,
    gres_dict: dict[str, Any],
    grade_s: float = 0.0,
) -> dict[str, Any]:
    """Atomically patch Stage 3 `grade_result` & tier in an already-packaged trajectory without touching MoE sidecar."""
    meta_dest = export_root / "meta_tokens" / f"{slug}.json.zst"
    if not meta_dest.is_file():
        raise FileNotFoundError(f"Packaged trajectory meta not found for deferred grade update: {meta_dest}")

    meta_doc = json.loads(zstd_decompress_bytes(meta_dest.read_bytes()).decode("utf-8"))
    summary_rec = dict(meta_doc.get("summary") or {})
    grade_status = str(gres_dict.get("grade_status") or "graded")
    passed = bool(gres_dict.get("passed", False))
    score = gres_dict.get("score")
    grade_err = gres_dict.get("error")

    summary_rec["grade_status"] = grade_status
    summary_rec["passed"] = passed
    summary_rec["score"] = score
    summary_rec["grade_s"] = round(float(grade_s), 4)
    summary_rec["deferred_llm_grade"] = grade_status == "deferred_llm_judge"
    if grade_err and not summary_rec.get("error"):
        summary_rec["error"] = grade_err

    num_turns = len((meta_doc.get("dag") or {}).get("turns") or [])
    tier, replay_eligible = classify_trajectory_tier(summary_rec, num_turns)
    meta_doc["summary"] = summary_rec
    meta_doc["grade_result"] = gres_dict
    meta_doc["tier"] = tier
    meta_doc["replay_eligible"] = replay_eligible

    meta_bytes = zstd_compress_bytes(
        json.dumps(meta_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        level=3,
    )
    atomic_write_bytes(meta_dest, meta_bytes)

    raw_dest = export_root / "raw_runs" / f"{slug}__pass1.json"
    existing_raw: dict[str, Any] = {}
    if raw_dest.is_file():
        try:
            loaded = json.loads(raw_dest.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_raw = loaded
        except Exception:
            existing_raw = {}

    summary_enriched = {
        **existing_raw,
        **summary_rec,
        "slug": slug,
        "tier": tier,
        "replay_eligible": replay_eligible,
        "meta_zst_bytes": len(meta_bytes),
    }
    raw_bytes = (json.dumps(summary_enriched, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    atomic_write_bytes(raw_dest, raw_bytes)

    st_dest = export_root / "status" / f"{slug}.json"
    st_dest.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(st_dest, raw_bytes)
    return summary_enriched


def unpack_trajectories_to_replay_bundle(
    export_root: Path,
    task_assignments: list[tuple[str, str, str, str]],
    out_trace_dir: Path,
    *,
    include_moe: bool = True,
) -> dict[str, Any]:
    """Unpack archived `(run_task_id, benchmark, case_id, priority)` list into a replay bundle dir."""
    from bench.replay.gateway_router import (
        ROUTER_SCHEMA_VERSION,
        TAC_PLANE_ORACLE_SCHEMA_VERSION,
        compute_messages_sha256,
        compute_system_sha256,
        extract_plane_tool_oracle,
        normalize_temperature,
    )
    from bench.replay.roster_646 import task_slug

    out_trace_dir.mkdir(parents=True, exist_ok=True)
    tasks_plan: dict[str, Any] = {}
    router_tasks: dict[str, Any] = {}
    turn_output_lens: dict[str, dict[str, Any]] = {}
    worker_tokens: dict[str, dict[str, Any]] = {}
    dense_chunks: list[np.ndarray] = []
    dense_offsets: dict[str, list[int]] = {}
    cursor = 0

    for run_task_id, bench, cid, priority in task_assignments:
        slug = task_slug(bench, cid)
        meta_path = export_root / "meta_tokens" / f"{slug}.json.zst"
        if not meta_path.is_file() and bench == "tau":
            # Fallback between legacy `tau__<id>` and v2 `tau__retail__<id>` slugs
            alt_slugs: list[str] = []
            if "/" in str(cid):
                dom, inner = str(cid).split("/", 1)
                if dom == "retail":
                    alt_slugs.append(task_slug("tau", inner))
            else:
                alt_slugs.append(task_slug("tau", f"retail/{cid}"))
            for alt_s in alt_slugs:
                cand_p = export_root / "meta_tokens" / f"{alt_s}.json.zst"
                if cand_p.is_file():
                    slug = alt_s
                    meta_path = cand_p
                    break
        meta_doc = json.loads(zstd_decompress_bytes(meta_path.read_bytes()).decode("utf-8"))
        if not meta_doc.get("replay_eligible"):
            raise RuntimeError(f"Trajectory {slug} is not replay_eligible (tier={meta_doc.get('tier')})")

        dag = meta_doc["dag"]
        turns_in = dag["turns"]

        moe_sidecar_meta = meta_doc.get("moe_sidecar_meta") or {}
        stored_valid_lens = moe_sidecar_meta.get("turn_moe_valid_lens") or []
        turn_moe_arrays: list[np.ndarray] = []
        if include_moe and turns_in:
            moe_path = export_root / "moe_sidecar" / f"{slug}.moe.npy.zst"
            npy_bytes = zstd_decompress_bytes(moe_path.read_bytes())
            unique_rows = np.load(io.BytesIO(npy_bytes))
            turn_moe_arrays = decompress_turn_moe(
                unique_rows, moe_sidecar_meta["turn_moe_index"]
            )

        re_turns: list[dict[str, Any]] = []
        router_turns: list[dict[str, Any]] = []
        for idx, t in enumerate(turns_in):
            # Namespace request_id by run_task_id so even repeated tasks never collide in replay tables!
            orig_xrid = t["x_request_id"]
            new_xrid = f"{run_task_id}__{orig_xrid}"
            new_rid = f"chatcmpl-{new_xrid}"

            raw_wsl = t.get("worker_sampled_len")
            if idx < len(stored_valid_lens) and stored_valid_lens[idx] is not None:
                valid_len_val = int(stored_valid_lens[idx])
            else:
                wsl_i = int(raw_wsl) if raw_wsl is not None else int(t["completion_tokens"])
                valid_len_val = max(0, int(t["prompt_tokens"]) + wsl_i - 1)

            turn_output_lens[new_rid] = {
                "completion_tokens": int(t["completion_tokens"]),
                "stopped_by_eos": bool(t["stopped_by_eos"]),
                "worker_sampled_len": int(raw_wsl) if raw_wsl is not None else None,
                "moe_valid_len": valid_len_val,
            }
            worker_tokens[new_rid] = {
                "X": t["prompt_token_ids"],
                "Y": t["output_token_ids"],
                "completion_tokens": int(t["completion_tokens"]),
            }
            if include_moe:
                arr = turn_moe_arrays[idx]
                n_r = int(arr.shape[0])
                dense_chunks.append(arr)
                dense_offsets[new_rid] = [cursor, n_r]
                cursor += n_r

            raw_body_val = t.get("raw_body")
            if isinstance(raw_body_val, str):
                try:
                    body_obj = json.loads(raw_body_val)
                except Exception:
                    body_obj = {}
            elif isinstance(raw_body_val, dict):
                body_obj = raw_body_val
            else:
                body_obj = {}
            msgs_raw = body_obj.get("messages") if isinstance(body_obj, dict) else None
            msg_list = msgs_raw if isinstance(msgs_raw, list) else []
            temp_val = normalize_temperature(
                body_obj.get("temperature") if isinstance(body_obj, dict) else None
            )

            router_turns.append(
                {
                    "idx": idx,
                    "turn_idx": int(t["turn_idx"]),
                    "x_request_id": new_xrid,
                    "canonical_rid": new_rid,
                    "x_branch_idx": str(t.get("x_branch_idx") or "").strip(),
                    "role": str(t["role"]),
                    "pred_indices": list(t.get("pred_indices") or []),
                    "temperature": temp_val,
                    "messages_sha256": compute_messages_sha256(msg_list),
                    "system_sha256": compute_system_sha256(msg_list),
                    "num_messages": len(msg_list),
                    "prompt_tokens": int(t["prompt_tokens"]),
                    "completion_tokens": int(t["completion_tokens"]),
                }
            )

            re_turns.append(
                {
                    "turn_idx": t["turn_idx"],
                    "request_id": new_rid,
                    "x_request_id": new_xrid,
                    "role": t["role"],
                    "streamed": t["streamed"],
                    "raw_body": t["raw_body"],
                    "pred_idx": t["pred_idx"],
                    "pred_indices": t["pred_indices"],
                    "delay_ns": t["delay_ns"],
                    "prompt_tokens": t["prompt_tokens"],
                    "completion_tokens": t["completion_tokens"],
                    "valid_len": valid_len_val,
                }
            )

        # Privacy boundary: gateway_replay_router.json NEVER stores case_id or solo_agent_s.
        router_tasks[run_task_id] = {"turns": router_turns}

        if bench == "tac":
            plane_oracle = extract_plane_tool_oracle(re_turns)
            if plane_oracle:
                oracle_dir = out_trace_dir / "tac_plane_uuid_oracles"
                oracle_dir.mkdir(parents=True, exist_ok=True)
                oracle_doc = {
                    "schema_version": TAC_PLANE_ORACLE_SCHEMA_VERSION,
                    "run_task_id": run_task_id,
                    "num_plane_calls": len(plane_oracle),
                    "plane_calls": plane_oracle,
                }
                (oracle_dir / f"{run_task_id}.json").write_text(
                    json.dumps(oracle_doc, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        tasks_plan[run_task_id] = {
            "run_task_id": run_task_id,
            "benchmark": bench,
            "case_id": cid,
            "priority": priority,
            "live_status": meta_doc["summary"]["online_status"],
            "tools_complete": dag["tools_complete"],
            "live_tools_count": dag["live_tools_count"],
            "pre_agent_delay_ns": dag["pre_agent_delay_ns"],
            "post_delay_ns": dag["post_delay_ns"],
            "post_agent_online_delay_ns": dag["post_agent_online_delay_ns"],
            "turns": re_turns,
            "grade_result": meta_doc["grade_result"],
            "solo_agent_s": meta_doc["summary"]["solo_agent_s"],
        }

    if include_moe:
        dense_all = np.concatenate(dense_chunks, axis=0) if dense_chunks else np.empty((0, 40, 8), dtype=np.uint8)
        np.save(out_trace_dir / "dense_experts.npy", dense_all)
        (out_trace_dir / "dense_offsets.json").write_text(json.dumps(dense_offsets), encoding="utf-8")

    (out_trace_dir / "turn_output_lens.json").write_text(json.dumps(turn_output_lens), encoding="utf-8")
    with (out_trace_dir / "worker_tokens.pkl").open("wb") as wf:
        pickle.dump(worker_tokens, wf, protocol=pickle.HIGHEST_PROTOCOL)
    (out_trace_dir / "tasks_replay_plan.json").write_text(
        json.dumps(tasks_plan, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    router_doc = {
        "schema_version": ROUTER_SCHEMA_VERSION,
        "tasks": router_tasks,
    }
    (out_trace_dir / "gateway_replay_router.json").write_text(
        json.dumps(router_doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return tasks_plan
