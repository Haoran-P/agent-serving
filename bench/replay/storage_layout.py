"""Canonical Scheme A Replay Storage Layout, Validator, Initializer & Indexer (L1 Core).

Pure Python 3.11 standard library ONLY (zero top-level ``bench.*`` imports) so direct
script execution (``python bench/replay/storage_layout.py status-line``) completes in
~25ms and preserves the ``benchctl status < 0.50s`` latency budget.

Canonical directory grammar (Scheme A — strictly uniform 3-level experiment roots):
    <replays_root>/
      INDEX.md
      index.json
      analysis/
      _archive/
      <model>/                          # qwen3.6 | qwen4 | dsv41 | glm53 | dsv4 | qwen3.8 | minimax3.1
        <category>/                     # baseline | stress | ablations | policies
          <experiment>/                 # lowercase ASCII slug: ^[a-z0-9][a-z0-9_-]{0,63}$
            manifest.json
            README.md
            arrivals/[M0..M6/]
            reports/
            scripts/
            [monitors/, logs/, _aux/]   # experiment-level shared dirs (exempt from VALID_AUX_BUCKETS)
            <engine>/                   # vllm | sglang | lmdeploy | trtllm
              [M0..M6/]                 # optional scenario subdir (layout_mode="by_scenario")
                runs/<run_id>/
                monitors/
                waveforms/
                _aux/<bucket>/<run_id>/ # bucket in (warmup, calib, failed, jit_contaminated, archived)
              logs/
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Sequence

STORAGE_LAYOUT_SCHEMA_VERSION: int = 1

DEFAULT_COLD_ROOT: Path = Path(
    os.environ.get(
        "BENCH_COLD_ROOT",
        "/XYAIFS00/HDD_POOL/hitsz_miaozhang/hitsz_miaozhang_1/agent_serving",
    )
)

VALID_CATEGORIES: tuple[str, ...] = ("baseline", "stress", "ablations", "policies")
VALID_ENGINES: tuple[str, ...] = ("vllm", "sglang", "lmdeploy", "trtllm")
VALID_AUX_BUCKETS: tuple[str, ...] = ("warmup", "calib", "failed", "jit_contaminated", "archived")

RESERVED_REPLAYS_TOP_DIRS: frozenset[str] = frozenset({"analysis", "_archive"})
RESERVED_EXP_SUBDIRS: frozenset[str] = frozenset({"arrivals", "reports", "scripts", "monitors", "logs", "_aux"})
RESERVED_ENGINE_SUBDIRS: frozenset[str] = frozenset({"runs", "monitors", "waveforms", "logs", "_aux"})
FORBIDDEN_SLUGS: frozenset[str] = frozenset(
    {
        "others",
        "other",
        "misc",
        "tmp",
        "temp",
        "backup",
        "bak",
        "old",
        "untitled",
        "default_tmp",
    }
)

WORKSPACES_LEGACY_CUTOFF_UTC: str = "2026-12-16T00:00:00Z"

MODEL_SLUG_RE = re.compile(r"^[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*$")
EXP_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SCENARIO_SUBDIR_RE = re.compile(r"^M[0-9]{1,2}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

CANONICAL_MODEL_ALIASES: dict[str, str] = {
    # Qwen3.6
    "qwen3.6": "qwen3.6",
    "qwen36": "qwen3.6",
    "qwen3.6-35b-a3b": "qwen3.6",
    "qwen3_5_moe": "qwen3.6",
    "qwen3.5": "qwen3.6",
    "qwen35": "qwen3.6",
    # Qwen3.8 (checked BEFORE qwen4 because HF model_type is qwen4_exp!)
    "qwen3.8": "qwen3.8",
    "qwen38": "qwen3.8",
    "qwen3.8-flash-next": "qwen3.8",
    "qwen4_exp": "qwen3.8",
    # Qwen4
    "qwen4": "qwen4",
    "qwen4-35b-a3b": "qwen4",
    "qwen4_moe": "qwen4",
    # DeepSeek-V4.1 (checked BEFORE dsv4!)
    "dsv41": "dsv41",
    "dsv4.1": "dsv41",
    "deepseek-v4.1": "dsv41",
    "deepseek-v4.1-flash": "dsv41",
    "deepseek-v4.1-flash-1017": "dsv41",
    "deepseek_v41": "dsv41",
    "deepseek_v41_text": "dsv41",
    # DeepSeek-V4
    "dsv4": "dsv4",
    "deepseek-v4": "dsv4",
    "deepseek-v4-flash": "dsv4",
    "deepseek-v4-flash-0731": "dsv4",
    "deepseek_v4": "dsv4",
    # GLM-5.3
    "glm53": "glm53",
    "glm-5.3": "glm53",
    "glm5.3": "glm53",
    "glm-5.3-flash": "glm53",
    "glm5_next": "glm53",
    # MiniMax-M3.1
    "minimax3.1": "minimax3.1",
    "minimax-m3.1": "minimax3.1",
    "minimax-m3.1-flash": "minimax3.1",
    "minimax_m3_vl": "minimax3.1",
    "minimax-m3.1-vl": "minimax3.1",
}

# Ordered most-specific first (qwen3.8 before qwen4; dsv41 before dsv4).
_MODEL_SUBSTRING_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("qwen3.8", "qwen3_8", "qwen38", "qwen4_exp"), "qwen3.8"),
    (("qwen3.6", "qwen3_6", "qwen36", "qwen3_5", "qwen3.5"), "qwen3.6"),
    (("qwen4",), "qwen4"),
    (
        (
            "deepseek-v4.1",
            "deepseek_v4.1",
            "deepseek_v41",
            "deepseek-v41",
            "dsv4.1",
            "dsv41",
            "v4.1",
            "v41",
        ),
        "dsv41",
    ),
    (("deepseek-v4", "deepseek_v4", "dsv4"), "dsv4"),
    (("glm-5.3", "glm5.3", "glm53", "glm5_next"), "glm53"),
    (("minimax",), "minimax3.1"),
)

_NON_STRICT_ENGINE_ALIASES: dict[str, str] = {
    "vllm": "vllm",
    "v034": "vllm",
    "v035": "vllm",
    "vllm034": "vllm",
    "vllm035": "vllm",
    "vllm-qwen4": "vllm",
    "vllm_qwen4": "vllm",
    "sglang": "sglang",
    "lmdeploy": "lmdeploy",
    "trtllm": "trtllm",
    "trt": "trtllm",
    "tensorrt-llm": "trtllm",
    "tensorrt_llm": "trtllm",
}

_WORKSPACE_RUN_DIR_NAMES: frozenset[str] = frozenset(
    {
        "runs",
        "runs_vllm",
        "runs_sglang",
        "runs_lmdeploy",
        "runs_trtllm",
        "runs_warmup",
        "runs_failed",
        "runs_calib",
        "runs_calib_r1",
        "runs_calib_r2",
        "runs_calib_r2_nobg",
        "backup_replays",
    }
)
_WORKSPACE_BACKUP_RUN_DIR_NAMES: frozenset[str] = frozenset({"backup_replays"})
_RUN_MARKER_FILES: tuple[str, ...] = ("multi-engine-replay-summary.json", "run-config.json")
_WORKSPACE_SKIP_DIRS: frozenset[str] = frozenset({".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch_to_utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso_to_epoch(iso_str: str) -> float:
    raw = str(iso_str).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _abspath(path: Path | str) -> Path:
    """Normalize a path without dereferencing symlinks (avoids touching /XYFS02)."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _relative_to_if_under(path: Path, root: Path) -> Path | None:
    try:
        return path.relative_to(root)
    except ValueError:
        return None


def get_cold_root(cold_root: Path | str | None = None) -> Path:
    if cold_root is not None:
        return Path(cold_root)
    env_val = os.environ.get("BENCH_COLD_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_COLD_ROOT


def get_replays_root(
    replays_root: Path | str | None = None,
    *,
    cold_root: Path | str | None = None,
) -> Path:
    if replays_root is not None:
        return Path(replays_root)
    if cold_root is not None:
        return Path(cold_root) / "replays"
    env_val = os.environ.get("BENCH_REPLAYS_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    return get_cold_root() / "replays"


def _match_known_model_token(token: str) -> str | None:
    low = token.strip().lower()
    if not low:
        return None
    if low in CANONICAL_MODEL_ALIASES:
        return CANONICAL_MODEL_ALIASES[low]
    for patterns, canonical in _MODEL_SUBSTRING_RULES:
        for pat in patterns:
            if pat in low:
                return canonical
    return None


def resolve_model_slug(
    explicit_alias: str | None = None,
    *,
    model_id: str | None = None,
    model_path: Path | str | None = None,
    arch_family: str | None = None,
) -> str:
    """Resolve a canonical model directory slug from alias, model_id, model_path, or arch_family.

    Resolution precedence: explicit_alias -> model_id -> basename(model_path) -> arch_family.
    Matches qwen3.8 before qwen4 (because Qwen3.8 HF model_type is 'qwen4_exp') and
    dsv41 before dsv4.
    """
    if explicit_alias is not None:
        raw = str(explicit_alias).strip()
        if not raw:
            raise ValueError("Model alias cannot be empty; expected e.g. 'qwen3.6', 'qwen4', or 'dsv41'.")
        if not raw.isascii() or "," in raw or any(ch.isspace() for ch in raw) or ".." in raw:
            raise ValueError(
                f"Invalid model alias {explicit_alias!r}: must be pure ASCII without spaces, commas, or '..'."
            )
        if "/" in raw or "\\" in raw:
            # Allow full checkpoint paths only when the final path component maps to a known canonical model.
            tail = raw.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]
            matched_tail = _match_known_model_token(tail)
            if matched_tail is not None:
                return matched_tail
            raise ValueError(
                f"Invalid model alias {explicit_alias!r}: path separators are not allowed unless basename matches a known checkpoint."
            )
        matched = _match_known_model_token(raw)
        if matched is not None:
            return matched
        low = raw.lower()
        if MODEL_SLUG_RE.match(low) and low not in RESERVED_REPLAYS_TOP_DIRS and low not in FORBIDDEN_SLUGS:
            return low
        raise ValueError(
            f"Unrecognized or invalid model slug {explicit_alias!r}; use a canonical alias like "
            "'qwen3.6', 'qwen4', 'dsv41', 'glm53', 'dsv4', 'qwen3.8', or 'minimax3.1'."
        )

    path_tail: str | None = None
    if model_path is not None:
        raw_p = str(model_path).strip().rstrip("/\\")
        if raw_p:
            path_tail = raw_p.replace("\\", "/").rsplit("/", 1)[-1]

    candidates: list[tuple[str, str | None]] = [
        ("model_id", model_id),
        ("model_path", path_tail),
        ("arch_family", arch_family),
    ]
    for source_name, cand in candidates:
        if cand is None:
            continue
        raw = str(cand).strip()
        if not raw:
            continue
        if not raw.isascii() or "," in raw:
            raise ValueError(f"Invalid {source_name} {cand!r}: non-ASCII or comma characters are forbidden.")
        matched = _match_known_model_token(raw)
        if matched is not None:
            return matched
        if source_name in ("model_id", "model_path"):
            low = raw.lower()
            if (
                not any(ch.isspace() for ch in low)
                and "/" not in low
                and "\\" not in low
                and MODEL_SLUG_RE.match(low)
                and low not in RESERVED_REPLAYS_TOP_DIRS
                and low not in FORBIDDEN_SLUGS
            ):
                return low

    raise ValueError(
        "Unable to resolve canonical model slug from empty or unrecognized inputs "
        f"(model_id={model_id!r}, model_path={model_path!r}, arch_family={arch_family!r})."
    )


def normalize_engine_slug(raw: str, *, strict: bool = True) -> str:
    """Validate or normalize an engine directory slug."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Engine name cannot be empty; expected one of {VALID_ENGINES}.")
    val = raw.strip()
    if not val.isascii() or any(ch.isspace() for ch in val) or "," in val:
        raise ValueError(f"Invalid engine slug {raw!r}; expected one of {VALID_ENGINES}.")
    if strict:
        if val not in VALID_ENGINES:
            hint = _NON_STRICT_ENGINE_ALIASES.get(val.lower())
            extra = f" (use canonical {hint!r} instead)" if hint else ""
            raise ValueError(f"Invalid engine slug {raw!r}; expected one of {VALID_ENGINES}{extra}.")
        return val
    mapped = _NON_STRICT_ENGINE_ALIASES.get(val.lower())
    if mapped is None:
        raise ValueError(f"Unrecognized engine alias {raw!r}; expected one of {VALID_ENGINES}.")
    return mapped


def validate_slug(value: str, *, kind: str = "experiment") -> str:
    """Strictly validate a Scheme A directory slug for a specific path level."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid {kind} slug {value!r}: must be a non-empty ASCII string.")
    if value != value.strip():
        raise ValueError(f"Invalid {kind} slug {value!r}: leading/trailing whitespace is forbidden.")
    if not value.isascii():
        raise ValueError(
            f"Invalid {kind} slug {value!r}: non-ASCII characters (e.g. Chinese) are forbidden in Scheme A directory names."
        )
    if any(ch.isspace() for ch in value):
        raise ValueError(f"Invalid {kind} slug {value!r}: whitespace is forbidden; use '_' or '-' instead.")
    if "," in value:
        raise ValueError(f"Invalid {kind} slug {value!r}: commas are forbidden (did you mean '.'?).")
    if "'" in value or '"' in value:
        raise ValueError(f"Invalid {kind} slug {value!r}: quotes are forbidden.")
    if "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"Invalid {kind} slug {value!r}: path separators and '..' are forbidden.")
    if value.startswith(".") or value.startswith("-"):
        raise ValueError(f"Invalid {kind} slug {value!r}: leading '.' or '-' is forbidden.")

    if kind == "model":
        if value in RESERVED_REPLAYS_TOP_DIRS:
            raise ValueError(
                f"Invalid model slug {value!r}: reserved top-level replays directory ({sorted(RESERVED_REPLAYS_TOP_DIRS)})."
            )
        if value in FORBIDDEN_SLUGS:
            raise ValueError(f"Invalid model slug {value!r}: generic/forbidden slug name.")
        if not MODEL_SLUG_RE.match(value):
            raise ValueError(
                f"Invalid model slug {value!r}: must match {MODEL_SLUG_RE.pattern!r} "
                "(lowercase ASCII, digits, '.' or '-'; no underscores like 'qwen3.6_sglang_m0_m6')."
            )
        return value

    if kind == "category":
        if value not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category {value!r}: must be one of {VALID_CATEGORIES}."
            )
        return value

    if kind == "experiment":
        if value in FORBIDDEN_SLUGS:
            raise ValueError(
                f"Invalid experiment slug {value!r}: forbidden generic bucket name; use a descriptive lowercase slug (e.g. 'm3_stress')."
            )
        if not EXP_SLUG_RE.match(value):
            raise ValueError(
                f"Invalid experiment slug {value!r}: must match {EXP_SLUG_RE.pattern!r} "
                "(lowercase ASCII letters, digits, '_', '-'; max 64 chars)."
            )
        return value

    if kind == "engine":
        return normalize_engine_slug(value, strict=True)

    if kind == "scenario":
        if not SCENARIO_SUBDIR_RE.match(value):
            raise ValueError(
                f"Invalid scenario subdir {value!r}: must match {SCENARIO_SUBDIR_RE.pattern!r} (e.g. 'M0'..'M6')."
            )
        return value

    if kind == "aux_bucket":
        if value not in VALID_AUX_BUCKETS:
            raise ValueError(
                f"Invalid aux bucket {value!r}: must be one of {VALID_AUX_BUCKETS}."
            )
        return value

    if kind == "run_id":
        if value.lower() in FORBIDDEN_SLUGS:
            raise ValueError(f"Invalid run_id {value!r}: forbidden generic name.")
        if not RUN_ID_RE.match(value):
            raise ValueError(
                f"Invalid run_id {value!r}: must match {RUN_ID_RE.pattern!r} (ASCII alnum, '.', '_', '-'; max 128 chars)."
            )
        return value

    raise ValueError(
        f"Unknown slug kind {kind!r}; expected one of 'model', 'category', 'experiment', 'engine', 'scenario', 'aux_bucket', 'run_id'."
    )


def sanitize_run_id(raw: str) -> str:
    """Sanitize a free-form label into a valid Scheme A run_id."""
    ascii_only = raw.encode("ascii", errors="ignore").decode("ascii")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", ascii_only).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)[:128]
    if not cleaned or cleaned.lower() in FORBIDDEN_SLUGS:
        cleaned = f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    return validate_slug(cleaned, kind="run_id")


def build_experiment_root(
    model: str,
    category: str,
    experiment: str,
    *,
    replays_root: Path | str | None = None,
) -> Path:
    model_slug = validate_slug(resolve_model_slug(model), kind="model")
    cat_slug = validate_slug(category, kind="category")
    exp_slug = validate_slug(experiment, kind="experiment")
    return get_replays_root(replays_root) / model_slug / cat_slug / exp_slug


def build_arrivals_dir(
    model: str,
    category: str,
    experiment: str,
    *,
    scenario_subdir: str | None = None,
    replays_root: Path | str | None = None,
) -> Path:
    base = build_experiment_root(model, category, experiment, replays_root=replays_root) / "arrivals"
    if scenario_subdir is not None:
        return base / validate_slug(scenario_subdir, kind="scenario")
    return base


def build_engine_root(
    model: str,
    category: str,
    experiment: str,
    engine: str,
    *,
    scenario_subdir: str | None = None,
    replays_root: Path | str | None = None,
) -> Path:
    eng_slug = validate_slug(engine, kind="engine")
    base = build_experiment_root(model, category, experiment, replays_root=replays_root) / eng_slug
    if scenario_subdir is not None:
        return base / validate_slug(scenario_subdir, kind="scenario")
    return base


def build_aux_dir(
    model: str,
    category: str,
    experiment: str,
    engine: str,
    aux_bucket: str,
    *,
    scenario_subdir: str | None = None,
    run_id: str | None = None,
    replays_root: Path | str | None = None,
) -> Path:
    bucket_slug = validate_slug(aux_bucket, kind="aux_bucket")
    base = (
        build_engine_root(
            model,
            category,
            experiment,
            engine,
            scenario_subdir=scenario_subdir,
            replays_root=replays_root,
        )
        / "_aux"
        / bucket_slug
    )
    if run_id is not None:
        return base / validate_slug(run_id, kind="run_id")
    return base


def build_run_export_dir(
    model: str,
    category: str,
    experiment: str,
    engine: str,
    run_id: str,
    *,
    scenario_subdir: str | None = None,
    aux_bucket: str | None = None,
    replays_root: Path | str | None = None,
) -> Path:
    rid = validate_slug(run_id, kind="run_id")
    if aux_bucket is not None:
        return build_aux_dir(
            model,
            category,
            experiment,
            engine,
            aux_bucket,
            scenario_subdir=scenario_subdir,
            run_id=rid,
            replays_root=replays_root,
        )
    return (
        build_engine_root(
            model,
            category,
            experiment,
            engine,
            scenario_subdir=scenario_subdir,
            replays_root=replays_root,
        )
        / "runs"
        / rid
    )


@dataclass(frozen=True)
class ExportPathAudit:
    status: str
    export_dir: str
    is_canonical: bool
    warnings: tuple[str, ...]
    parsed: dict[str, str | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STORAGE_LAYOUT_SCHEMA_VERSION,
            "status": self.status,
            "export_dir": self.export_dir,
            "is_canonical": self.is_canonical,
            "warnings": list(self.warnings),
            "parsed": dict(self.parsed),
        }


def _empty_parsed() -> dict[str, str | None]:
    return {
        "model": None,
        "category": None,
        "experiment": None,
        "engine": None,
        "scenario_subdir": None,
        "container": None,
        "aux_bucket": None,
        "run_id": None,
    }


def audit_export_dir(
    export_dir: Path | str,
    *,
    cold_root: Path | str | None = None,
    replays_root: Path | str | None = None,
) -> ExportPathAudit:
    """Audit a single replay run export_dir against Scheme A storage rules.

    Paths outside both ``replays_root`` and ``cold_root`` (e.g. ``/tmp``, ``/dev/shm``,
    unit test temp directories) return ``status='outside_managed_root'`` with ZERO warnings.
    """
    exp_abs = _abspath(export_dir)
    eff_cold = _abspath(get_cold_root(cold_root))
    eff_replays = _abspath(get_replays_root(replays_root, cold_root=cold_root))

    # 1. Check under replays_root FIRST (handles custom --replays-root in tests cleanly).
    rel_replays = _relative_to_if_under(exp_abs, eff_replays)
    if rel_replays is not None:
        parts = rel_replays.parts
        if not parts:
            return ExportPathAudit(
                status="warn_non_canonical_replays",
                export_dir=str(exp_abs),
                is_canonical=False,
                warnings=(
                    f"Export dir {exp_abs} points to replays root directly; expected "
                    "<replays_root>/<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs|<_aux/<bucket>>}/<run_id>.",
                ),
                parsed=_empty_parsed(),
            )
        if parts[0] in RESERVED_REPLAYS_TOP_DIRS:
            return ExportPathAudit(
                status="warn_non_canonical_replays",
                export_dir=str(exp_abs),
                is_canonical=False,
                warnings=(
                    f"Export dir {exp_abs} targets reserved directory {parts[0]!r}; live replay exports must write "
                    "under <replays_root>/<model>/<category>/<experiment>/<engine>/runs/<run_id>.",
                ),
                parsed=_empty_parsed(),
            )

        parsed = _empty_parsed()
        violations: list[str] = []

        n = len(parts)
        if n == 6:
            # (model, cat, exp, eng, "runs", run_id)
            model_s, cat_s, exp_s, eng_s, container_s, rid_s = parts
            parsed.update(
                {
                    "model": model_s,
                    "category": cat_s,
                    "experiment": exp_s,
                    "engine": eng_s,
                    "container": container_s,
                    "run_id": rid_s,
                }
            )
            if container_s != "runs":
                violations.append(
                    f"Depth-6 export path must use container 'runs', got {container_s!r}."
                )
        elif n == 7:
            # (model, cat, exp, eng, "_aux", bucket, run_id) OR (model, cat, exp, eng, scenario, "runs", run_id)
            model_s, cat_s, exp_s, eng_s, seg5, seg6, rid_s = parts
            if seg5 == "_aux":
                parsed.update(
                    {
                        "model": model_s,
                        "category": cat_s,
                        "experiment": exp_s,
                        "engine": eng_s,
                        "container": "_aux",
                        "aux_bucket": seg6,
                        "run_id": rid_s,
                    }
                )
            elif seg6 == "runs":
                parsed.update(
                    {
                        "model": model_s,
                        "category": cat_s,
                        "experiment": exp_s,
                        "engine": eng_s,
                        "scenario_subdir": seg5,
                        "container": "runs",
                        "run_id": rid_s,
                    }
                )
            else:
                parsed.update(
                    {
                        "model": model_s,
                        "category": cat_s,
                        "experiment": exp_s,
                        "engine": eng_s,
                        "scenario_subdir": seg5,
                        "container": seg6,
                        "run_id": rid_s,
                    }
                )
                violations.append(
                    f"Depth-7 export path must be .../<engine>/_aux/<bucket>/<run_id> or "
                    f".../<engine>/<M0..M6>/runs/<run_id>; got segments ({seg5!r}, {seg6!r})."
                )
        elif n == 8:
            # (model, cat, exp, eng, scenario, "_aux", bucket, run_id)
            model_s, cat_s, exp_s, eng_s, sc_s, container_s, bucket_s, rid_s = parts
            parsed.update(
                {
                    "model": model_s,
                    "category": cat_s,
                    "experiment": exp_s,
                    "engine": eng_s,
                    "scenario_subdir": sc_s,
                    "container": container_s,
                    "aux_bucket": bucket_s,
                    "run_id": rid_s,
                }
            )
            if container_s != "_aux":
                violations.append(
                    f"Depth-8 export path must use container '_aux', got {container_s!r}."
                )
        else:
            violations.append(
                f"Export path under replays/ has invalid depth {n} ({rel_replays.as_posix()}); expected 6..8 segments "
                "<model>/<category>/<experiment>/<engine>/[M0..M6/]{runs|_aux/<bucket>}/<run_id>."
            )
            # Also report any obvious segment violations for helpful diagnostics.
            if n >= 1:
                parsed["model"] = parts[0]
            if n >= 2:
                parsed["category"] = parts[1]
            if n >= 3:
                parsed["experiment"] = parts[2]
            if n >= 4:
                parsed["engine"] = parts[3]

        checks: list[tuple[str, str | None]] = [
            ("model", parsed["model"]),
            ("category", parsed["category"]),
            ("experiment", parsed["experiment"]),
            ("engine", parsed["engine"]),
            ("scenario", parsed["scenario_subdir"]),
            ("aux_bucket", parsed["aux_bucket"]),
            ("run_id", parsed["run_id"]),
        ]
        for kind, val in checks:
            if val is None:
                continue
            try:
                validate_slug(val, kind=kind)
            except ValueError as exc:
                violations.append(str(exc))

        if not violations:
            return ExportPathAudit(
                status="canonical",
                export_dir=str(exp_abs),
                is_canonical=True,
                warnings=(),
                parsed=parsed,
            )
        return ExportPathAudit(
            status="warn_non_canonical_replays",
            export_dir=str(exp_abs),
            is_canonical=False,
            warnings=tuple(violations),
            parsed=parsed,
        )

    # 2. Check under managed cold_root (workspaces/, campaigns/, legacy top dirs)
    rel_cold = _relative_to_if_under(exp_abs, eff_cold)
    if rel_cold is not None:
        top = rel_cold.parts[0] if rel_cold.parts else ""
        if top == "workspaces":
            return ExportPathAudit(
                status="warn_workspace_export",
                export_dir=str(exp_abs),
                is_canonical=False,
                warnings=(
                    f"Export dir {exp_abs} is inside workspaces/ (scripts/dev only). "
                    "Use replays/<model>/<category>/<experiment>/<engine>/runs/<run_id> "
                    "or pass --replay-category / --replay-exp / --run-id.",
                ),
                parsed=_empty_parsed(),
            )
        if top == "campaigns":
            return ExportPathAudit(
                status="warn_legacy_campaigns",
                export_dir=str(exp_abs),
                is_canonical=False,
                warnings=(
                    f"Export dir {exp_abs} is inside legacy campaigns/, which is superseded by "
                    "replays/<model>/<category>/<experiment>/<engine>/runs/<run_id>.",
                ),
                parsed=_empty_parsed(),
            )
        return ExportPathAudit(
            status="warn_non_canonical_replays",
            export_dir=str(exp_abs),
            is_canonical=False,
            warnings=(
                f"Export dir {exp_abs} is under managed storage root {eff_cold} outside replays/ "
                "(top dir {top!r}). Write replay exports under replays/<model>/<category>/<experiment>/<engine>/runs/<run_id>.".format(
                    top=top
                ),
            ),
            parsed=_empty_parsed(),
        )

    # 3. Outside managed storage root (/tmp, /dev/shm, pytest temp dirs) -> zero noise!
    return ExportPathAudit(
        status="outside_managed_root",
        export_dir=str(exp_abs),
        is_canonical=False,
        warnings=(),
        parsed=_empty_parsed(),
    )


def _check_general_subdir_hygiene(name: str, rel_path: str) -> dict[str, Any] | None:
    """Check directory name hygiene inside reserved experiment subdirs (allows leading '_' like '_historical')."""
    if not name.isascii():
        return {
            "severity": "error",
            "code": "non_ascii_dir",
            "path": rel_path,
            "message": f"Non-ASCII directory name {name!r} at {rel_path}.",
        }
    if "," in name or any(ch.isspace() for ch in name):
        return {
            "severity": "error",
            "code": "invalid_dir_chars",
            "path": rel_path,
            "message": f"Directory name {name!r} at {rel_path} contains forbidden comma or whitespace.",
        }
    if name.lower() in FORBIDDEN_SLUGS:
        return {
            "severity": "error",
            "code": "forbidden_slug_dir",
            "path": rel_path,
            "message": f"Forbidden generic directory name {name!r} at {rel_path}.",
        }
    return None


def _scan_dir_entries(path: Path) -> list[os.DirEntry[str]]:
    try:
        with os.scandir(path) as it:
            return sorted(it, key=lambda e: e.name)
    except OSError:
        return []


def _dir_contains_replay_summary(root: Path, *, max_depth: int = 4) -> float | None:
    """Return latest mtime of any multi-engine-replay-summary.json under root, or None."""
    latest: float | None = None
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        cur, depth = stack.pop()
        for entry in _scan_dir_entries(cur):
            if entry.is_file(follow_symlinks=False) and entry.name == "multi-engine-replay-summary.json":
                try:
                    mt = entry.stat(follow_symlinks=False).st_mtime
                except OSError:
                    continue
                if latest is None or mt > latest:
                    latest = mt
            elif entry.is_dir(follow_symlinks=False) and depth + 1 < max_depth:
                stack.append((Path(entry.path), depth + 1))
    return latest


def _scan_workspace_replay_artifacts(
    workspaces_dir: Path,
    *,
    cutoff_ts: float,
    max_depth: int = 4,
    backup_warnings: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan workspaces/* for replay artifacts and partition by per-artifact mtime vs cutoff_ts."""
    active_leaks: list[dict[str, Any]] = []
    legacy_replays: list[dict[str, Any]] = []
    if not workspaces_dir.is_dir():
        return active_leaks, legacy_replays

    def _record(ws_name: str, art_path: Path, kind: str, mtime: float) -> None:
        is_active = mtime >= cutoff_ts
        item = {
            "workspace": ws_name,
            "path": str(art_path),
            "kind": kind,
            "mtime_utc": _epoch_to_utc_iso(mtime),
            "severity": "warning" if is_active else "info",
        }
        if is_active:
            active_leaks.append(item)
        else:
            legacy_replays.append(item)

    for ws_entry in _scan_dir_entries(workspaces_dir):
        if not ws_entry.is_dir(follow_symlinks=False):
            continue
        ws_name = ws_entry.name
        if ws_name in _WORKSPACE_SKIP_DIRS:
            continue
        ws_root = Path(ws_entry.path)
        stack: list[tuple[Path, int]] = [(ws_root, 0)]
        while stack:
            cur_dir, depth = stack.pop()
            for entry in _scan_dir_entries(cur_dir):
                name = entry.name
                if entry.is_file(follow_symlinks=False):
                    if name == "multi-engine-replay-summary.json":
                        try:
                            st = entry.stat(follow_symlinks=False)
                        except OSError:
                            continue
                        _record(ws_name, Path(entry.path), "replay_summary", st.st_mtime)
                    continue
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if name in _WORKSPACE_SKIP_DIRS:
                    continue
                if name in _WORKSPACE_BACKUP_RUN_DIR_NAMES:
                    summary_mt = _dir_contains_replay_summary(Path(entry.path), max_depth=4)
                    if summary_mt is not None:
                        if summary_mt >= cutoff_ts:
                            if backup_warnings is not None:
                                backup_warnings.append(
                                    {
                                        "workspace": ws_name,
                                        "path": str(entry.path),
                                        "kind": "backup_replays",
                                        "mtime_utc": _epoch_to_utc_iso(summary_mt),
                                    }
                                )
                        else:
                            _record(ws_name, Path(entry.path), "backup_replays", summary_mt)
                    continue
                if name in _WORKSPACE_RUN_DIR_NAMES:
                    # Inspect direct child run directories using each artifact's own mtime.
                    for run_entry in _scan_dir_entries(Path(entry.path)):
                        if not run_entry.is_dir(follow_symlinks=False):
                            continue
                        summary_p = Path(run_entry.path) / "multi-engine-replay-summary.json"
                        try:
                            if summary_p.exists() and not summary_p.is_symlink() and summary_p.is_file():
                                st = os.lstat(summary_p)
                                _record(ws_name, summary_p, "replay_summary", st.st_mtime)
                            else:
                                st = run_entry.stat(follow_symlinks=False)
                                _record(ws_name, Path(run_entry.path), "runs_subdir", st.st_mtime)
                        except OSError:
                            continue
                    # Do not recurse deeper inside runs*/ after auditing its run subdirs.
                    continue
                if depth + 1 < max_depth:
                    stack.append((Path(entry.path), depth + 1))

    active_leaks.sort(key=lambda x: (x["workspace"], x["path"]))
    legacy_replays.sort(key=lambda x: (x["workspace"], x["path"]))
    return active_leaks, legacy_replays


def audit_replays_tree(
    replays_root: Path | str | None = None,
    *,
    cold_root: Path | str | None = None,
    check_workspaces: bool = True,
    workspace_cutoff_utc: str = WORKSPACES_LEGACY_CUTOFF_UTC,
) -> dict[str, Any]:
    """Audit the Scheme A replays tree (and optionally workspaces/ for post-cutoff leaks)."""
    eff_cold = _abspath(get_cold_root(cold_root))
    eff_replays = _abspath(get_replays_root(replays_root, cold_root=cold_root))
    cutoff_ts = _parse_utc_iso_to_epoch(workspace_cutoff_utc)

    violations: list[dict[str, Any]] = []
    canonical_experiment_count = 0

    def _add_violation(severity: str, code: str, path: Path | str, message: str) -> None:
        violations.append(
            {
                "severity": severity,
                "code": code,
                "path": str(path),
                "message": message,
            }
        )

    def _audit_runs_dir(runs_dir: Path, rel_prefix: str) -> None:
        for run_entry in _scan_dir_entries(runs_dir):
            # BLOCKER-3: strictly is_dir(follow_symlinks=False); ignore regular files like live_batch_progress*.json!
            if not run_entry.is_dir(follow_symlinks=False):
                continue
            try:
                validate_slug(run_entry.name, kind="run_id")
            except ValueError as exc:
                _add_violation("error", "invalid_run_dir", f"{rel_prefix}/{run_entry.name}", str(exc))

    def _audit_engine_aux_dir(aux_dir: Path, rel_prefix: str) -> None:
        for b_entry in _scan_dir_entries(aux_dir):
            if not b_entry.is_dir(follow_symlinks=False):
                continue
            b_rel = f"{rel_prefix}/{b_entry.name}"
            try:
                validate_slug(b_entry.name, kind="aux_bucket")
            except ValueError as exc:
                _add_violation("error", "invalid_aux_bucket", b_rel, str(exc))
                continue
            for run_entry in _scan_dir_entries(Path(b_entry.path)):
                if not run_entry.is_dir(follow_symlinks=False):
                    continue
                run_rel = f"{b_rel}/{run_entry.name}"
                try:
                    validate_slug(run_entry.name, kind="run_id")
                except ValueError as exc:
                    _add_violation("error", "invalid_aux_run_dir", run_rel, str(exc))
                nested_runs = _find_nested_aux_run_dirs(Path(run_entry.path))
                if nested_runs:
                    _add_violation(
                        "warning",
                        "nested_aux_dir",
                        run_rel,
                        f"Auxiliary directory {run_rel} wraps {len(nested_runs)} nested run dir(s); "
                        "prefer placing run dirs directly under _aux/<bucket>/<run_id>/.",
                    )
                    for nr in nested_runs:
                        try:
                            validate_slug(nr.name, kind="run_id")
                        except ValueError as exc:
                            _add_violation("error", "invalid_aux_run_dir", f"{run_rel}/{nr.name}", str(exc))

    def _audit_engine_scope(scope_dir: Path, rel_prefix: str, *, allow_scenarios: bool) -> None:
        has_scenarios = False
        has_flat_run_dirs = False
        for sub in _scan_dir_entries(scope_dir):
            if not sub.is_dir(follow_symlinks=False):
                continue
            sub_name = sub.name
            sub_rel = f"{rel_prefix}/{sub_name}"
            if sub_name == "runs":
                has_flat_run_dirs = True
                _audit_runs_dir(Path(sub.path), sub_rel)
            elif sub_name == "_aux":
                has_flat_run_dirs = True
                _audit_engine_aux_dir(Path(sub.path), sub_rel)
            elif sub_name in RESERVED_ENGINE_SUBDIRS:
                # monitors/, waveforms/, logs/
                continue
            elif allow_scenarios and SCENARIO_SUBDIR_RE.match(sub_name):
                has_scenarios = True
                _audit_engine_scope(Path(sub.path), sub_rel, allow_scenarios=False)
            else:
                code = "invalid_engine_subdir" if allow_scenarios else "invalid_scenario_subdir"
                expected = sorted(RESERVED_ENGINE_SUBDIRS) + (["M0..M6"] if allow_scenarios else [])
                _add_violation(
                    "error",
                    code,
                    sub_rel,
                    f"Unexpected directory {sub_name!r} at {sub_rel}; expected one of {expected}.",
                )
        if allow_scenarios and has_scenarios and has_flat_run_dirs:
            _add_violation(
                "warning",
                "mixed_engine_layout",
                rel_prefix,
                f"Engine directory {rel_prefix} mixes scenario subdirs (M0..M6) with flat runs/ or _aux/.",
            )

    if eff_replays.is_dir():
        for l1 in _scan_dir_entries(eff_replays):
            if not l1.is_dir(follow_symlinks=False):
                continue
            if l1.name in RESERVED_REPLAYS_TOP_DIRS:
                # analysis/ and _archive/ internals are reserved and excluded from Scheme A depth-3 rules.
                continue
            try:
                validate_slug(l1.name, kind="model")
            except ValueError as exc:
                _add_violation("error", "invalid_model_dir", l1.name, str(exc))
                continue

            for l2 in _scan_dir_entries(Path(l1.path)):
                if not l2.is_dir(follow_symlinks=False):
                    continue
                l2_rel = f"{l1.name}/{l2.name}"
                try:
                    validate_slug(l2.name, kind="category")
                except ValueError as exc:
                    _add_violation("error", "invalid_category_dir", l2_rel, str(exc))
                    continue

                for l3 in _scan_dir_entries(Path(l2.path)):
                    if not l3.is_dir(follow_symlinks=False):
                        continue
                    l3_rel = f"{l2_rel}/{l3.name}"
                    try:
                        validate_slug(l3.name, kind="experiment")
                    except ValueError as exc:
                        _add_violation("error", "invalid_experiment_dir", l3_rel, str(exc))
                        continue

                    canonical_experiment_count += 1
                    exp_path = Path(l3.path)
                    if not (exp_path / "manifest.json").is_file():
                        _add_violation(
                            "warning",
                            "missing_manifest",
                            l3_rel,
                            f"Experiment {l3_rel} is missing manifest.json (run 'benchctl init-replay ...').",
                        )
                    if not (exp_path / "README.md").is_file():
                        _add_violation(
                            "warning",
                            "missing_readme",
                            l3_rel,
                            f"Experiment {l3_rel} is missing README.md.",
                        )

                    for l4 in _scan_dir_entries(exp_path):
                        if not l4.is_dir(follow_symlinks=False):
                            continue
                        l4_name = l4.name
                        l4_rel = f"{l3_rel}/{l4_name}"
                        if l4_name in VALID_ENGINES:
                            _audit_engine_scope(Path(l4.path), l4_rel, allow_scenarios=True)
                        elif l4_name in RESERVED_EXP_SUBDIRS:
                            # Experiment-level reserved subdirs (incl. <exp>/_aux/) are EXEMPT from VALID_AUX_BUCKETS.
                            # Check direct child directory names (depth 5) for ASCII/forbidden-slug hygiene only.
                            for l5 in _scan_dir_entries(Path(l4.path)):
                                if not l5.is_dir(follow_symlinks=False):
                                    continue
                                hyg = _check_general_subdir_hygiene(l5.name, f"{l4_rel}/{l5.name}")
                                if hyg is not None:
                                    violations.append(hyg)
                        else:
                            _add_violation(
                                "error",
                                "invalid_experiment_subdir",
                                l4_rel,
                                f"Invalid level-4 directory {l4_name!r} at {l4_rel}; "
                                f"expected engine {list(VALID_ENGINES)} or reserved subdir {sorted(RESERVED_EXP_SUBDIRS)}.",
                            )

    active_leaks: list[dict[str, Any]] = []
    legacy_replays: list[dict[str, Any]] = []
    if check_workspaces:
        backup_warnings: list[dict[str, Any]] = []
        active_leaks, legacy_replays = _scan_workspace_replay_artifacts(
            eff_cold / "workspaces",
            cutoff_ts=cutoff_ts,
            backup_warnings=backup_warnings,
        )
        for bw in backup_warnings:
            _add_violation(
                "warning",
                "workspace_backup_replays",
                bw["path"],
                f"Workspace {bw['workspace']!r} contains backup_replays with replay summary(ies) "
                f"(latest mtime={bw['mtime_utc']} >= {workspace_cutoff_utc}).",
            )

    error_count = sum(1 for v in violations if v["severity"] == "error")
    warning_count = sum(1 for v in violations if v["severity"] == "warning")
    strict_ok = (error_count == 0) and (len(active_leaks) == 0)

    return {
        "schema_version": STORAGE_LAYOUT_SCHEMA_VERSION,
        "ok": error_count == 0,
        "strict_ok": strict_ok,
        "replays_root": str(eff_replays),
        "cold_root": str(eff_cold),
        "workspace_cutoff_utc": workspace_cutoff_utc,
        "canonical_experiment_count": canonical_experiment_count,
        "error_count": error_count,
        "warning_count": warning_count,
        "violations": violations,
        "active_workspace_replay_leaks": active_leaks,
        "legacy_workspace_replays": legacy_replays,
        "workspace_replay_leaks": active_leaks,
    }


def init_replay_experiment(
    model: str,
    category: str,
    experiment: str,
    *,
    engines: Sequence[str] = ("vllm", "sglang"),
    scenarios: Sequence[str] | None = None,
    owner: str = "",
    description: str = "",
    traj_root: str | None = None,
    replays_root: Path | str | None = None,
    exist_ok: bool = True,
) -> dict[str, Any]:
    """Create or idempotently extend a Scheme A replay experiment directory tree."""
    model_slug = validate_slug(resolve_model_slug(model), kind="model")
    cat_slug = validate_slug(category, kind="category")
    exp_slug = validate_slug(experiment, kind="experiment")
    eng_list = [validate_slug(e, kind="engine") for e in engines]
    if not eng_list:
        raise ValueError("At least one engine must be specified for init_replay_experiment.")
    sc_list = [validate_slug(s, kind="scenario") for s in (scenarios or ())]

    exp_root = build_experiment_root(model_slug, cat_slug, exp_slug, replays_root=replays_root)
    if exp_root.exists() and not exist_ok:
        raise FileExistsError(f"Replay experiment directory already exists: {exp_root}")

    for sub in ("arrivals", "reports", "scripts"):
        (exp_root / sub).mkdir(parents=True, exist_ok=True)

    for sc in sc_list:
        (exp_root / "arrivals" / sc).mkdir(parents=True, exist_ok=True)

    for eng in eng_list:
        eng_dir = exp_root / eng
        (eng_dir / "logs").mkdir(parents=True, exist_ok=True)
        scopes = [eng_dir / sc for sc in sc_list] if sc_list else [eng_dir]
        for scope in scopes:
            (scope / "runs").mkdir(parents=True, exist_ok=True)
            (scope / "monitors").mkdir(parents=True, exist_ok=True)
            (scope / "waveforms").mkdir(parents=True, exist_ok=True)
            for bucket in VALID_AUX_BUCKETS:
                (scope / "_aux" / bucket).mkdir(parents=True, exist_ok=True)

    now_utc = _utc_now_iso()
    manifest_path = exp_root / "manifest.json"
    existing_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_manifest = loaded
        except Exception:
            existing_manifest = {}

    merged_engines: list[str] = list(existing_manifest.get("engines") or [])
    for e in eng_list:
        if e not in merged_engines:
            merged_engines.append(e)

    merged_scenarios: list[str] = list(existing_manifest.get("scenarios") or [])
    for s in sc_list:
        if s not in merged_scenarios:
            merged_scenarios.append(s)

    layout_mode = "by_scenario" if merged_scenarios else str(existing_manifest.get("layout_mode") or "flat")
    eff_owner = owner.strip() or str(existing_manifest.get("owner") or os.environ.get("BENCH_USER") or os.environ.get("USER") or "")
    eff_desc = description.strip() or str(existing_manifest.get("description") or "")
    eff_traj = traj_root if traj_root is not None else existing_manifest.get("traj_root")

    manifest: dict[str, Any] = {
        "schema_version": STORAGE_LAYOUT_SCHEMA_VERSION,
        "model": model_slug,
        "category": cat_slug,
        "experiment": exp_slug,
        "layout_mode": layout_mode,
        "scenarios": merged_scenarios,
        "engines": merged_engines,
        "owner": eff_owner,
        "description": eff_desc,
        "traj_root": eff_traj,
        "status": str(existing_manifest.get("status") or "active"),
        "created_utc": str(existing_manifest.get("created_utc") or now_utc),
        "updated_utc": now_utc,
    }
    _atomic_write_json(manifest_path, manifest)

    readme_path = exp_root / "README.md"
    if not readme_path.is_file():
        sc_line = f"`{', '.join(merged_scenarios)}` (`by_scenario`)" if merged_scenarios else "`flat`"
        readme_text = (
            f"# Replay Experiment: `{model_slug}/{cat_slug}/{exp_slug}`\n\n"
            f"- **Model**: `{model_slug}`\n"
            f"- **Category**: `{cat_slug}`\n"
            f"- **Layout Mode**: {sc_line}\n"
            f"- **Engines**: `{', '.join(merged_engines)}`\n"
            f"- **Owner**: `{eff_owner or 'unassigned'}`\n"
            f"- **Description**: {eff_desc or '(fill in experiment objective & setup)'}\n"
            f"- **Trajectory Root**: `{eff_traj or '(default)'}`\n\n"
            "## Directory Layout (Scheme A)\n"
            "- `arrivals/`: Experiment arrival CSVs + companion `_meta.json` files\n"
            "- `reports/`: Aggregated metrics (`unified_metrics_*.{csv,json}`) and summary reports\n"
            "- `scripts/`: Experiment-specific launchers, generators, and enrichers (`EXP_ROOT`-relative)\n"
            "- `<engine>/[M0..M6/]runs/<run_id>/`: Canonical exported replay runs\n"
            "- `<engine>/[M0..M6/]monitors/`: 1 Hz Starlight JSON archives & per-run slices\n"
            "- `<engine>/[M0..M6/]waveforms/`: Enriched HTML waveforms\n"
            "- `<engine>/[M0..M6/]_aux/{warmup,calib,failed,jit_contaminated,archived}/`: Auxiliary runs\n"
        )
        _atomic_write_text(readme_path, readme_text)

    return {
        "experiment_root": str(exp_root),
        "manifest_path": str(manifest_path),
        "readme_path": str(readme_path),
        "manifest": manifest,
    }


def _is_direct_run_dir(path: Path) -> bool:
    for marker in _RUN_MARKER_FILES:
        mp = path / marker
        try:
            if mp.exists() and not mp.is_symlink() and mp.is_file():
                return True
        except OSError:
            continue
    return False


def _find_nested_aux_run_dirs(entry_path: Path) -> list[os.DirEntry[str]]:
    """Return direct child run dirs when an _aux/<bucket>/<dir> wraps nested runs."""
    if _is_direct_run_dir(entry_path):
        return []
    nested: list[os.DirEntry[str]] = []
    has_direct_files = False
    for child in _scan_dir_entries(entry_path):
        if child.is_dir(follow_symlinks=False):
            if _is_direct_run_dir(Path(child.path)):
                nested.append(child)
        elif child.is_file(follow_symlinks=False):
            has_direct_files = True
    # Avoid misclassifying single canary/artifact bundles that own top-level files
    # (e.g., command.json, SHA256SUMS.txt) alongside a single nested raw-engine/ subdir.
    if len(nested) == 1 and has_direct_files and nested[0].name == "raw-engine":
        return []
    return nested


def _collect_scope_stats(scope_dir: Path) -> dict[str, Any]:
    runs_dir = scope_dir / "runs"
    runs_count = 0
    summary_present = 0
    audit_passed_count = 0
    zero_output_drift_count = 0
    zero_moe_fallback_count = 0
    latest_mtime: float | None = None

    if runs_dir.is_dir():
        for entry in _scan_dir_entries(runs_dir):
            # BLOCKER-3: strictly count subdirectories only (ignore live_batch_progress*.json, monitor_window*.json).
            if not entry.is_dir(follow_symlinks=False):
                continue
            runs_count += 1
            try:
                dir_mt = entry.stat(follow_symlinks=False).st_mtime
                if latest_mtime is None or dir_mt > latest_mtime:
                    latest_mtime = dir_mt
            except OSError:
                pass

            summary_path = Path(entry.path) / "multi-engine-replay-summary.json"
            if summary_path.is_file() and not summary_path.is_symlink():
                summary_present += 1
                try:
                    st = os.lstat(summary_path)
                    if latest_mtime is None or st.st_mtime > latest_mtime:
                        latest_mtime = st.st_mtime
                    doc = json.loads(summary_path.read_text(encoding="utf-8"))
                    if isinstance(doc, dict):
                        if doc.get("audit_passed") is True:
                            audit_passed_count += 1
                        wra = doc.get("worker_replay_audit")
                        if isinstance(wra, dict):
                            out_drift = wra.get("output_token_drift_mismatches")
                            if out_drift is None:
                                out_drift = wra.get("token_drift_mismatches")
                            if (
                                (isinstance(out_drift, int) and not isinstance(out_drift, bool) and out_drift == 0)
                                or (isinstance(out_drift, list) and len(out_drift) == 0)
                            ):
                                zero_output_drift_count += 1
                            moe_fb = wra.get("replay_moe_fallback_rows")
                            if isinstance(moe_fb, int) and not isinstance(moe_fb, bool) and moe_fb == 0:
                                zero_moe_fallback_count += 1
                except Exception:
                    pass

    monitors_count = 0
    monitors_dir = scope_dir / "monitors"
    if monitors_dir.is_dir():
        monitors_count = sum(
            1
            for e in _scan_dir_entries(monitors_dir)
            if e.is_file(follow_symlinks=False) and e.name.endswith(".json")
        )

    waveforms_count = 0
    waveforms_dir = scope_dir / "waveforms"
    if waveforms_dir.is_dir():
        waveforms_count = sum(
            1
            for e in _scan_dir_entries(waveforms_dir)
            if e.is_file(follow_symlinks=False) and e.name.endswith(".html")
        )

    aux_counts: dict[str, int] = {b: 0 for b in VALID_AUX_BUCKETS}
    aux_dir = scope_dir / "_aux"
    if aux_dir.is_dir():
        for b in VALID_AUX_BUCKETS:
            b_dir = aux_dir / b
            if b_dir.is_dir():
                cnt = 0
                for e in _scan_dir_entries(b_dir):
                    if not e.is_dir(follow_symlinks=False):
                        continue
                    nested_runs = _find_nested_aux_run_dirs(Path(e.path))
                    cnt += len(nested_runs) if nested_runs else 1
                aux_counts[b] = cnt

    return {
        "runs": runs_count,
        "summary_present": summary_present,
        "audit_passed": audit_passed_count,
        "zero_output_drift": zero_output_drift_count,
        "zero_moe_fallback": zero_moe_fallback_count,
        "monitors_json": monitors_count,
        "waveforms_html": waveforms_count,
        "aux": aux_counts,
        "aux_total": sum(aux_counts.values()),
        "latest_mtime_utc": _epoch_to_utc_iso(latest_mtime) if latest_mtime is not None else None,
    }


def _merge_scope_stats(scopes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    total_runs = 0
    total_summary = 0
    total_passed = 0
    total_zero_drift = 0
    total_zero_fb = 0
    total_mon = 0
    total_wf = 0
    aux_totals = {b: 0 for b in VALID_AUX_BUCKETS}
    latest_iso: str | None = None

    for s in scopes:
        total_runs += int(s["runs"])
        total_summary += int(s["summary_present"])
        total_passed += int(s["audit_passed"])
        total_zero_drift += int(s["zero_output_drift"])
        total_zero_fb += int(s["zero_moe_fallback"])
        total_mon += int(s["monitors_json"])
        total_wf += int(s["waveforms_html"])
        for b in VALID_AUX_BUCKETS:
            aux_totals[b] += int(s["aux"].get(b, 0))
        lmt = s.get("latest_mtime_utc")
        if lmt is not None and (latest_iso is None or lmt > latest_iso):
            latest_iso = lmt

    return {
        "runs": total_runs,
        "summary_present": total_summary,
        "audit_passed": total_passed,
        "zero_output_drift": total_zero_drift,
        "zero_moe_fallback": total_zero_fb,
        "monitors_json": total_mon,
        "waveforms_html": total_wf,
        "aux": aux_totals,
        "aux_total": sum(aux_totals.values()),
        "latest_mtime_utc": latest_iso,
    }


def _render_index_markdown(index_doc: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Replay Data Catalog (`replays/INDEX.md`)",
        "",
        f"> Auto-generated by `benchctl replay-index` at `{index_doc['generated_at_utc']}` (Schema v{index_doc['schema_version']}).",
        "",
    ]

    non_canon = index_doc.get("non_canonical_top_dirs") or []
    if non_canon:
        lines.extend(
            [
                f"> **WARNING**: Found **{len(non_canon)}** non-canonical top-level directory(ies) in `replays/`: "
                + ", ".join(f"`{d}`" for d in non_canon)
                + ". Run `benchctl audit-paths` for details.",
                "",
            ]
        )

    by_model = index_doc.get("by_model") or {}
    model_bits = ", ".join(f"`{m}`: {cnt}" for m, cnt in sorted(by_model.items())) or "none"
    lines.extend(
        [
            "## Summary KPIs",
            "",
            f"- **Canonical Experiments**: `{index_doc['experiment_count']}` ({model_bits})",
            f"- **Total Formal Runs**: `{index_doc['total_runs']}` (Summaries: `{index_doc['total_summary_present']}`, Audit Passed: `{index_doc['total_audit_passed']}`)",
            f"- **Total Auxiliary Runs (`_aux/`)**: `{index_doc['total_aux_runs']}`",
            f"- **Cross-Experiment Analysis Reports (`analysis/`)**: `{len(index_doc.get('analysis_reports') or [])}`",
            f"- **Archived Entries (`_archive/`)**: `{len(index_doc.get('archive_entries') or [])}`",
            "",
            "## Canonical Experiments",
            "",
            "| Model | Category | Experiment | Mode | Formal Runs (by Engine) | Audit Passed | Aux Runs | Reports | Updated (UTC) |",
            "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |",
        ]
    )

    for exp in index_doc.get("experiments") or []:
        rel = exp["rel_path"]
        exp_link = f"[`{exp['experiment']}`](./{rel}/README.md)" if exp.get("has_readme") else f"`{exp['experiment']}`"
        eng_bits = []
        for eng in VALID_ENGINES:
            edata = (exp.get("engines") or {}).get(eng)
            if edata is not None:
                eng_bits.append(f"{eng}={edata['totals']['runs']}")
        eng_str = ", ".join(eng_bits) if eng_bits else "0"
        rep_cnt = len(exp.get("reports") or [])
        lines.append(
            f"| `{exp['model']}` | `{exp['category']}` | {exp_link} | `{exp['layout_mode']}` "
            f"| {eng_str} (**{exp['total_runs']}**) | {exp['total_audit_passed']}/{exp['total_summary_present']} "
            f"| {exp['total_aux_runs']} | {rep_cnt} | {exp.get('latest_mtime_utc') or '-'} |"
        )

    analysis_reports = index_doc.get("analysis_reports") or []
    if analysis_reports:
        lines.extend(["", "## Cross-Experiment Analysis (`analysis/`)", ""])
        for rep in analysis_reports:
            lines.append(f"- [`{rep}`](./analysis/{rep})")

    archive_entries = index_doc.get("archive_entries") or []
    if archive_entries:
        lines.extend(["", "## Archived Entries (`_archive/`)", ""])
        for entry in archive_entries:
            lines.append(f"- `{entry['name']}/`")

    lines.append("")
    return "\n".join(lines)


def generate_replays_index(
    replays_root: Path | str | None = None,
    *,
    write_files: bool = True,
) -> dict[str, Any]:
    """Scan canonical Scheme A experiments and optionally atomically write index.json & INDEX.md."""
    eff_replays = _abspath(get_replays_root(replays_root))
    generated_utc = _utc_now_iso()

    experiments: list[dict[str, Any]] = []
    non_canonical_top_dirs: list[str] = []
    by_model: dict[str, int] = {}

    if eff_replays.is_dir():
        for l1 in _scan_dir_entries(eff_replays):
            if not l1.is_dir(follow_symlinks=False):
                continue
            if l1.name in RESERVED_REPLAYS_TOP_DIRS:
                continue
            try:
                validate_slug(l1.name, kind="model")
            except ValueError:
                non_canonical_top_dirs.append(l1.name)
                continue

            for l2 in _scan_dir_entries(Path(l1.path)):
                if not l2.is_dir(follow_symlinks=False):
                    continue
                if l2.name not in VALID_CATEGORIES:
                    continue

                for l3 in _scan_dir_entries(Path(l2.path)):
                    if not l3.is_dir(follow_symlinks=False):
                        continue
                    try:
                        validate_slug(l3.name, kind="experiment")
                    except ValueError:
                        continue

                    exp_path = Path(l3.path)
                    manifest: dict[str, Any] = {}
                    m_path = exp_path / "manifest.json"
                    if m_path.is_file():
                        try:
                            loaded = json.loads(m_path.read_text(encoding="utf-8"))
                            if isinstance(loaded, dict):
                                manifest = loaded
                        except Exception:
                            manifest = {}

                    engines_info: dict[str, Any] = {}
                    detected_by_scenario = False
                    for eng in VALID_ENGINES:
                        eng_dir = exp_path / eng
                        if not eng_dir.is_dir() or eng_dir.is_symlink():
                            continue
                        sc_dirs = [
                            e
                            for e in _scan_dir_entries(eng_dir)
                            if e.is_dir(follow_symlinks=False) and SCENARIO_SUBDIR_RE.match(e.name)
                        ]
                        if sc_dirs:
                            detected_by_scenario = True
                            per_sc = {sc.name: _collect_scope_stats(Path(sc.path)) for sc in sc_dirs}
                            has_flat = (
                                ((eng_dir / "runs").is_dir() and not (eng_dir / "runs").is_symlink())
                                or ((eng_dir / "_aux").is_dir() and not (eng_dir / "_aux").is_symlink())
                            )
                            if has_flat:
                                flat_stats = _collect_scope_stats(eng_dir)
                                totals = _merge_scope_stats([*per_sc.values(), flat_stats])
                                engines_info[eng] = {
                                    "layout_mode": "mixed",
                                    "scenarios": per_sc,
                                    "flat": flat_stats,
                                    "totals": totals,
                                }
                            else:
                                totals = _merge_scope_stats(per_sc.values())
                                engines_info[eng] = {
                                    "layout_mode": "by_scenario",
                                    "scenarios": per_sc,
                                    "totals": totals,
                                }
                        else:
                            totals = _collect_scope_stats(eng_dir)
                            engines_info[eng] = {
                                "layout_mode": "flat",
                                "scenarios": {},
                                "totals": totals,
                            }

                    layout_mode = (
                        "by_scenario"
                        if detected_by_scenario or manifest.get("layout_mode") == "by_scenario"
                        else "flat"
                    )
                    exp_totals = _merge_scope_stats(v["totals"] for v in engines_info.values())

                    reports_list: list[str] = []
                    reports_dir = exp_path / "reports"
                    if reports_dir.is_dir():
                        for rep in _scan_dir_entries(reports_dir):
                            if rep.is_file(follow_symlinks=False) and rep.name.endswith((".md", ".csv")):
                                reports_list.append(rep.name)
                            elif rep.is_dir(follow_symlinks=False):
                                for sub_rep in _scan_dir_entries(Path(rep.path)):
                                    if sub_rep.is_file(follow_symlinks=False) and sub_rep.name.endswith((".md", ".csv")):
                                        reports_list.append(f"{rep.name}/{sub_rep.name}")
                        reports_list.sort()

                    exp_rec = {
                        "model": l1.name,
                        "category": l2.name,
                        "experiment": l3.name,
                        "rel_path": f"{l1.name}/{l2.name}/{l3.name}",
                        "layout_mode": layout_mode,
                        "owner": manifest.get("owner", ""),
                        "description": manifest.get("description", ""),
                        "status": manifest.get("status", "active"),
                        "traj_root": manifest.get("traj_root"),
                        "has_manifest": m_path.is_file(),
                        "has_readme": (exp_path / "README.md").is_file(),
                        "engines": engines_info,
                        "total_runs": exp_totals["runs"],
                        "total_summary_present": exp_totals["summary_present"],
                        "total_audit_passed": exp_totals["audit_passed"],
                        "total_zero_output_drift": exp_totals["zero_output_drift"],
                        "total_zero_moe_fallback": exp_totals["zero_moe_fallback"],
                        "total_aux_runs": exp_totals["aux_total"],
                        "latest_mtime_utc": exp_totals["latest_mtime_utc"],
                        "reports": reports_list,
                    }
                    experiments.append(exp_rec)
                    by_model[l1.name] = by_model.get(l1.name, 0) + 1

    analysis_reports: list[str] = []
    analysis_dir = eff_replays / "analysis"
    if analysis_dir.is_dir():
        analysis_reports = [
            e.name
            for e in _scan_dir_entries(analysis_dir)
            if e.is_file(follow_symlinks=False) and e.name.endswith(".md")
        ]

    archive_entries: list[dict[str, Any]] = []
    archive_dir = eff_replays / "_archive"
    if archive_dir.is_dir():
        for e in _scan_dir_entries(archive_dir):
            if e.is_dir(follow_symlinks=False):
                archive_entries.append({"name": e.name, "path": str(Path(e.path))})

    index_doc: dict[str, Any] = {
        "schema_version": STORAGE_LAYOUT_SCHEMA_VERSION,
        "generated_at_utc": generated_utc,
        "replays_root": str(eff_replays),
        "experiment_count": len(experiments),
        "by_model": by_model,
        "total_runs": sum(e["total_runs"] for e in experiments),
        "total_summary_present": sum(e["total_summary_present"] for e in experiments),
        "total_audit_passed": sum(e["total_audit_passed"] for e in experiments),
        "total_zero_output_drift": sum(e["total_zero_output_drift"] for e in experiments),
        "total_zero_moe_fallback": sum(e["total_zero_moe_fallback"] for e in experiments),
        "total_aux_runs": sum(e["total_aux_runs"] for e in experiments),
        "non_canonical_top_dirs": non_canonical_top_dirs,
        "analysis_reports": analysis_reports,
        "archive_entries": archive_entries,
        "experiments": experiments,
    }

    if write_files:
        eff_replays.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(eff_replays / "index.json", index_doc)
        _atomic_write_text(eff_replays / "INDEX.md", _render_index_markdown(index_doc))

    return index_doc


def format_replays_status_lines(
    replays_root: Path | str | None = None,
    *,
    cold_root: Path | str | None = None,
) -> list[str]:
    """Ultra-fast (<30ms) status summary for ``benchctl status``.

    Reads ONLY ``index.json`` (if present) and top-level ``os.scandir(replays_root)`` —
    never walks ``runs/`` or ``workspaces/``.
    """
    eff_replays = _abspath(get_replays_root(replays_root, cold_root=cold_root))
    lines: list[str] = []

    idx_path = eff_replays / "index.json"
    if idx_path.is_file():
        try:
            doc = json.loads(idx_path.read_text(encoding="utf-8"))
            updated = doc.get("generated_at_utc", "unknown")
            exp_cnt = int(doc.get("experiment_count", 0))
            by_model = doc.get("by_model") or {}
            m_str = ", ".join(f"{k}={v}" for k, v in sorted(by_model.items())) or "none"
            runs_cnt = int(doc.get("total_runs", 0))
            aux_cnt = int(doc.get("total_aux_runs", 0))
            lines.append(
                f"  index.json   : updated {updated} | {exp_cnt} canonical experiments ({m_str}) "
                f"| {runs_cnt} formal runs (+{aux_cnt} aux)"
            )
        except Exception:
            lines.append("  index.json   : (unreadable — run 'benchctl replay-index')")
    else:
        lines.append("  index.json   : (not generated yet — run 'benchctl replay-index')")

    non_canon: list[str] = []
    if eff_replays.is_dir():
        for e in _scan_dir_entries(eff_replays):
            if not e.is_dir(follow_symlinks=False):
                continue
            if e.name in RESERVED_REPLAYS_TOP_DIRS:
                continue
            try:
                validate_slug(e.name, kind="model")
            except ValueError:
                non_canon.append(e.name)

    if non_canon:
        preview = ", ".join(non_canon[:5])
        if len(non_canon) > 5:
            preview += f", +{len(non_canon) - 5} more"
        lines.append(
            f"  [WARN] {len(non_canon)} non-canonical top-level dir(s) in replays/ ({preview}) — run 'benchctl audit-paths'"
        )
    return lines


def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="storage_layout",
        description="Scheme A replay storage layout initializer, indexer, auditor, and path resolver.",
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a canonical Scheme A experiment directory.")
    p_init.add_argument("--model", required=True, help="Model alias or checkpoint name (e.g. qwen3.6, qwen4, dsv41)")
    p_init.add_argument("--category", required=True, choices=VALID_CATEGORIES)
    p_init.add_argument("--exp", required=True, help="Lowercase ASCII experiment slug (e.g. m3_stress)")
    p_init.add_argument("--engines", default="vllm,sglang", help="Comma-separated engines (default: vllm,sglang)")
    p_init.add_argument("--scenarios", default=None, help="Optional comma-separated scenarios (e.g. M0,M1,M2,M3,M4,M5,M6)")
    p_init.add_argument("--by", default="", help="Owner username")
    p_init.add_argument("--desc", default="", help="Short experiment description")
    p_init.add_argument("--traj-root", default=None, help="Optional trajectory root path recorded in manifest.json")
    p_init.add_argument("--replays-root", type=Path, default=None)
    p_init.add_argument("--json", action="store_true", default=False)

    p_idx = sub.add_parser("index", help="Scan replays/ and generate index.json + INDEX.md.")
    p_idx.add_argument("--replays-root", type=Path, default=None)
    p_idx.add_argument("--dry-run", action="store_true", default=False)
    p_idx.add_argument("--json", action="store_true", default=False)

    p_aud = sub.add_parser("audit", help="Audit replays/ grammar and workspaces/ post-cutoff leaks.")
    p_aud.add_argument("--replays-root", type=Path, default=None)
    p_aud.add_argument("--cold-root", type=Path, default=None)
    p_aud.add_argument("--no-workspaces", action="store_true", default=False)
    p_aud.add_argument(
        "--workspace-cutoff-utc",
        default=WORKSPACES_LEGACY_CUTOFF_UTC,
        help=f"ISO-8601 UTC cutoff for classifying workspace replay leaks (default: {WORKSPACES_LEGACY_CUTOFF_UTC})",
    )
    p_aud.add_argument("--strict", action="store_true", default=False)
    p_aud.add_argument("--json", action="store_true", default=False)

    p_res = sub.add_parser("resolve-path", help="Resolve a canonical run export directory path.")
    p_res.add_argument("--model", required=True)
    p_res.add_argument("--category", required=True, choices=VALID_CATEGORIES)
    p_res.add_argument("--exp", required=True)
    p_res.add_argument("--engine", required=True, choices=VALID_ENGINES)
    p_res.add_argument("--run-id", required=True)
    p_res.add_argument("--scenario-subdir", default=None)
    p_res.add_argument("--aux-bucket", default=None, choices=VALID_AUX_BUCKETS)
    p_res.add_argument("--replays-root", type=Path, default=None)

    p_st = sub.add_parser("status-line", help="Print ultra-fast (<30ms) replays summary for benchctl status.")
    p_st.add_argument("--replays-root", type=Path, default=None)
    p_st.add_argument("--cold-root", type=Path, default=None)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_cli_parser()
    args = ap.parse_args(argv)

    if args.subcmd == "init":
        engines = [x.strip() for x in args.engines.split(",") if x.strip()]
        scenarios = [x.strip() for x in args.scenarios.split(",") if x.strip()] if args.scenarios else None
        out = init_replay_experiment(
            args.model,
            args.category,
            args.exp,
            engines=engines,
            scenarios=scenarios,
            owner=args.by,
            description=args.desc,
            traj_root=args.traj_root,
            replays_root=args.replays_root,
        )
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            m = out["manifest"]
            print(f"[OK] Initialized Scheme A experiment: {out['experiment_root']}")
            print(
                f"     model={m['model']} category={m['category']} exp={m['experiment']} "
                f"mode={m['layout_mode']} engines={','.join(m['engines'])}"
            )
            if m["scenarios"]:
                print(f"     scenarios={','.join(m['scenarios'])}")
        return 0

    if args.subcmd == "index":
        doc = generate_replays_index(replays_root=args.replays_root, write_files=not args.dry_run)
        if args.json:
            print(json.dumps(doc, ensure_ascii=False, indent=2))
        else:
            mode = "[DRY-RUN]" if args.dry_run else "[OK]"
            print(
                f"{mode} Indexed {doc['experiment_count']} canonical experiment(s) in {doc['replays_root']}: "
                f"{doc['total_runs']} formal runs (+{doc['total_aux_runs']} aux), "
                f"{doc['total_audit_passed']}/{doc['total_summary_present']} audit-passed."
            )
            if doc["non_canonical_top_dirs"]:
                print(f"  [WARN] Non-canonical top-level dirs: {', '.join(doc['non_canonical_top_dirs'])}")
        return 0

    if args.subcmd == "audit":
        report = audit_replays_tree(
            replays_root=args.replays_root,
            cold_root=args.cold_root,
            check_workspaces=not args.no_workspaces,
            workspace_cutoff_utc=args.workspace_cutoff_utc,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                f"[audit-paths] replays_root={report['replays_root']} | "
                f"canonical_experiments={report['canonical_experiment_count']} | "
                f"errors={report['error_count']} | warnings={report['warning_count']} | "
                f"active_ws_leaks={len(report['active_workspace_replay_leaks'])} | "
                f"legacy_ws_replays={len(report['legacy_workspace_replays'])} (cutoff={report['workspace_cutoff_utc']})"
            )
            for v in report["violations"]:
                print(f"  [{v['severity'].upper()}] ({v['code']}) {v['path']}: {v['message']}")
            for leak in report["active_workspace_replay_leaks"]:
                print(
                    f"  [WARN] (active_workspace_replay_leak) {leak['workspace']}: {leak['path']} "
                    f"(mtime={leak['mtime_utc']} >= {report['workspace_cutoff_utc']})"
                )
            if report["legacy_workspace_replays"]:
                by_ws: dict[str, int] = {}
                for item in report["legacy_workspace_replays"]:
                    by_ws[item["workspace"]] = by_ws.get(item["workspace"], 0) + 1
                ws_summary = ", ".join(f"{k}({v})" for k, v in sorted(by_ws.items()))
                print(
                    f"  [INFO] {len(report['legacy_workspace_replays'])} legacy workspace replay artifact(s) "
                    f"before {report['workspace_cutoff_utc']} across {len(by_ws)} workspace(s): {ws_summary}"
                )
        passed = report["strict_ok"] if args.strict else report["ok"]
        return 0 if passed else 1

    if args.subcmd == "resolve-path":
        p = build_run_export_dir(
            args.model,
            args.category,
            args.exp,
            args.engine,
            args.run_id,
            scenario_subdir=args.scenario_subdir,
            aux_bucket=args.aux_bucket,
            replays_root=args.replays_root,
        )
        print(str(p))
        return 0

    if args.subcmd == "status-line":
        for line in format_replays_status_lines(replays_root=args.replays_root, cold_root=args.cold_root):
            print(line)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
