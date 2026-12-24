#!/usr/bin/env python3
"""100% offline, deterministic 2017 Wikipedia SQLite+FTS5 retriever for HotPotQA.

Provides thread-safe read-only `Search[entity]` and `Lookup[keyword]` operations
against `hotpot_wiki_2017.sqlite` with zero network calls and sub-millisecond latency.
"""
from __future__ import annotations

import copy
import html
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any
import unicodedata

_ASSETS_ROOT = Path(os.environ.get("BENCH_ASSETS_ROOT", "/root/phr/outputs/m0-smoke"))
DEFAULT_SQLITE_PATH = Path(
    os.environ.get(
        "BENCH_HOTPOT_SQLITE_PATH",
        str(
            (_ASSETS_ROOT / "hotpotqa/offline_wiki/hotpot_wiki_2017.sqlite")
            if (_ASSETS_ROOT / "hotpotqa/offline_wiki/hotpot_wiki_2017.sqlite").is_file()
            else Path("/root/phr/outputs/m0-smoke/via-hotpotqa-smoke/offline_wiki/hotpot_wiki_2017.sqlite")
        ),
    )
)
DEFAULT_DATASET_PATH = Path(
    os.environ.get(
        "BENCH_HOTPOT_DATASET_PATH",
        str(
            (_ASSETS_ROOT / "hotpotqa/dataset/hotpot_dev_fullwiki_v1.json")
            if (_ASSETS_ROOT / "hotpotqa/dataset/hotpot_dev_fullwiki_v1.json").is_file()
            else Path("/root/phr/outputs/m0-smoke/via-agentbench/dataset/hotpot_dev_fullwiki_v1.json")
        ),
    )
)

_STOPWORDS = frozenset({"the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "by", "from"})
_PAREN_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")


def normalize_title_key(raw: str) -> str:
    txt = html.unescape(str(raw or "")).strip()
    if len(txt) >= 2 and txt[0] == "[" and txt[-1] == "]":
        txt = txt[1:-1].strip()
    if len(txt) >= 2 and txt[0] == txt[-1] and txt[0] in ('"', "'"):
        txt = txt[1:-1].strip()
    txt = unicodedata.normalize("NFKC", txt)
    txt = txt.replace("_", " ")
    txt = re.sub(r"\s+", " ", txt)
    return txt.lower()


def _content_tokens(text: str) -> set[str]:
    norm = normalize_title_key(text).replace("&", " and ")
    toks = [t for t in re.findall(r"\w+", norm, flags=re.UNICODE) if t]
    filtered = {t for t in toks if t not in _STOPWORDS}
    return filtered or set(toks)


class OfflineWikiIndex:
    """Thread-safe read-only connection pool over `hotpot_wiki_2017.sqlite`."""

    def __init__(self, sqlite_path: Path = DEFAULT_SQLITE_PATH) -> None:
        self.sqlite_path = Path(sqlite_path).resolve()
        if not self.sqlite_path.is_file():
            raise FileNotFoundError(f"Offline HotPotQA Wikipedia DB not found: {self.sqlite_path}")
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            uri = f"file:{self.sqlite_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA query_only = ON;")
            conn.execute("PRAGMA cache_size = -64000;")
            self._local.conn = conn
        return conn

    def get_exact(self, norm_key: str) -> dict[str, Any] | None:
        if not norm_key:
            return None
        row = self._conn().execute(
            "SELECT title, summary, sentences_json FROM pages WHERE norm_title = ? LIMIT 1",
            (norm_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "title": row[0],
            "summary": row[1],
            "sentences": json.loads(row[2]),
        }

    def search_fts(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        clean_q = normalize_title_key(query).replace("&", " ")
        tokens = [t for t in re.findall(r"\w+", clean_q, flags=re.UNICODE) if t][:12]
        if not tokens:
            return []

        conn = self._conn()
        seen_ids: set[int] = set()
        results: list[dict[str, Any]] = []

        # Pass 1: Conjunctive (AND) query weighted heavily toward title (10.0 vs 1.0)
        and_expr = " AND ".join(
            f'"{tok}"*' if len(tok) >= 4 else f'"{tok}"'
            for tok in tokens
        )
        try:
            rows = conn.execute(
                """
                SELECT p.doc_id, p.title, p.summary, p.sentences_json,
                       bm25(pages_fts, 10.0, 1.0) AS rank_score
                FROM pages_fts
                JOIN pages p ON p.doc_id = pages_fts.rowid
                WHERE pages_fts MATCH ?
                ORDER BY rank_score ASC, p.doc_id ASC
                LIMIT ?
                """,
                (and_expr, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []

        for doc_id, title, summary, sents_json, _ in rows:
            seen_ids.add(doc_id)
            results.append(
                {
                    "title": title,
                    "summary": summary,
                    "sentences": json.loads(sents_json),
                }
            )

        # Pass 2: Disjunctive (OR) query over informative tokens if AND returned < limit
        if len(results) < limit and len(tokens) > 1:
            info_tokens = [t for t in tokens if t not in _STOPWORDS] or tokens
            or_expr = " OR ".join(f'"{tok}"' for tok in info_tokens[:10])
            try:
                or_rows = conn.execute(
                    """
                    SELECT p.doc_id, p.title, p.summary, p.sentences_json,
                           bm25(pages_fts, 10.0, 1.0) AS rank_score
                    FROM pages_fts
                    JOIN pages p ON p.doc_id = pages_fts.rowid
                    WHERE pages_fts MATCH ?
                    ORDER BY rank_score ASC, p.doc_id ASC
                    LIMIT ?
                    """,
                    (or_expr, limit * 2),
                ).fetchall()
            except sqlite3.OperationalError:
                or_rows = []

            for doc_id, title, summary, sents_json, _ in or_rows:
                if doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)
                results.append(
                    {
                        "title": title,
                        "summary": summary,
                        "sentences": json.loads(sents_json),
                    }
                )
                if len(results) >= limit:
                    break

        return results


class OfflineWikiDocstore:
    """Stateful per-branch document explorer matching HotPotQA ReAct/LATS semantics."""

    def __init__(self, index: OfflineWikiIndex) -> None:
        self.index = index
        self.current_title: str | None = None
        self.current_sentences: list[str] = []
        self.lookup_str: str = ""
        self.lookup_index: int = 0

    def reset(self) -> None:
        self.current_title = None
        self.current_sentences = []
        self.lookup_str = ""
        self.lookup_index = 0

    def clone_state(self) -> dict[str, Any]:
        return {
            "current_title": self.current_title,
            "current_sentences": list(self.current_sentences),
            "lookup_str": self.lookup_str,
            "lookup_index": self.lookup_index,
        }

    def restore_state(self, state: dict[str, Any] | None) -> None:
        if not state:
            self.reset()
            return
        self.current_title = state.get("current_title")
        self.current_sentences = list(state.get("current_sentences") or [])
        self.lookup_str = str(state.get("lookup_str") or "")
        self.lookup_index = int(state.get("lookup_index") or 0)

    def _load_doc(self, doc: dict[str, Any], similar_titles: list[str] | None = None) -> str:
        self.current_title = str(doc["title"])
        self.current_sentences = list(doc["sentences"])
        self.lookup_str = ""
        self.lookup_index = 0
        # Return up to 5 sentences (matching HotpotWikiEnv._get_page_obs)
        obs = " ".join(self.current_sentences[:5]).strip()
        if not obs:
            obs = str(doc.get("summary") or "").strip()
        # If disambiguation stub, surface similar page titles so multi-hop agents can disambiguate
        lower_obs = obs.lower()
        if similar_titles and (
            "may refer to" in lower_obs
            or "refers to one of" in lower_obs
            or obs.endswith(":")
        ):
            alts = [t for t in similar_titles if t != self.current_title][:5]
            if alts:
                obs = f"{obs} Similar: {alts}."
        return obs

    def search(self, entity: str) -> str:
        raw_entity = str(entity or "").strip()
        norm = normalize_title_key(raw_entity)
        if not norm:
            return f"Could not find {raw_entity}."

        # 1. Exact normalized title lookup (plus '&' <-> 'and' equivalence)
        candidate_keys = [norm]
        if " & " in norm:
            candidate_keys.append(re.sub(r"\s*&\s*", " and ", norm))
        elif " and " in norm:
            candidate_keys.append(re.sub(r"\band\b", "&", norm))
            candidate_keys.append(re.sub(r"\s+and\s+", " & ", norm))

        for key in candidate_keys:
            exact = self.index.get_exact(key)
            if exact is not None:
                lower_sum = exact["summary"].lower()
                sim_titles: list[str] | None = None
                if "may refer to" in lower_sum or "refers to one of" in lower_sum or exact["summary"].strip().endswith(":"):
                    sim_titles = [d["title"] for d in self.index.search_fts(raw_entity, limit=6)]
                return self._load_doc(exact, similar_titles=sim_titles)

        # 2. FTS5 search across 72K+ 2017 Wikipedia articles
        fts_hits = self.index.search_fts(raw_entity, limit=6)
        if not fts_hits:
            self.current_title = None
            self.current_sentences = []
            return f"Could not find {raw_entity}."

        # Check if top-1 candidate is a strong direct title match (e.g. stripped parenthetical or high token overlap)
        q_toks = _content_tokens(raw_entity)
        top = fts_hits[0]
        top_base = _PAREN_SUFFIX_RE.sub("", normalize_title_key(top["title"]))
        q_base = _PAREN_SUFFIX_RE.sub("", norm)
        t_toks = _content_tokens(top["title"])

        same_base_count = sum(
            1
            for d in fts_hits[:5]
            if _PAREN_SUFFIX_RE.sub("", normalize_title_key(d["title"])) == q_base
        )
        overlap = len(q_toks & t_toks)
        q_cov = overlap / max(1, len(q_toks))
        t_cov = overlap / max(1, len(t_toks))

        if (top_base == q_base and same_base_count == 1) or (q_cov >= 0.80 and t_cov >= 0.65):
            sim_titles = [d["title"] for d in fts_hits[1:6]]
            return self._load_doc(top, similar_titles=sim_titles)

        # Otherwise return ReAct/LATS standard "Could not find X. Similar: [...]" while pre-loading top-1 as fallback
        self.current_title = str(top["title"])
        self.current_sentences = list(top["sentences"])
        self.lookup_str = ""
        self.lookup_index = 0
        similar_list = [d["title"] for d in fts_hits[:5]]
        return f"Could not find {raw_entity}. Similar: {similar_list}."

    def lookup(self, keyword: str) -> str:
        if self.current_title is None or not self.current_sentences:
            return "No results."
        clean_kw = str(keyword or "").strip()
        if len(clean_kw) >= 2 and clean_kw[0] == clean_kw[-1] and clean_kw[0] in ('"', "'"):
            clean_kw = clean_kw[1:-1].strip()
        kw_lower = clean_kw.lower()
        if not kw_lower:
            return "No results."

        if kw_lower != self.lookup_str:
            self.lookup_str = kw_lower
            self.lookup_index = 0
        else:
            self.lookup_index += 1

        # Also group into full paragraph fallback if multi-word keyword spans sentence split
        matches = [s for s in self.current_sentences if kw_lower in s.lower()]
        if not matches:
            full_para = " ".join(self.current_sentences)
            if kw_lower in full_para.lower():
                matches = [full_para]

        if not matches:
            return "No results."
        if self.lookup_index >= len(matches):
            return "No more results."
        return f"(Result {self.lookup_index + 1} / {len(matches)}) {matches[self.lookup_index]}"


def _run_verification() -> None:
    from concurrent.futures import ThreadPoolExecutor
    import math

    idx = OfflineWikiIndex(DEFAULT_SQLITE_PATH)
    data = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))

    docstore = OfflineWikiDocstore(idx)
    exact_sf_hits = 0
    total_sf = 0
    latencies_ms: list[float] = []

    for row in data:
        seen_titles = {sf[0] for sf in row.get("supporting_facts", [])}
        for title in seen_titles:
            total_sf += 1
            t0 = time.perf_counter_ns()
            obs = docstore.search(title)
            dt_ms = (time.perf_counter_ns() - t0) / 1e6
            latencies_ms.append(dt_ms)
            if docstore.current_title is not None and normalize_title_key(docstore.current_title) == normalize_title_key(title):
                exact_sf_hits += 1

    # Fuzzy / adversarial / FTS5 syntax-safety queries
    fuzzy_queries = [
        'The Prince and Me (2004 film)',
        'David Beckham\'s football manager',
        'Shirley Temple "ambassador" (1974) [test] OR AND NOT * ^',
        'Kiss & Tell (1945 film)',
        'High Plains',
        'nonexistent_xyz_entity_987654321',
    ]
    fuzzy_latencies_ms: list[float] = []
    fuzzy_samples: dict[str, str] = {}
    for q in fuzzy_queries:
        t0 = time.perf_counter_ns()
        res = docstore.search(q)
        fuzzy_latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
        fuzzy_samples[q] = res[:180]

    # Concurrent 16-thread stress test (simulating LATS multi-task parallel branches)
    sample_titles = [row["supporting_facts"][0][0] for row in data[:400] if row.get("supporting_facts")]

    def _worker_query(t: str) -> float:
        ds = OfflineWikiDocstore(idx)
        s0 = time.perf_counter_ns()
        _ = ds.search(t)
        _ = ds.lookup("in")
        return (time.perf_counter_ns() - s0) / 1e6

    with ThreadPoolExecutor(max_workers=16) as pool:
        conc_ms = list(pool.map(_worker_query, sample_titles))

    latencies_ms.sort()
    conc_ms.sort()
    p50 = latencies_ms[len(latencies_ms) // 2]
    p95 = latencies_ms[math.ceil(0.95 * len(latencies_ms)) - 1]
    p99 = latencies_ms[math.ceil(0.99 * len(latencies_ms)) - 1]
    cp95 = conc_ms[math.ceil(0.95 * len(conc_ms)) - 1]

    report = {
        "sqlite_path": str(DEFAULT_SQLITE_PATH),
        "sqlite_size_mib": round(DEFAULT_SQLITE_PATH.stat().st_size / 1048576, 2),
        "dev_questions": len(data),
        "unique_sf_queries": total_sf,
        "sf_exact_hits": exact_sf_hits,
        "sf_hit_rate_pct": round(100.0 * exact_sf_hits / max(1, total_sf), 4),
        "exact_search_latency_ms": {
            "p50": round(p50, 4),
            "p95": round(p95, 4),
            "p99": round(p99, 4),
            "max": round(max(latencies_ms), 4),
        },
        "concurrent_16way_search_plus_lookup_p95_ms": round(cp95, 4),
        "fuzzy_and_adversarial_samples": fuzzy_samples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _run_verification()
