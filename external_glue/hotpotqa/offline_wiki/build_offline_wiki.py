#!/usr/bin/env python3
"""Download HotPotQA 2017 Wikipedia shards & build indexed offline SQLite+FTS5 corpus."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import re
import sqlite3
import time
import unicodedata
import urllib.request

import pyarrow.parquet as pq

OUT_DIR = Path("/root/phr/outputs/m0-smoke/via-hotpotqa-smoke/offline_wiki")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FULLWIKI_JSON = Path("/root/phr/outputs/m0-smoke/via-agentbench/dataset/hotpot_dev_fullwiki_v1.json")
SQLITE_PATH = OUT_DIR / "hotpot_wiki_2017.sqlite"

SHARDS = [
    (
        "distractor_val.parquet",
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet",
        27452575,
        "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    ),
    (
        "distractor_train0.parquet",
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/train-00000-of-00002.parquet",
        165624177,
        "76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68",
    ),
    (
        "distractor_train1.parquet",
        "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/train-00001-of-00002.parquet",
        166162479,
        "713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f",
    ),
]


def normalize_title_key(raw: str) -> str:
    txt = html.unescape(str(raw or "")).strip()
    txt = unicodedata.normalize("NFKC", txt)
    txt = txt.replace("_", " ")
    txt = re.sub(r"\s+", " ", txt)
    return txt.lower()


def download_shard(name: str, url: str, size: int, expected_sha256: str, workers: int = 48) -> Path:
    dest = OUT_DIR / name
    if dest.is_file() and dest.stat().st_size == size:
        actual = hashlib.sha256(dest.read_bytes()).hexdigest()
        if actual == expected_sha256:
            print(f"[OK] {name} already verified ({size:,} bytes)", flush=True)
            return dest

    part_size = 512 * 1024  # 512 KiB per range request (~5s each even under CDN per-socket cap)
    n_parts = (size + part_size - 1) // part_size
    print(
        f"[DL] Downloading {name} ({size / 1048576:.1f} MiB, {n_parts}x512KiB chunks) with {workers} range workers...",
        flush=True,
    )

    def _fetch_part(idx: int) -> tuple[int, bytes]:
        a = idx * part_size
        b = min(size - 1, (idx + 1) * part_size - 1)
        for attempt in range(8):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={a}-{b}",
                        "User-Agent": "Mozilla/5.0",
                        "Connection": "close",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    chunk = resp.read()
                if len(chunk) != (b - a + 1):
                    raise IOError(f"Short read {len(chunk)} != {b - a + 1}")
                return idx, chunk
            except Exception as exc:
                if attempt == 7:
                    raise RuntimeError(f"Chunk {idx}/{n_parts} failed: {exc}") from exc
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError("unreachable")

    from concurrent.futures import as_completed

    t0 = time.time()
    parts: list[bytes] = [b""] * n_parts
    done_cnt = 0
    step_report = max(1, n_parts // 5)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_fetch_part, idx) for idx in range(n_parts)]
        for fut in as_completed(futs):
            idx, chunk = fut.result()
            parts[idx] = chunk
            done_cnt += 1
            if done_cnt % step_report == 0 or done_cnt == n_parts:
                elapsed = max(0.001, time.time() - t0)
                done_mib = (done_cnt * part_size) / 1048576
                print(
                    f"  [{name}] {done_cnt}/{n_parts} chunks (~{min(done_mib, size / 1048576):.1f} MiB) "
                    f"in {elapsed:.1f}s ({min(done_mib, size / 1048576) / elapsed:.2f} MiB/s)",
                    flush=True,
                )
    blob = b"".join(parts)
    actual = hashlib.sha256(blob).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA256 mismatch for {name}: got {actual}, expected {expected_sha256}")
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(dest)
    dt = time.time() - t0
    print(f"[OK] {name} downloaded & verified in {dt:.1f}s ({size / 1048576 / dt:.2f} MiB/s)", flush=True)
    return dest


def main() -> None:
    import sys

    include_train = "--include-train" in sys.argv[1:]
    active_shards = SHARDS if include_train else SHARDS[:1]
    paths = [download_shard(*s) for s in active_shards]
    for extra_shard in SHARDS[1:]:
        extra_path = OUT_DIR / extra_shard[0]
        if extra_path.is_file() and extra_path.stat().st_size == extra_shard[2] and extra_path not in paths:
            paths.append(extra_path)

    t0 = time.time()
    articles: dict[str, tuple[str, list[str]]] = {}  # norm_title -> (canonical_title, sentences_list)

    def _ingest(title: str, sents: list[str]) -> None:
        clean_title = html.unescape(str(title)).strip()
        if not clean_title:
            return
        clean_sents = [html.unescape(str(s)).strip() for s in sents if str(s).strip()]
        if not clean_sents:
            return
        key = normalize_title_key(clean_title)
        prev = articles.get(key)
        if prev is None or sum(len(x) for x in clean_sents) > sum(len(x) for x in prev[1]):
            articles[key] = (clean_title, clean_sents)

    # 1. Ingest hotpot_dev_fullwiki_v1.json
    if FULLWIKI_JSON.is_file():
        fw_data = json.loads(FULLWIKI_JSON.read_text(encoding="utf-8"))
        for row in fw_data:
            for title, sents in row.get("context", []):
                _ingest(title, sents)
        print(f"[INGEST] After fullwiki_dev_json: {len(articles):,} unique articles", flush=True)

    # 2. Ingest official validation & train parquet shards
    for p in paths:
        tbl = pq.read_table(p, columns=["context"])
        ctx_col = tbl["context"].to_pylist()
        for ctx in ctx_col:
            for title, sents in zip(ctx["title"], ctx["sentences"]):
                _ingest(title, sents)
        print(f"[INGEST] After {p.name}: {len(articles):,} unique articles", flush=True)

    # 3. Write indexed SQLite + FTS5 database
    tmp_db = SQLITE_PATH.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -500000;")

    conn.execute(
        """
        CREATE TABLE pages (
            doc_id INTEGER PRIMARY KEY,
            norm_title TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            sentences_json TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE pages_fts USING fts5(
            title,
            summary,
            content='pages',
            content_rowid='doc_id',
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )

    batch: list[tuple[int, str, str, str, str]] = []
    for doc_id, (norm_key, (title, sents)) in enumerate(sorted(articles.items()), start=1):
        summary = " ".join(sents)
        batch.append((doc_id, norm_key, title, summary, json.dumps(sents, ensure_ascii=False)))
        if len(batch) >= 20000:
            conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", batch)
            batch.clear()
    if batch:
        conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", batch)
        batch.clear()

    print("[FTS5] Populating FTS5 index and optimizing...", flush=True)
    conn.execute("INSERT INTO pages_fts(pages_fts) VALUES('rebuild');")
    conn.execute("INSERT INTO pages_fts(pages_fts) VALUES('optimize');")
    conn.commit()
    conn.close()

    tmp_db.replace(SQLITE_PATH)
    dt = time.time() - t0
    print(
        f"[DONE] Built {SQLITE_PATH} ({SQLITE_PATH.stat().st_size / 1048576:.1f} MiB) "
        f"with {len(articles):,} unique 2017 Wikipedia articles in {dt:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
