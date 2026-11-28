#!/usr/bin/env python3
"""
G2 Unconventional Syntax (OPUS TED2020 + OPUS OpenSubtitles)
============================================================
Three clear stages:
  1. Load raw parallel data (OPUS TED2020 + cached OPUS OpenSubtitles clean slice) and save
     all basic-quality matched non-SVO / non-declarative candidates to `total.csv`
     WITHOUT keeping unverified coarse labels.
  2. Coarse structural bucketing (ONLY as an in-memory helper for balanced sampling):
     - Separates interrogatives (`?`) from declaratives first:
         * `wh_question_5w1h` : 5W1H special questions (`What/Who/Where/When/Why/Which/How...?`)
         * `yes_no_question`  : auxiliary-fronted polar questions (`Do/Is/Are/Have/Can/Should...?`)
     - Declarative non-SVO structures (strictly non-question):
         * `negative_or_adverbial_inversion`
         * `conditional_inversion` (requires comma + modal apodosis; excludes polar/alt questions)
         * `wh_cleft_fronting`
         * `parenthetical_interruption`
         * `long_relative_clause`
         * `subject_ellipsis`
  3. Balanced random sampling (seed=42, NO `abs(word_count - 15)` length compression!):
     Water-fill equal quotas across all coarse buckets to sample 100 sentences, then
     **DROP the coarse bucket label** when writing `filtered.csv` so rough sampling heuristics
     are never misused for subtype conclusions.

Outputs (in `./experiment/corpora/group2/`):
  - total.csv    : All quality-filtered natural candidates (`id`, `source_en`, `ref_cn`,
                   `corpus_source`, `word_count`)
  - filtered.csv : 100 balanced sentences (`id`, `source_en`, `ref_cn`, `corpus_source`,
                   `word_count`) — coarse helper tags intentionally discarded
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import statistics
import sys
import zipfile
from collections import Counter
from pathlib import Path

import requests
from datasets import load_dataset
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group2"

TED2020_URLS = [
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/en-zh_cn.txt.zip",
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/en-zh.txt.zip",
]
OPENSUB_SLICE_LIMIT = 40000
RANDOM_SEED = 42
TARGET_N = 100

FIELDNAMES = ["id", "source_en", "ref_cn", "corpus_source", "word_count"]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—]+$")
ZH_TRAILING_INCOMPLETE_RE = re.compile(r"[，、：；,;:\-–—]\s*$")
PROFANITY_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|cunt\w*|dick\w*|cock\w*|pussy|whore|slut|nigg\w*|"
    r"faggot|retard\w*|rape\w*|asshole\w*|bastard\w*)\b",
    re.IGNORECASE,
)

# Coarse structural patterns (used ONLY for balanced sampling, then discarded)
P_WH_Q = re.compile(
    r"^(What|Who|Whom|Whose|Where|When|Why|Which|How)\b",
    re.IGNORECASE,
)
P_YESNO_Q = re.compile(
    r"^(Do|Does|Did|Is|Are|Was|Were|Have|Has|Had|Can|Could|Will|Would|Should|May|Might)\s+\w+",
    re.IGNORECASE,
)
P_NEG_INV = re.compile(
    r"^(Never|Seldom|Rarely|Hardly|Scarcely|Little|Not only|Only then|Only when|Only after|No sooner)\s+"
    r"(have|has|had|did|do|does|will|would|can|could|should)\b",
    re.IGNORECASE,
)
P_COND_INV = re.compile(
    r"^(Had|Were|Should)\s+(I|you|we|they|he|she|it)\b",
    re.IGNORECASE,
)
APODOSIS_MODAL_RE = re.compile(
    r"\b(would|wouldn't|would've|could|couldn't|could've|might|may|will|won't|can|cannot|can't|shall|should)\b",
    re.IGNORECASE,
)
P_WH_CLEFT = re.compile(
    r"^What\s+(?:I|you|we|they|he|she)\s+\w+(?:\s+\w+){1,6}\s+(?:is|was)\s+",
    re.IGNORECASE,
)
P_PARENTHETICAL = re.compile(
    r"^[A-Z][A-Za-z' ]{4,30},\s+(?:which|who|though|although|however|after all|believe it or not|as far as I know)[^,]{6,45},\s+[a-z]+"
)
P_LONG_RC = re.compile(
    r"^The\s+[a-z]+(?:\s+[a-z]+)?\s+(?:who|which|that)\s+[A-Za-z' ]{12,45}\s+"
    r"(?:was|were|is|are|has|have|had|became|turned|made|went|left|came)\b"
)
P_ELLIPSIS = re.compile(
    r"^(Thought you|Never thought|Didn't mean|Didn't know|Couldn't have|Should've|Would've|"
    r"Sounds like|Looks like|Guess I|Wish I|Wonder if|Funny how|No wonder)\b",
    re.IGNORECASE,
)


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text))


def count_chinese(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text or ""))


def count_latin(text: str) -> int:
    return len(re.findall(r"[A-Za-z]", text or ""))


def proper_noun_ratio(text: str) -> float:
    tokens = re.findall(r"[A-Za-z]+", text)
    if len(tokens) <= 1:
        return 0.0
    mid_caps = sum(1 for tok in tokens[1:] if tok[0].isupper() and tok != "I")
    return mid_caps / (len(tokens) - 1)


def is_question(text: str) -> bool:
    return text.strip().rstrip("\"'”’)] ").endswith("?")


def assign_coarse_bucket(en: str) -> str:
    """Coarse heuristic bucket for balanced sampling ONLY (dropped before saving)."""
    if is_question(en):
        if P_WH_Q.search(en):
            return "wh_question_5w1h"
        if P_YESNO_Q.search(en):
            return "yes_no_question"
        return ""

    # Strictly declarative non-SVO structures
    if P_NEG_INV.search(en):
        return "negative_or_adverbial_inversion"
    if P_COND_INV.search(en) and "," in en and APODOSIS_MODAL_RE.search(en.split(",", 1)[1]):
        return "conditional_inversion"
    if P_WH_CLEFT.search(en):
        return "wh_cleft_fronting"
    if P_PARENTHETICAL.search(en):
        return "parenthetical_interruption"
    if P_LONG_RC.search(en):
        return "long_relative_clause"
    if P_ELLIPSIS.search(en):
        return "subject_ellipsis"
    return ""


def passes_basic_quality(en: str, zh: str, wc: int) -> bool:
    if not (10 <= wc <= 24):
        return False
    if not (en and en[0].isupper() and en[-1] in ".?!"):
        return False
    if not CLEAN_EN_RE.match(en) or PROFANITY_RE.search(en):
        return False
    if en.count('"') % 2 == 1 or re.search(r"[0-9\(\)\[\]]|\s-\s", en):
        return False
    if proper_noun_ratio(en) > 0.12:
        return False
    zh_c = count_chinese(zh)
    if zh_c < 5 or count_latin(zh) > 2:
        return False
    if ZH_TRAILING_INCOMPLETE_RE.search(zh):
        return False
    ratio = zh_c / max(wc, 1)
    if not (1.0 <= ratio <= 3.2):
        return False
    return True


def fetch_opensubtitles_clean(limit: int = OPENSUB_SLICE_LIMIT) -> list[tuple[str, str]]:
    cache_file = RAW_CACHE_DIR / f"opensubtitles_clean_{limit}.jsonl"
    if cache_file.exists() and cache_file.stat().st_size > 0:
        print(f"  [cache hit] {cache_file.name}")
        with open(cache_file, encoding="utf-8") as f:
            return [(obj["en"], obj["zh"]) for obj in (json.loads(line) for line in f)]

    print(f"  [streaming] FradSer/OpenSubtitles-en-zh-cn-20m ({limit} clean pairs)...")
    ds = load_dataset("FradSer/OpenSubtitles-en-zh-cn-20m", split="train", streaming=True)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f, tqdm(total=limit, desc="OpenSubtitles") as pbar:
        for item in ds:
            en = clean_ws(str(item.get("source", "")))
            zh = clean_ws(str(item.get("target", "")))
            if not en or not zh:
                continue
            key = en.lower()
            if key in seen:
                continue
            seen.add(key)
            pairs.append((en, zh))
            f.write(json.dumps({"en": en, "zh": zh}, ensure_ascii=False) + "\n")
            pbar.update(1)
            if len(pairs) >= limit:
                break
    return pairs


def load_ted2020_pairs() -> list[tuple[str, str]]:
    zip_path = RAW_CACHE_DIR / "TED2020_en_zh_cn.txt.zip"
    if not zip_path.exists():
        for url in TED2020_URLS:
            try:
                resp = requests.get(url, stream=True, timeout=60)
                resp.raise_for_status()
                tmp = zip_path.with_suffix(".zip.part")
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                tmp.rename(zip_path)
                break
            except Exception:
                pass
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        en_name = next(n for n in names if n.endswith(".en"))
        zh_name = next(n for n in names if n.endswith(".zh_cn") or n.endswith(".zh"))
        en_lines = zf.read(en_name).decode("utf-8", errors="replace").splitlines()
        zh_lines = zf.read(zh_name).decode("utf-8", errors="replace").splitlines()
    print(f"  [loaded TED2020] {len(en_lines):,} parallel En-Zh sentences")
    return list(zip(en_lines, zh_lines))


def allocate_balanced_quotas(bucket_sizes: dict[str, int], target: int) -> dict[str, int]:
    """Water-fill as evenly as possible across all non-empty coarse buckets."""
    quotas = {b: 0 for b in bucket_sizes}
    remaining = target
    active = sorted(b for b, n in bucket_sizes.items() if n > 0)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active = []
        for b in active:
            if remaining <= 0:
                break
            can_add = min(share, bucket_sizes[b] - quotas[b], remaining)
            quotas[b] += can_add
            remaining -= can_add
            if quotas[b] < bucket_sizes[b]:
                next_active.append(b)
        if not next_active:
            break
        active = next_active
    return quotas


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path.relative_to(EXPERIMENT_DIR.parent)} ({len(rows)} rows)")


def summarize_wc(rows: list[dict]) -> str:
    wcs = [int(r["word_count"]) for r in rows]
    sd = statistics.stdev(wcs) if len(wcs) > 1 else 0.0
    return f"n={len(wcs)}, mean={statistics.mean(wcs):.2f}, sd={sd:.2f}, median={statistics.median(wcs):.1f}, range=[{min(wcs)}, {max(wcs)}]"


def main() -> None:
    print("=== [G2 Syntax] TED2020 + OpenSubtitles: Coarse-Bucket Balanced Sampling (Tags Dropped) ===")
    ted_pairs = load_ted2020_pairs()
    opensub_pairs = fetch_opensubtitles_clean(OPENSUB_SLICE_LIMIT)

    rows_total: list[dict] = []
    buckets: dict[str, list[dict]] = {}
    seen_en: set[str] = set()

    sources = [
        ("G2_TED", "OPUS TED2020 (en-zh_cn)", ted_pairs),
        ("G2_OS", "OPUS OpenSubtitles (en-zh_cn)", opensub_pairs),
    ]
    for prefix, src_label, pairs in sources:
        for idx, (en_raw, zh_raw) in enumerate(pairs, start=1):
            en = clean_ws(en_raw)
            zh = clean_ws(zh_raw)
            if not en or not zh:
                continue
            bucket = assign_coarse_bucket(en)
            if not bucket:
                continue
            wc = count_words(en)
            if not passes_basic_quality(en, zh, wc):
                continue
            key = en.lower()
            if key in seen_en:
                continue
            seen_en.add(key)

            row = {
                "id": f"{prefix}_L{idx:06d}",
                "source_en": en,
                "ref_cn": zh,
                "corpus_source": src_label,
                "word_count": wc,
            }
            rows_total.append(row)
            buckets.setdefault(bucket, []).append(row)

    # Save total.csv WITHOUT coarse labels
    write_csv(OUT_DIR / "total.csv", rows_total)

    # Balanced random sampling across coarse buckets (NO abs(wc - 15) bias!)
    rng = random.Random(RANDOM_SEED)
    bucket_sizes = {b: len(items) for b, items in sorted(buckets.items())}
    quotas = allocate_balanced_quotas(bucket_sizes, TARGET_N)

    filtered_rows: list[dict] = []
    print("\n  [coarse sampling helper summary — labels NOT written to CSV]")
    for b in sorted(buckets.keys()):
        pool = list(buckets[b])
        rng.shuffle(pool)
        chosen = pool[: quotas[b]]
        filtered_rows.extend(chosen)
        print(f"    {b:32s}: pool={len(pool):4d} -> sampled={len(chosen):2d} | sampled wc: {summarize_wc(chosen)}")

    filtered_rows.sort(key=lambda r: r["id"])
    # Save filtered.csv WITHOUT coarse labels
    write_csv(OUT_DIR / "filtered.csv", filtered_rows)

    print(f"\n  [total.csv]    {summarize_wc(rows_total)}")
    print(f"  [filtered.csv] {summarize_wc(filtered_rows)} | sources={dict(Counter(r['corpus_source'] for r in filtered_rows))}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
