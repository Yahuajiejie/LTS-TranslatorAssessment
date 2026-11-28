#!/usr/bin/env python3
"""
G3 Colloquial Dialogue (OPUS OpenSubtitles — Direct Unbiased Sampling)
======================================================================
Three clear stages (NO noisy keyword-based slang labeling):
  1. Load cached OPUS OpenSubtitles (en-zh_cn, 40,000 clean movie/TV dialogue pairs)
     and save the full raw table to `experiment/corpora/group3/total.csv`.
  2. Apply objective text & subtitle quality filters (NO slang regex, NO `abs(wc - 14)` bias):
     - Word count 10–24 words
     - Starts with uppercase letter (excludes OCR lowercase 'l' errors) and ends with '.', '?', or '!'
     - Balanced quotes, no truncated word cutoffs (`word...`), no multi-speaker merged lines (` - `)
     - No profanity, digits, brackets, or high proper-noun density (<= 0.12)
     - Simplified Chinese `ref_cn` (excludes Traditional Chinese rows & variant `麽`/`麼`),
       no trailing Chinese comma/colon, and balanced EN–ZH length ratio (1.0–3.0)
  3. Direct deterministic random sampling (`seed=42`) of 100 sentences into `filtered.csv`.

Outputs (in `./experiment/corpora/group3/`):
  - total.csv    : All 40,000 loaded OpenSubtitles pairs (`id`, `source_en`, `ref_cn`,
                   `corpus_source`, `word_count`)
  - filtered.csv : 100 randomly sampled colloquial dialogue sentences (`id`, `source_en`,
                   `ref_cn`, `corpus_source`, `word_count`) — zero unverified slang tags
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group3"
ERROR_CSV = OUT_DIR / "_tmp" / "error.csv"

OPENSUB_SLICE_LIMIT = 40000
RANDOM_SEED = 42
TARGET_N = 100

FIELDNAMES = ["id", "source_en", "ref_cn", "corpus_source", "word_count"]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—]+$")
ZH_TRAILING_INCOMPLETE_RE = re.compile(r"[，、：；,;:\-–—]\s*$")
TRUNCATED_WORD_RE = re.compile(r"[A-Za-z]\.\.\.\s*$")
PROFANITY_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|cunt\w*|dick\w*|cock\w*|pussy|whore|slut|nigg\w*|"
    r"faggot|retard\w*|rape\w*|asshole\w*|bastard\w*|your ass|my ass|his ass|her ass|virgin|sex\w*)\b",
    re.IGNORECASE,
)

# Strictly Traditional characters (plus variant 麽/麼) to exclude non-Simplified subtitle lines
TRAD_ONLY_CHARS = set(
    "這們會說來時國學為個對裡點後開關還進過從發動實際頭經樣當種應處問體題現讓給麼麽"
    "沒車東書買賣聽見話語讀寫誰邊裏萬兩嚴喪臨麗舉義樂習鄉亂產親億僅價優兒黨蘭興養獸"
    "內軍農淨準幾鳳憑擊劉創刪劑剝劇勸辦務勵勁勞勢勳匯區醫華協單衛卻廠廳歷厲壓厭廁廂"
    "廈廚縣參雙變敘疊葉號嘆啟嗆嗚喚驕倣"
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


def has_traditional_zh(text: str) -> bool:
    return any(ch in TRAD_ONLY_CHARS for ch in (text or ""))


def fetch_opensubtitles_clean(limit: int = OPENSUB_SLICE_LIMIT) -> list[tuple[str, str]]:
    cache_file = RAW_CACHE_DIR / f"opensubtitles_clean_{limit}.jsonl"
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and cache_file.stat().st_size > 0:
        print(f"  [cache hit] {cache_file.name}")
        with open(cache_file, encoding="utf-8") as f:
            return [(obj["en"], obj["zh"]) for obj in (json.loads(line) for line in f)]

    print(f"  [streaming] FradSer/OpenSubtitles-en-zh-cn-20m ({limit} clean pairs)...")
    ds = load_dataset("FradSer/OpenSubtitles-en-zh-cn-20m", split="train", streaming=True)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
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


def check_eligibility(en: str, zh: str, wc: int) -> str | None:
    if not (10 <= wc <= 24):
        return "word_count_out_of_range"
    if not (en and en[0].isupper() and en[-1] in ".?!"):
        return "incomplete_or_bad_case_or_punct"
    if TRUNCATED_WORD_RE.search(en):
        return "truncated_word_ellipsis"
    if not CLEAN_EN_RE.match(en):
        return "non_standard_chars"
    if en.count('"') % 2 == 1:
        return "unbalanced_quotes"
    if re.search(r"\s-\s|^-", en):
        return "multi_speaker_or_leading_dash"
    if re.search(r"[0-9\(\)\[\]]", en):
        return "digits_or_brackets"
    if PROFANITY_RE.search(en):
        return "profanity"
    if proper_noun_ratio(en) > 0.12:
        return "high_proper_noun_ratio"

    zh_c = count_chinese(zh)
    if zh_c < 5 or count_latin(zh) > 1:
        return "invalid_or_bilingual_leak_ref_cn"
    if has_traditional_zh(zh):
        return "traditional_chinese_ref"
    if ZH_TRAILING_INCOMPLETE_RE.search(zh):
        return "trailing_incomplete_zh_punct"
    ratio = zh_c / max(wc, 1)
    if not (1.0 <= ratio <= 3.0):
        return "en_zh_length_imbalance"
    return None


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


def load_error_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = (row.get("id") or "").strip()
            if rid:
                ids.add(rid)
    return ids


def main() -> None:
    print("=== [G3 Colloquial Dialogue] OPUS OpenSubtitles: Clean Filter -> Error Exclusion -> Random Sampling ===")
    opensub_pairs = fetch_opensubtitles_clean(OPENSUB_SLICE_LIMIT)
    error_ids = load_error_ids(ERROR_CSV)
    print(f"  [error.csv]    loaded {len(error_ids)} excluded IDs from {ERROR_CSV.relative_to(EXPERIMENT_DIR.parent)}")

    rows_total: list[dict] = []
    eligible: list[dict] = []
    excl_reasons: Counter[str] = Counter()

    for idx, (en_raw, zh_raw) in enumerate(opensub_pairs, start=1):
        en = clean_ws(en_raw)
        zh = clean_ws(zh_raw)
        wc = count_words(en)
        rid = f"G3_OS_{idx:05d}"
        row = {
            "id": rid,
            "source_en": en,
            "ref_cn": zh,
            "corpus_source": "OPUS OpenSubtitles (en-zh_cn)",
            "word_count": wc,
        }
        rows_total.append(row)

        if rid in error_ids:
            excl_reasons["excluded_by_error_csv"] += 1
            continue

        reason = check_eligibility(en, zh, wc)
        if reason is None:
            eligible.append(row)
        else:
            excl_reasons[reason] += 1

    write_csv(OUT_DIR / "total.csv", rows_total)

    # Deterministic hash-order sampling: stable under _tmp/error.csv exclusions
    # (adding an ID to error.csv replaces ONLY that row without reshuffling the other 99!)
    pool = sorted(
        eligible,
        key=lambda r: hashlib.md5(f"{RANDOM_SEED}:{r['id']}".encode()).hexdigest(),
    )
    filtered_rows = sorted(pool[:TARGET_N], key=lambda r: r["id"])
    write_csv(OUT_DIR / "filtered.csv", filtered_rows)

    print(f"  [filter]       total={len(rows_total)} -> eligible={len(eligible)}, excluded={len(rows_total) - len(eligible)}")
    print(f"  [excluded]     {dict(excl_reasons)}")
    print(f"  [eligible wc]  {summarize_wc(eligible)}")
    print(f"  [filtered wc]  {summarize_wc(filtered_rows)}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
