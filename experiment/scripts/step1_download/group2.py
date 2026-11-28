#!/usr/bin/env python3
"""
G2 Unconventional Syntax (非常规句法与长距依存，100% 带人工中文译文 ref_cn)
- Official Sources:
  1. OPUS OpenSubtitles (en-zh_cn, strictly cleaned slice with zero bilingual English leaks)
  2. OPUS TED2020 (en-zh_cn, for clean negative/conditional inversions & parenthetical interruptions)
  3. 6 Classic Linguistics Syntax Benchmark sentences (garden-path / nested relative / inversion)
- Output Dir     : ./experiment/corpora/group2/
- Native Columns : id, source_en, ref_cn, syntax_type, corpus_source, word_count
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import zipfile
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

FIELDNAMES = ["id", "source_en", "ref_cn", "syntax_type", "corpus_source", "word_count"]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—]+$")
PROFANITY_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|cunt\w*|dick\w*|cock\w*|pussy|whore|slut|nigg\w*|"
    r"faggot|retard\w*|rape\w*|asshole\w*|bastard\w*)\b",
    re.IGNORECASE,
)

CLASSIC_SYNTAX_SENTENCES: list[dict[str, str]] = [
    {
        "source_en": "The old man the boat while the younger crew members prepare the sails.",
        "ref_cn": "老人们负责掌船，而年轻的船员们则准备风帆。",
        "syntax_type": "garden_path (verb 'man' misread as noun)",
    },
    {
        "source_en": "The horse raced past the barn fell right before the finish line.",
        "ref_cn": "那匹被策马赶过谷仓的马就在终点线前摔倒了。",
        "syntax_type": "garden_path (reduced relative clause)",
    },
    {
        "source_en": "The complex houses married and single soldiers and their families every winter.",
        "ref_cn": "这座建筑群每年冬天都为已婚和单身士兵及其家属提供住所。",
        "syntax_type": "garden_path (noun/verb ambiguity: complex/houses)",
    },
    {
        "source_en": "Never before in my entire life have I seen a sunset quite as breathtaking as this.",
        "ref_cn": "我这辈子还从未见过如此令人叹为观止的日落。",
        "syntax_type": "negative_inversion (fronted adverbial + aux-subject inversion)",
    },
    {
        "source_en": "Not only did the unexpected rain ruin our picnic, but it also delayed every train home.",
        "ref_cn": "突如其来的大雨不仅毁了我们的野餐，还耽误了每一班回家的火车。",
        "syntax_type": "negative_inversion (correlative not only... but also)",
    },
    {
        "source_en": "The friend who lent me the jacket I wore to the party moved abroad last month.",
        "ref_cn": "那个借给我去派对穿的外套的朋友上个月搬去国外了。",
        "syntax_type": "nested_relative_clause (long-distance subject-verb dependency)",
    },
]

SYNTAX_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"^(Never|Seldom|Rarely|Hardly|Scarcely|Little|Not only|Only then|Only when|Only after|No sooner)\s+"
            r"(have|has|had|did|do|does|will|would|can|could|should)\b",
            re.IGNORECASE,
        ),
        "negative_or_adverbial_inversion",
    ),
    (
        re.compile(r"^(Had I|Were I|Should you|Had we|Had he|Had she|Were it|Were we)\b", re.IGNORECASE),
        "conditional_inversion",
    ),
    (
        re.compile(
            r"^(Thought you|Never thought|Didn't mean|Didn't know|Couldn't have|Should've|Would've|"
            r"Sounds like|Looks like|Guess I|Wish I|Wonder if|Funny how|No wonder)\b",
            re.IGNORECASE,
        ),
        "colloquial_subject_ellipsis",
    ),
    (
        re.compile(
            r"^What\s+(?:I|you|we|they|he|she)\s+\w+(?:\s+\w+){1,6}\s+(?:is|was)\s+",
            re.IGNORECASE,
        ),
        "wh_cleft_fronting",
    ),
    (
        re.compile(
            r"^[A-Z][A-Za-z' ]{4,30},\s+(?:which|who|though|although|however|after all|believe it or not|as far as I know)[^,]{6,45},\s+[a-z]+",
        ),
        "parenthetical_interruption",
    ),
    (
        re.compile(
            r"^The\s+[a-z]+(?:\s+[a-z]+)?\s+(?:who|which|that)\s+[A-Za-z' ]{12,45}\s+(?:was|were|is|are|has|have|had|became|turned|made|went|left|came)\b",
        ),
        "long_relative_clause_dependency",
    ),
]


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


def is_clean_zh_ref(en: str, zh: str) -> bool:
    zh_c = count_chinese(zh)
    wc = count_words(en)
    if zh_c < 5 or count_latin(zh) > 2:
        return False
    if not (wc * 0.7 <= zh_c <= wc * 4.0):
        return False
    return True


def fetch_opensubtitles_clean(limit: int = OPENSUB_SLICE_LIMIT) -> list[tuple[str, str]]:
    cache_file = RAW_CACHE_DIR / f"opensubtitles_clean_{limit}.jsonl"
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and cache_file.stat().st_size > 0:
        print(f"  [cache hit] {cache_file.name}")
        with open(cache_file, encoding="utf-8") as f:
            return [(obj["en"], obj["zh"]) for obj in (json.loads(line) for line in f)]

    print(f"  [streaming] FradSer/OpenSubtitles-en-zh-cn-20m ({limit} strictly clean pairs)...")
    ds = load_dataset("FradSer/OpenSubtitles-en-zh-cn-20m", split="train", streaming=True)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    with open(cache_file, "w", encoding="utf-8") as f, tqdm(total=limit, desc="OpenSubtitles") as pbar:
        for item in ds:
            en = re.sub(r"^[-–—]\s*", "", clean_ws(str(item.get("source", ""))))
            zh = re.sub(r"^[-–—]\s*", "", clean_ws(str(item.get("target", ""))))
            if not en or not zh:
                continue
            wc = count_words(en)
            if not (6 <= wc <= 28):
                continue
            if not CLEAN_EN_RE.match(en):
                continue
            if re.search(r"(Previously on|♪|♫|Subtitles|www\.|http|\[.*?\])", en, re.IGNORECASE):
                continue
            if not is_clean_zh_ref(en, zh):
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
                print(f"  [downloading] {url}")
                resp = requests.get(url, stream=True, timeout=60)
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                tmp = zip_path.with_suffix(".zip.part")
                with open(tmp, "wb") as f, tqdm(
                    total=total, unit="B", unit_scale=True, desc=zip_path.name
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                tmp.rename(zip_path)
                break
            except Exception as exc:
                print(f"  [try next] {url} failed: {exc}")
    if not zip_path.exists():
        return []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        en_name = next((n for n in names if n.endswith(".en")), None)
        zh_name = next((n for n in names if n.endswith(".zh_cn") or n.endswith(".zh")), None)
        if not en_name or not zh_name:
            return []
        en_lines = zf.read(en_name).decode("utf-8", errors="replace").splitlines()
        zh_lines = zf.read(zh_name).decode("utf-8", errors="replace").splitlines()
    print(f"  [loaded TED2020] {len(en_lines):,} parallel En-Zh sentences")
    return list(zip(en_lines, zh_lines))


def match_syntax(en: str) -> str:
    for pat, label in SYNTAX_PATTERNS:
        if pat.search(en):
            return label
    return ""


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path} ({len(rows)} rows)")


def main() -> None:
    print("=== [G2 Syntax] OpenSubtitles (en-zh_cn) + TED2020 (en-zh_cn) + Classic Syntax ===")
    opensub_pairs = fetch_opensubtitles_clean(OPENSUB_SLICE_LIMIT)
    ted_pairs = load_ted2020_pairs()

    rows_total: list[dict] = []
    buckets: dict[str, list[dict]] = {label: [] for _, label in SYNTAX_PATTERNS}
    seen_en: set[str] = set()

    # 1. OpenSubtitles (keep first 20,000 clean rows in total.csv + scan all 40,000 for syntax hits)
    for idx, (en, zh) in enumerate(opensub_pairs, start=1):
        st = match_syntax(en)
        wc = count_words(en)
        row = {
            "id": f"G2_OS_{idx:05d}",
            "source_en": en,
            "ref_cn": zh,
            "syntax_type": st,
            "corpus_source": "OPUS OpenSubtitles (en-zh_cn)",
            "word_count": wc,
        }
        if idx <= 20000 or st:
            rows_total.append(row)
        if st and 10 <= wc <= 24 and not PROFANITY_RE.search(en) and proper_noun_ratio(en) <= 0.12 and not re.search(r"[0-9]", en):
            key = en.lower()
            if key not in seen_en:
                seen_en.add(key)
                buckets[st].append(row)

    # 2. TED2020 syntax matches (exceptionally clean punctuation & Simplified Chinese ref_cn)
    ted_hit_idx = 0
    for en_raw, zh_raw in ted_pairs:
        en = clean_ws(en_raw)
        zh = clean_ws(zh_raw)
        if not en or not zh:
            continue
        st = match_syntax(en)
        if not st:
            continue
        if not CLEAN_EN_RE.match(en) or not is_clean_zh_ref(en, zh):
            continue
        wc = count_words(en)
        if not (10 <= wc <= 24):
            continue
        if re.search(r"[0-9\(\)\[\]]", en) or proper_noun_ratio(en) > 0.10:
            continue
        key = en.lower()
        if key in seen_en:
            continue
        seen_en.add(key)
        ted_hit_idx += 1
        row = {
            "id": f"G2_TED_{ted_hit_idx:04d}",
            "source_en": en,
            "ref_cn": zh,
            "syntax_type": st,
            "corpus_source": "OPUS TED2020 (en-zh_cn)",
            "word_count": wc,
        }
        rows_total.append(row)
        buckets[st].append(row)

    # 3. Classic linguistic syntax benchmark items
    classic_rows: list[dict] = []
    for idx, item in enumerate(CLASSIC_SYNTAX_SENTENCES, start=1):
        crow = {
            "id": f"G2_CL_{idx:02d}",
            "source_en": item["source_en"],
            "ref_cn": item["ref_cn"],
            "syntax_type": item["syntax_type"],
            "corpus_source": "Classic Linguistics Syntax Benchmark",
            "word_count": count_words(item["source_en"]),
        }
        classic_rows.append(crow)
        rows_total.append(crow)

    write_csv(OUT_DIR / "total.csv", rows_total)

    # Build a balanced 100-row filtered shortlist across all syntactic subtypes
    filtered_rows: list[dict] = list(classic_rows)
    used_ids: set[str] = {r["id"] for r in filtered_rows}
    per_bucket_cap = 16
    sorted_buckets: dict[str, list[dict]] = {}
    for label, items in buckets.items():
        sorted_buckets[label] = sorted(
            items,
            key=lambda r: (
                0 if "TED2020" in r["corpus_source"] else 1,
                0 if r["source_en"][-1] in ".?!" else 1,
                abs(r["word_count"] - 15),
            ),
        )
        for r in sorted_buckets[label][:per_bucket_cap]:
            if r["id"] not in used_ids:
                used_ids.add(r["id"])
                filtered_rows.append(r)

    # Top up to 100 from remaining high-quality syntax hits if any bucket had fewer than 16
    if len(filtered_rows) < 100:
        leftovers = [
            r
            for items in sorted_buckets.values()
            for r in items[per_bucket_cap:]
            if r["id"] not in used_ids
        ]
        leftovers.sort(key=lambda r: (0 if "TED2020" in r["corpus_source"] else 1, abs(r["word_count"] - 15)))
        for r in leftovers:
            filtered_rows.append(r)
            if len(filtered_rows) >= 100:
                break

    write_csv(OUT_DIR / "filtered.csv", filtered_rows[:100])
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
