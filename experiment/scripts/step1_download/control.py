#!/usr/bin/env python3
"""
G0 Control (Standard Written English — FLORES-200)
==================================================
Three clear stages:
  1. Download / Load raw FLORES-200 (`dev` 997 + `devtest` 1,012 = 2,009 rows)
     together with its native metadata (`domain`, `topic`, `url`), and save `total.csv`.
  2. Base quality filtering (using native FLORES-200 `topic` labels + basic text checks):
     - Complete English declarative sentence (uppercase start, ends with '.', balanced quotes,
       clean characters, no digits/brackets/colons/semicolons/question or exclamation marks)
     - Word count within 10–24 words (NO artificial sorting toward 17 words)
     - Low proper-noun ratio (<= 0.12)
     - Exclude specialized medical / life-science / neuroscience topics using native `topic`
       labels (plus a light jargon regex safety net)
     - Valid Simplified Chinese reference (`ref_cn`) with reasonable EN–ZH length ratio
  3. Stratified random sampling (seed=42) by `(split, domain)` to produce 100 rows in `filtered.csv`.

Outputs (in `./experiment/corpora/control/`):
  - total.csv    : Full 2,009 rows with native FLORES-200 metadata
  - filtered.csv : 100 sampled rows (`id`, `source_en`, `ref_cn`, `split`, `domain`, `topic`,
                   `corpus_source`, `word_count`)
"""

from __future__ import annotations

import csv
import random
import re
import statistics
import tarfile
from collections import Counter
from pathlib import Path

import requests
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "control"

FLORES200_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
RANDOM_SEED = 42
TARGET_N = 100

TOTAL_FIELDS = [
    "id",
    "source_en",
    "ref_cn",
    "split",
    "domain",
    "topic",
    "url",
    "corpus_source",
    "word_count",
]

FILTERED_FIELDS = [
    "id",
    "source_en",
    "ref_cn",
    "split",
    "domain",
    "topic",
    "corpus_source",
    "word_count",
]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—]+$")

# Exclude specialized medical / life-science / neuroscience native FLORES topics
EXCLUDED_TOPIC_RE = re.compile(
    r"\b(health|disease|medicine|biology|cells|genetics|neuroscience|neuropsychology|"
    r"radiography|first aid|organ systems|sensory systems|parasitic|applied ecology|"
    r"origin of life|sexual health|mri)\b",
    re.IGNORECASE,
)

# Secondary safety net for sentences under generic topics (e.g. 'research', 'science')
SPECIALIZED_JARGON_RE = re.compile(
    r"\b(protein|gene|genome|cell|cellular|virus|viral|bacteria|enzyme|dna|rna|molecule|molecular|"
    r"chromosome|antibody|clinical|pathology|syndrome|chemotherapy|quantum|isotope|theorem|"
    r"algorithm|cryptography|microorganism|photosynthesis|mitochondria|hormone|foetal|fetal|"
    r"plumage|carotenoid|organism|species|anatomy|specimen|neurolog\w*|cardiac|pulmonary|"
    r"diabetes|insulin|vaccine|surgery|cancer|tumor|tumour)\b",
    re.IGNORECASE,
)


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text))


def count_chinese(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text or ""))


def proper_noun_ratio(text: str) -> float:
    tokens = re.findall(r"[A-Za-z]+", text)
    if len(tokens) <= 1:
        return 0.0
    mid_caps = sum(1 for tok in tokens[1:] if tok[0].isupper() and tok != "I")
    return mid_caps / (len(tokens) - 1)


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache hit] {dest.name}")
        return dest
    print(f"  [downloading] {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    tmp.rename(dest)
    return dest


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path.relative_to(EXPERIMENT_DIR.parent)} ({len(rows)} rows)")


def check_eligibility(row: dict) -> str | None:
    """Return None if eligible, otherwise a short exclusion reason."""
    en = row["source_en"]
    zh = row["ref_cn"]
    wc = row["word_count"]
    topic = row["topic"]

    if not (10 <= wc <= 24):
        return "word_count_out_of_range"
    if not (en and en[0].isupper() and en.endswith(".")):
        return "not_complete_declarative_sentence"
    if not CLEAN_EN_RE.match(en):
        return "non_standard_chars"
    if en.count('"') % 2 == 1:
        return "unbalanced_quotes"
    if re.search(r'[0-9"“”\(\)\[\];:/—–?!]', en):
        return "digits_or_complex_punctuation"
    if EXCLUDED_TOPIC_RE.search(topic):
        return "excluded_native_topic_bio_med"
    if SPECIALIZED_JARGON_RE.search(en):
        return "specialized_jargon"
    if proper_noun_ratio(en) > 0.12:
        return "high_proper_noun_ratio"

    zh_c = count_chinese(zh)
    if zh_c < 5 or not (wc * 0.8 <= zh_c <= wc * 3.8):
        return "en_zh_length_mismatch"
    return None


def compute_stratum_quotas(strata_sizes: dict[tuple[str, str], int], target: int) -> dict[tuple[str, str], int]:
    """Allocate `target` proportionally across `(split, domain)` strata, bounded by pool size."""
    total_avail = sum(strata_sizes.values())
    if total_avail < target:
        raise RuntimeError(f"Eligible pool ({total_avail}) is smaller than target ({target})")

    # Exact largest-remainder proportional allocation
    raw = {k: (v / total_avail) * target for k, v in strata_sizes.items()}
    quotas = {k: min(strata_sizes[k], int(val)) for k, val in raw.items()}
    remainder = target - sum(quotas.values())
    order = sorted(
        strata_sizes.keys(),
        key=lambda k: (raw[k] - int(raw[k]), strata_sizes[k], k),
        reverse=True,
    )
    for k in order:
        if remainder <= 0:
            break
        if quotas[k] < strata_sizes[k]:
            quotas[k] += 1
            remainder -= 1
    return quotas


def summarize_wc(rows: list[dict]) -> str:
    wcs = [int(r["word_count"]) for r in rows]
    return (
        f"n={len(wcs)}, mean={statistics.mean(wcs):.2f}, "
        f"sd={statistics.stdev(wcs):.2f}, median={statistics.median(wcs):.1f}, "
        f"range=[{min(wcs)}, {max(wcs)}]"
    )


def main() -> None:
    print("=== [G0 Control] FLORES-200: Download -> Native Labels -> Stratified Sampling ===")
    archive_path = download_file(FLORES200_URL, RAW_CACHE_DIR / "flores200_dataset.tar.gz")

    # Stage 1: Build complete raw CSV (`total.csv`) with native FLORES-200 metadata
    rows_total: list[dict] = []
    with tarfile.open(archive_path, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers()}
        for split in ("dev", "devtest"):
            en_key = next(k for k in members if k.endswith(f"/{split}/eng_Latn.{split}"))
            zh_key = next(k for k in members if k.endswith(f"/{split}/zho_Hans.{split}"))
            meta_key = next(k for k in members if k.endswith(f"/metadata_{split}.tsv"))

            en_lines = tar.extractfile(members[en_key]).read().decode("utf-8").splitlines()
            zh_lines = tar.extractfile(members[zh_key]).read().decode("utf-8").splitlines()
            meta_lines = tar.extractfile(members[meta_key]).read().decode("utf-8").splitlines()[1:]
            assert len(en_lines) == len(zh_lines) == len(meta_lines), f"Length mismatch in {split}"

            for idx, (en, zh, mline) in enumerate(zip(en_lines, zh_lines, meta_lines), start=1):
                parts = mline.split("\t")
                url = clean_ws(parts[0]) if len(parts) > 0 else ""
                domain = clean_ws(parts[1]) if len(parts) > 1 else ""
                topic = clean_ws(parts[2]) if len(parts) > 2 else ""
                en_clean = clean_ws(en)
                rows_total.append(
                    {
                        "id": f"G0_{split}_{idx:04d}",
                        "source_en": en_clean,
                        "ref_cn": clean_ws(zh),
                        "split": split,
                        "domain": domain,
                        "topic": topic,
                        "url": url,
                        "corpus_source": f"FLORES-200 ({split})",
                        "word_count": count_words(en_clean),
                    }
                )

    write_csv(OUT_DIR / "total.csv", TOTAL_FIELDS, rows_total)

    # Stage 2: Base quality filtering (NO artificial length target!)
    eligible: list[dict] = []
    excl_reasons: Counter[str] = Counter()
    for r in rows_total:
        reason = check_eligibility(r)
        if reason is None:
            eligible.append(r)
        else:
            excl_reasons[reason] += 1

    print(f"  [filter] total={len(rows_total)} -> eligible={len(eligible)}, excluded={len(rows_total) - len(eligible)}")
    print(f"  [excluded breakdown] {dict(excl_reasons)}")
    print(f"  [eligible wc] {summarize_wc(eligible)}")

    # Stage 3: Stratified random sampling by (split, domain) with fixed seed=42
    by_stratum: dict[tuple[str, str], list[dict]] = {}
    for r in eligible:
        by_stratum.setdefault((r["split"], r["domain"]), []).append(r)

    strata_sizes = {k: len(v) for k, v in sorted(by_stratum.items())}
    quotas = compute_stratum_quotas(strata_sizes, TARGET_N)

    rng = random.Random(RANDOM_SEED)
    filtered_rows: list[dict] = []
    for k in sorted(by_stratum.keys()):
        pool = list(by_stratum[k])
        rng.shuffle(pool)
        filtered_rows.extend(pool[: quotas[k]])

    # Deterministic display order by ID
    filtered_rows.sort(key=lambda r: r["id"])
    write_csv(OUT_DIR / "filtered.csv", FILTERED_FIELDS, filtered_rows)

    print(f"  [strata pool]    {strata_sizes}")
    print(f"  [strata sampled] {quotas}")
    print(f"  [filtered wc]    {summarize_wc(filtered_rows)}")


if __name__ == "__main__":
    main()
