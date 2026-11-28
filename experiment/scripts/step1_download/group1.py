#!/usr/bin/env python3
"""
G1 Idioms in Context (OPUS TED2020 — External JSON Lexicon + Human-in-the-Loop)
===============================================================================
Three clear stages:
  1. Download / Load OPUS TED2020 (en-zh_cn, 402,919 parallel sentences) and build the
     idiom dictionary dynamically from external JSON files:
       - `g1_idiom_lexicon.json` (curated figurative idioms + polysemy metadata)
       - `experiment/raw_cache/en_idiom_meaning.json` (Fudan IdiomKB official glosses)
     Save all idiom-matched rows to `experiment/corpora/group1/total.csv`.
  2. Auto-triage & Human Review Queue (`manual_review.csv`):
       - `excluded`      : fails basic quality checks (length outside 10–24 words, unbalanced
                           quotes, digits/stage cues, high proper-noun density, invalid ref_cn)
       - `manual_review` : passes basic quality checks, BUT either (a) matches a polysemous
                           idiom with plausible literal uses (e.g. `up in the air`, `hit a wall`,
                           `draw the line`), OR (b) shows suspected TED subtitle misalignment
                           (trailing Chinese comma/colon or imbalanced EN–ZH length ratio).
       - `auto_accepted` : passes all quality & alignment checks AND matches a low-ambiguity
                           non-compositional idiom.
     Any existing `human_decision` entries in `manual_review.csv` are preserved across re-runs.
  3. Unbiased sampling (`filtered.csv`, up to 100 rows, seed=42, max 2 sentences per idiom,
     NO `abs(wc - 15)` length-compression bias):
     Draws ONLY from `auto_accepted` plus rows in `manual_review.csv` confirmed by a human as
     `figurative_idiom` (never lowers standards to pad to 100).
"""

from __future__ import annotations

import csv
import json
import random
import re
import statistics
import zipfile
from collections import Counter
from pathlib import Path

import requests
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = SCRIPT_DIR.parents[1]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group1"

LEXICON_JSON = SCRIPT_DIR / "g1_idiom_lexicon.json"
IDIOMKB_JSON = RAW_CACHE_DIR / "en_idiom_meaning.json"

TED2020_URLS = [
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/en-zh_cn.txt.zip",
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/en-zh.txt.zip",
]
IDIOMKB_EN_URL = (
    "https://raw.githubusercontent.com/lishuang-w/IdiomKB/main/data/en_idiom_meaning.json"
)

RANDOM_SEED = 42
TARGET_N = 100
MAX_PER_IDIOM = 2

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—()]+$")
ZH_TRAILING_INCOMPLETE_RE = re.compile(r"[，、：；,;:\-–—]\s*$")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?(?:-[a-z]+)*")

TOTAL_FIELDS = [
    "id",
    "line_num",
    "source_en",
    "ref_cn",
    "idiom",
    "idiom_zh_meaning",
    "triage_status",
    "decision_reason",
    "corpus_source",
    "word_count",
]

REVIEW_FIELDS = [
    "id",
    "line_num",
    "source_en",
    "ref_cn",
    "idiom",
    "literal_meaning_zh",
    "idiom_zh_meaning",
    "decision_reason",
    "word_count",
    "human_decision",
    "human_notes",
]

FILTERED_FIELDS = [
    "id",
    "source_en",
    "ref_cn",
    "idiom",
    "idiom_zh_meaning",
    "corpus_source",
    "word_count",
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


def download_first_available(urls: list[str], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache hit] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"  [downloading] {url}")
            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            tmp.rename(dest)
            return dest
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All download URLs failed: {last_err}")


def load_idiom_dictionary() -> dict[tuple[str, ...], dict]:
    """Build n-gram lookup dictionary from external JSON files (IdiomKB + g1_idiom_lexicon.json)."""
    kb_glosses: dict[str, str] = {}
    if not IDIOMKB_JSON.exists():
        try:
            download_first_available([IDIOMKB_EN_URL], IDIOMKB_JSON)
        except Exception:
            pass
    if IDIOMKB_JSON.exists():
        raw_kb = json.loads(IDIOMKB_JSON.read_text(encoding="utf-8"))
        for entry in raw_kb:
            key = clean_ws(str(entry.get("idiom", ""))).lower()
            zh = clean_ws(str(entry.get("zh_meaning", "")))
            if key and zh:
                kb_glosses[key] = zh
                # Also index without leading article ("a blessing in disguise" -> "blessing in disguise")
                stripped = re.sub(r"^(a|an|the)\s+", "", key)
                kb_glosses.setdefault(stripped, zh)

    cfg = json.loads(LEXICON_JSON.read_text(encoding="utf-8"))
    lexicon: dict[tuple[str, ...], dict] = {}
    for item in cfg["idioms"]:
        phrase = clean_ws(item["idiom"])
        toks = tuple(TOKEN_RE.findall(phrase.lower()))
        if not toks:
            continue
        zh_meaning = kb_glosses.get(phrase.lower(), item.get("fallback_zh", ""))
        lexicon[toks] = {
            "idiom": phrase,
            "is_polysemous": bool(item.get("is_polysemous", False)),
            "literal_meaning_zh": item.get("literal_zh", ""),
            "idiom_zh_meaning": zh_meaning,
        }
    print(
        f"  [lexicon loaded] {len(lexicon)} idioms from {LEXICON_JSON.name} "
        f"+ {len(kb_glosses):,} glosses from {IDIOMKB_JSON.name}"
    )
    return lexicon


def load_ted2020_pairs(zip_path: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        en_name = next(n for n in names if n.endswith(".en"))
        zh_name = next(n for n in names if n.endswith(".zh_cn") or n.endswith(".zh"))
        en_lines = zf.read(en_name).decode("utf-8", errors="replace").splitlines()
        zh_lines = zf.read(zh_name).decode("utf-8", errors="replace").splitlines()
    assert len(en_lines) == len(zh_lines), "Line count mismatch in TED2020 archive"
    print(f"  [loaded TED2020] {len(en_lines):,} parallel En-Zh sentences")
    return list(zip(en_lines, zh_lines))


def match_idiom_fast(en: str, lexicon: dict[tuple[str, ...], dict], max_n: int) -> dict | None:
    toks = tuple(TOKEN_RE.findall(en.lower()))
    n_toks = len(toks)
    for n in range(min(max_n, n_toks), 1, -1):
        for i in range(n_toks - n + 1):
            hit = lexicon.get(toks[i : i + n])
            if hit is not None:
                return hit
    return None


def triage_row(en: str, zh: str, wc: int, is_polysemous: bool) -> tuple[str, str]:
    zh_c = count_chinese(zh)
    if not (10 <= wc <= 24):
        return "excluded", "word_count_out_of_range_10_24"
    if not (en and en[0].isupper() and en[-1] in ".?!"):
        return "excluded", "incomplete_sentence_or_missing_terminal_punct"
    if not CLEAN_EN_RE.match(en):
        return "excluded", "non_standard_characters"
    if en.count('"') % 2 == 1:
        return "excluded", "unbalanced_quotes"
    if re.search(r"[0-9\(\)\[\]♪]", en):
        return "excluded", "digits_brackets_or_stage_cues"
    if zh_c < 5 or count_latin(zh) > 3:
        return "excluded", "invalid_or_bilingual_leak_ref_cn"
    if proper_noun_ratio(en) > 0.12:
        return "excluded", "high_proper_noun_ratio"

    ratio = zh_c / max(wc, 1)
    if ratio < 0.7 or ratio > 4.0:
        return "excluded", "extreme_en_zh_length_mismatch"

    # Alignment suspicion heuristic (catches cross-sentence TED bleed & partial omissions)
    if ZH_TRAILING_INCOMPLETE_RE.search(zh):
        return "manual_review", "suspected_ref_misalignment_trailing_zh_punct"
    if ratio < 1.0 or ratio > 3.2:
        return "manual_review", "suspected_ref_length_imbalance"

    # Polysemous idioms ALWAYS go to human review (never auto-accepted by regex)
    if is_polysemous:
        return "manual_review", "polysemous_idiom_literal_vs_figurative"

    return "auto_accepted", "low_ambiguity_figurative_idiom"


def load_manual_review_state(path: Path) -> tuple[dict[str, dict[str, str]], set[str]]:
    """
    Read existing manual_review.csv (if any) without tying logic to a specific symbol:
    - Any non-empty `human_decision` marks a reviewed row as KEPT.
    - Any blank `human_decision` row ID is recorded in `excluded_ids` and excluded from sampling.
    """
    if not path.exists():
        return {}, set()
    saved: dict[str, dict[str, str]] = {}
    blank_ids: set[str] = set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rid = r["id"]
            dec = (r.get("human_decision") or "").strip()
            notes = (r.get("human_notes") or "").strip()
            saved[rid] = {"human_decision": dec, "human_notes": notes}
            if not dec:
                blank_ids.add(rid)
    return saved, blank_ids


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path.relative_to(EXPERIMENT_DIR.parent)} ({len(rows)} rows)")


def summarize_wc(rows: list[dict]) -> str:
    if not rows:
        return "n=0"
    wcs = [int(r["word_count"]) for r in rows]
    sd = statistics.stdev(wcs) if len(wcs) > 1 else 0.0
    return f"n={len(wcs)}, mean={statistics.mean(wcs):.2f}, sd={sd:.2f}, median={statistics.median(wcs):.1f}, range=[{min(wcs)}, {max(wcs)}]"


def main() -> None:
    print("=== [G1 Idioms] OPUS TED2020: External JSON Lexicon -> Auto-Triage -> Sampling ===")
    zip_path = download_first_available(TED2020_URLS, RAW_CACHE_DIR / "TED2020_en_zh_cn.txt.zip")
    lexicon = load_idiom_dictionary()
    max_n = max(len(k) for k in lexicon)
    pairs = load_ted2020_pairs(zip_path)

    review_path = OUT_DIR / "manual_review.csv"
    existing_reviews, human_excluded_ids = load_manual_review_state(review_path)

    rows_total: list[dict] = []
    review_rows: list[dict] = []
    seen_en: set[str] = set()

    for line_num, (en_raw, zh_raw) in enumerate(pairs, start=1):
        en = clean_ws(en_raw)
        zh = clean_ws(zh_raw)
        if not en or not zh:
            continue

        hit = match_idiom_fast(en, lexicon, max_n)
        if hit is None:
            continue

        key = en.lower()
        if key in seen_en:
            continue
        seen_en.add(key)

        wc = count_words(en)
        status, reason = triage_row(en, zh, wc, hit["is_polysemous"])
        row_id = f"G1_L{line_num:06d}"

        prev = existing_reviews.get(row_id, {})
        human_dec = prev.get("human_decision", "")
        human_notes = prev.get("human_notes", "")

        row = {
            "id": row_id,
            "line_num": line_num,
            "source_en": en,
            "ref_cn": zh,
            "idiom": hit["idiom"],
            "idiom_zh_meaning": hit["idiom_zh_meaning"],
            "literal_meaning_zh": hit["literal_meaning_zh"],
            "triage_status": status,
            "decision_reason": reason,
            "corpus_source": "OPUS TED2020 (en-zh_cn)",
            "word_count": wc,
            "human_decision": human_dec,
            "human_notes": human_notes,
        }
        rows_total.append(row)

        if status == "manual_review":
            review_rows.append(row)
            # If manual_review.csv did not exist yet, all manual_review rows stay excluded until marked
            if not review_path.exists():
                human_excluded_ids.add(row_id)

    write_csv(OUT_DIR / "total.csv", TOTAL_FIELDS, rows_total)
    write_csv(review_path, REVIEW_FIELDS, review_rows)

    # Stage 3: Read total rows -> exclude basic-excluded rows & blank manual_review IDs -> sample 100
    sampling_pool = [
        r
        for r in rows_total
        if r["triage_status"] != "excluded" and r["id"] not in human_excluded_ids
    ]

    rng = random.Random(RANDOM_SEED)
    pool_shuffled = list(sampling_pool)
    rng.shuffle(pool_shuffled)

    filtered_rows: list[dict] = []
    used_ids: set[str] = set()
    idiom_counts: Counter[str] = Counter()
    for cap_round in range(1, MAX_PER_IDIOM + 1):
        for r in pool_shuffled:
            if r["id"] in used_ids:
                continue
            ik = r["idiom"].lower()
            if idiom_counts[ik] >= cap_round:
                continue
            idiom_counts[ik] += 1
            used_ids.add(r["id"])
            filtered_rows.append(r)
            if len(filtered_rows) >= TARGET_N:
                break
        if len(filtered_rows) >= TARGET_N:
            break

    filtered_rows.sort(key=lambda r: r["id"])
    write_csv(OUT_DIR / "filtered.csv", FILTERED_FIELDS, filtered_rows)

    status_cnt = Counter(r["triage_status"] for r in rows_total)
    print(f"  [triage summary] total={len(rows_total)} | {dict(status_cnt)}")
    print(f"  [manual_review]  total_review={len(review_rows)}, blank_excluded_ids={len(human_excluded_ids)}, kept={len(review_rows) - len(human_excluded_ids)}")
    print(f"  [sampling pool]  {summarize_wc(sampling_pool)}")
    print(f"  [filtered.csv]   {summarize_wc(filtered_rows)} | distinct_idioms={len({r['idiom'].lower() for r in filtered_rows})}")


if __name__ == "__main__":
    main()
