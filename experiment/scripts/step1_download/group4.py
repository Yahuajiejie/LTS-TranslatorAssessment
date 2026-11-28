#!/usr/bin/env python3
"""
G4 Noisy English-Learner Sentences (JFLEG — v2 Auditable Pipeline)
==================================================================
- Official Source : jhu-clsp/jfleg (validation 755 + test 748 = 1,503 noisy/clean pairs)
- Preservation    : NEVER overwrites or deletes existing `./experiment/corpora/group4/{total,filtered}.csv`.
- v2 Outputs      : `./experiment/corpora/group4/v2/`
    - candidates_all.csv : All 1,503 JFLEG pairs with triage_status & decision_reason
    - auto_accepted.csv  : Unbiased stratified random sample (seed=42) of local-error pairs
    - manual_review.csv  : Pairs with substantial rewrites (token similarity 0.55-0.72) needing
                           human confirmation that meaning was preserved
    - excluded.csv       : Ineligible pairs with explicit exclusion_reason
    - audit_summary.json : Before-vs-after counts & word-count distribution comparison
- Key Fix vs. v1  : Removed `abs(wc - 16)` and multi-tag ranking bias; added token-similarity
                    guard so heavy meaning-changing rewrites go to `manual_review`.
"""

from __future__ import annotations

import csv
import difflib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from datasets import load_dataset

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group4"
V2_DIR = OUT_DIR / "v2"

RANDOM_SEED = 42
TARGET_AUTO_N = 100

BASE_FIELDS = [
    "id",
    "source_en",
    "source_en_clean",
    "error_types",
    "edit_count",
    "token_similarity",
    "corpus_source",
    "word_count",
    "all_corrections_en",
    "triage_status",
    "decision_reason",
]
REVIEW_FIELDS = BASE_FIELDS + ["human_label", "human_notes"]


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def detokenize_jfleg(text: str) -> str:
    """Repair PTB-style split punctuation and contractions (e.g. 'is n\'t' -> 'isn\'t')."""
    s = clean_ws(text)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\b(ca|wo|sha)\s+n't\b", lambda m: m.group(1) + "n't", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+(n't|'s|'m|'ve|'re|'ll|'d)\b", r"\1", s, flags=re.IGNORECASE)
    return s


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text))


def proper_noun_ratio(text: str) -> float:
    tokens = re.findall(r"[A-Za-z]+", text)
    if len(tokens) <= 1:
        return 0.0
    mid_caps = sum(1 for tok in tokens[1:] if tok[0].isupper() and tok != "I")
    return mid_caps / (len(tokens) - 1)


def analyze_edits(src: str, clean: str) -> tuple[int, str, float]:
    src_toks = re.findall(r"[A-Za-z']+|[0-9]+", src.lower())
    cln_toks = re.findall(r"[A-Za-z']+|[0-9]+", clean.lower())
    sm = difflib.SequenceMatcher(None, src_toks, cln_toks)
    token_sim = round(sm.ratio(), 4)
    edits = 0
    tags: set[str] = set()
    articles_preps = {"a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from"}

    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        edits += max(i2 - i1, j2 - j1)
        s_seg = src_toks[i1:i2]
        c_seg = cln_toks[j1:j2]
        if op == "replace" and len(s_seg) == 1 and len(c_seg) == 1:
            sim = difflib.SequenceMatcher(None, s_seg[0], c_seg[0]).ratio()
            if s_seg[0] in articles_preps or c_seg[0] in articles_preps:
                tags.add("article_or_preposition")
            elif sim >= 0.72:
                if s_seg[0].rstrip("s") == c_seg[0].rstrip("s") or s_seg[0][:4] == c_seg[0][:4]:
                    tags.add("spelling_or_inflection")
                else:
                    tags.add("spelling_typo")
            else:
                tags.add("lexical_or_grammar_error")
        elif op in ("insert", "delete"):
            if set(s_seg + c_seg) & articles_preps:
                tags.add("missing_or_extra_article_prep")
            else:
                tags.add("missing_or_extra_word")
        else:
            tags.add("syntax_or_word_order")

    return edits, "; ".join(sorted(tags)) if tags else "minor_edit", token_sim


def word_count_stats(rows: list[dict]) -> dict:
    wcs = [int(r["word_count"]) for r in rows]
    if not wcs:
        return {"n": 0}
    return {
        "n": len(wcs),
        "mean": round(statistics.mean(wcs), 2),
        "sd": round(statistics.stdev(wcs), 2) if len(wcs) > 1 else 0.0,
        "median": round(statistics.median(wcs), 1),
        "min": min(wcs),
        "max": max(wcs),
    }


def load_existing_human_annotations(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    saved: dict[str, dict[str, str]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if any((row.get(k) or "").strip() for k in ("human_label", "human_notes")):
                saved[row["id"]] = {
                    "human_label": row.get("human_label", ""),
                    "human_notes": row.get("human_notes", ""),
                }
    return saved


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path.relative_to(EXPERIMENT_DIR.parent)} ({len(rows)} rows)")


def load_jfleg_rows() -> list[dict]:
    """Load from existing total.csv if offline/cached, else Hugging Face jhu-clsp/jfleg."""
    total_csv = OUT_DIR / "total.csv"
    if total_csv.exists():
        print(f"  [local cache hit] {total_csv.relative_to(EXPERIMENT_DIR.parent)}")
        rows: list[dict] = []
        with open(total_csv, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                edits, err_types, token_sim = analyze_edits(r["source_en"], r["source_en_clean"])
                rows.append(
                    {
                        "id": r["id"],
                        "source_en": r["source_en"],
                        "source_en_clean": r["source_en_clean"],
                        "error_types": err_types,
                        "edit_count": edits,
                        "token_similarity": token_sim,
                        "corpus_source": r["corpus_source"],
                        "word_count": int(r["word_count"]),
                        "all_corrections_en": r["all_corrections_en"],
                    }
                )
        return rows

    ds = load_dataset("jhu-clsp/jfleg")
    rows = []
    for split in ("validation", "test"):
        for idx, item in enumerate(ds[split], start=1):
            src = detokenize_jfleg(item["sentence"])
            corrections = [detokenize_jfleg(c) for c in item["corrections"] if clean_ws(c)]
            clean_primary = corrections[0] if corrections else ""
            edits, err_types, token_sim = analyze_edits(src, clean_primary)
            rows.append(
                {
                    "id": f"G4_{split}_{idx:04d}",
                    "source_en": src,
                    "source_en_clean": clean_primary,
                    "error_types": err_types,
                    "edit_count": edits,
                    "token_similarity": token_sim,
                    "corpus_source": f"JFLEG ({split})",
                    "word_count": count_words(src),
                    "all_corrections_en": " || ".join(corrections[:4]),
                }
            )
    return rows


def triage_g4_row(r: dict) -> tuple[str, str]:
    src = r["source_en"]
    clean = r["source_en_clean"]
    wc = r["word_count"]
    edits = r["edit_count"]
    sim = r["token_similarity"]

    if not src or not clean:
        return "excluded", "empty_source_or_clean"
    if src.lower() == clean.lower():
        return "excluded", "identical_to_clean_no_error"
    if not (10 <= wc <= 24):
        return "excluded", "word_count_out_of_range_10_24"
    if edits < 2:
        return "excluded", "too_few_edits_lt_2"
    if edits > 5:
        return "excluded", "too_many_edits_gt_5"
    if proper_noun_ratio(clean) > 0.12:
        return "excluded", "high_proper_noun_density"
    if re.search(r'[0-9"“”\(\)\[\]]', src):
        return "excluded", "contains_digits_or_quotes_brackets"
    if sim < 0.55:
        return "excluded", "excessive_rewrite_low_similarity"
    if sim < 0.72:
        return "manual_review", "substantial_rewrite_check_meaning_preservation"
    return "eligible_auto", "local_authentic_learner_errors"


def main() -> None:
    print("=== [G4 Noisy v2] JFLEG — Unbiased Stratified Sampling & Rewrite Guard ===")
    all_rows = load_jfleg_rows()

    for r in all_rows:
        status, reason = triage_g4_row(r)
        r["triage_status"] = status
        r["decision_reason"] = reason

    rng = random.Random(RANDOM_SEED)
    by_split: dict[str, list[dict]] = {"JFLEG (validation)": [], "JFLEG (test)": []}
    for r in all_rows:
        if r["triage_status"] == "eligible_auto":
            by_split[r["corpus_source"]].append(r)

    auto_accepted: list[dict] = []
    half = TARGET_AUTO_N // 2
    for split_name in ("JFLEG (validation)", "JFLEG (test)"):
        pool = list(by_split[split_name])
        rng.shuffle(pool)
        chosen = pool[:half]
        chosen_ids = {r["id"] for r in chosen}
        for r in pool:
            if r["id"] in chosen_ids:
                r["triage_status"] = "auto_accepted"
                auto_accepted.append(r)
            else:
                r["triage_status"] = "eligible_not_sampled"
                r["decision_reason"] = "eligible_reserve_pool"

    review_path = V2_DIR / "manual_review.csv"
    prev_ann = load_existing_human_annotations(review_path)
    manual_review: list[dict] = []
    excluded: list[dict] = []
    for r in all_rows:
        if r["triage_status"] == "manual_review":
            ann = prev_ann.get(r["id"], {})
            r["human_label"] = ann.get("human_label", "")
            r["human_notes"] = ann.get("human_notes", "")
            manual_review.append(r)
        elif r["triage_status"] == "excluded":
            excluded.append(r)

    write_csv(V2_DIR / "candidates_all.csv", BASE_FIELDS, all_rows)
    write_csv(V2_DIR / "auto_accepted.csv", BASE_FIELDS, auto_accepted)
    write_csv(review_path, REVIEW_FIELDS, manual_review)
    write_csv(V2_DIR / "excluded.csv", BASE_FIELDS, excluded)

    v1_path = OUT_DIR / "filtered.csv"
    v1_rows = list(csv.DictReader(open(v1_path, encoding="utf-8-sig"))) if v1_path.exists() else []
    summary = {
        "group": "G4",
        "random_seed": RANDOM_SEED,
        "v1_filtered_stats": word_count_stats(v1_rows),
        "v2_total_candidates": len(all_rows),
        "v2_eligible_pool": sum(len(v) for v in by_split.values()),
        "v2_auto_accepted_stats": word_count_stats(auto_accepted),
        "v2_manual_review_count": len(manual_review),
        "v2_excluded_count": len(excluded),
        "v2_auto_sources": dict(Counter(r["corpus_source"] for r in auto_accepted)),
        "exclusion_reasons": dict(Counter(r["decision_reason"] for r in excluded)),
        "manual_review_reasons": dict(Counter(r["decision_reason"] for r in manual_review)),
    }
    (V2_DIR / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  [summary] total={len(all_rows)}, eligible={summary['v2_eligible_pool']}, auto_accepted={len(auto_accepted)}, manual_review={len(manual_review)}, excluded={len(excluded)}")
    print(f"  [wc comparison] v1={summary['v1_filtered_stats']} -> v2={summary['v2_auto_accepted_stats']}")


if __name__ == "__main__":
    main()
