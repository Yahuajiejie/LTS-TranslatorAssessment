#!/usr/bin/env python3
"""
G4 Noisy / Ungrammatical (英语学习者真实语法与拼写错误，含规范句最小对立对)
- Official Source : jhu-clsp/jfleg (validation 755 + test 748 = 1,503 rows)
- Note on schema  : JFLEG is natively a monolingual English GEC dataset (no Chinese column).
  Therefore we output its clean native columns WITHOUT a fake empty `ref_cn` column.
  After selecting the final 10 pairs, translate `source_en_clean` to create `ref_cn`.
- Output Dir      : ./experiment/corpora/group4/
- Native Columns  : id, source_en, source_en_clean, error_types, edit_count,
                    corpus_source, word_count, all_corrections_en
"""

from __future__ import annotations

import csv
import difflib
import re
from pathlib import Path

from datasets import load_dataset

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group4"

FIELDNAMES = [
    "id",
    "source_en",
    "source_en_clean",
    "error_types",
    "edit_count",
    "corpus_source",
    "word_count",
    "all_corrections_en",
]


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


def analyze_edits(src: str, clean: str) -> tuple[int, str]:
    src_toks = re.findall(r"[A-Za-z']+|[0-9]+", src.lower())
    cln_toks = re.findall(r"[A-Za-z']+|[0-9]+", clean.lower())
    sm = difflib.SequenceMatcher(None, src_toks, cln_toks)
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

    return edits, "; ".join(sorted(tags)) if tags else "minor_edit"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path} ({len(rows)} rows)")


def main() -> None:
    print("=== [G4 Noisy / Ungrammatical] jhu-clsp/jfleg ===")
    ds = load_dataset("jhu-clsp/jfleg")

    rows_total: list[dict] = []
    candidates: list[tuple[float, dict]] = []

    for split in ("validation", "test"):
        for idx, item in enumerate(ds[split], start=1):
            src = detokenize_jfleg(item["sentence"])
            corrections = [detokenize_jfleg(c) for c in item["corrections"] if clean_ws(c)]
            clean_primary = corrections[0] if corrections else ""
            edits, err_types = analyze_edits(src, clean_primary)
            wc = count_words(src)

            row = {
                "id": f"G4_{split}_{idx:04d}",
                "source_en": src,
                "source_en_clean": clean_primary,
                "error_types": err_types,
                "edit_count": edits,
                "corpus_source": f"JFLEG ({split})",
                "word_count": wc,
                "all_corrections_en": " || ".join(corrections[:4]),
            }
            rows_total.append(row)

            # Filter rules for clear, authentic, recoverable human errors:
            # 1. Word count 10-24
            # 2. Must differ from corrected version with 2-5 token edits (meaning still clear)
            # 3. Low proper-noun ratio, no digits/brackets/quotes
            # 4. Prioritize diverse multi-type errors (e.g., typo + grammar) near 16 words
            if not (10 <= wc <= 24):
                continue
            if src.lower() == clean_primary.lower():
                continue
            if not (2 <= edits <= 5):
                continue
            if proper_noun_ratio(clean_primary) > 0.12:
                continue
            if re.search(r'[0-9"“”\(\)\[\]]', src):
                continue
            score = -1.5 * err_types.count(";") + abs(edits - 3) * 0.8 + abs(wc - 16) * 0.25
            candidates.append((score, row))

    write_csv(OUT_DIR / "total.csv", rows_total)

    candidates.sort(key=lambda x: x[0])
    write_csv(OUT_DIR / "filtered.csv", [r for _, r in candidates[:100]])


if __name__ == "__main__":
    main()
