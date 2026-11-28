"""Single-group data quality inspection helpers (read-only, zero silent dropping)."""

from __future__ import annotations

import re
from typing import Any

CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")
# Strictly Traditional Chinese characters (plus variant 麽/麼); excludes simplified/shared chars like 呢/哪
TRAD_CHARS = set(
    "這們會說來時國學為個對裡點後開關還進過從發動實際頭經樣當種應處問體題現讓給麼麽"
    "沒車東書買賣聽見話語讀寫誰邊裏萬兩嚴喪臨麗舉義樂習鄉亂產親億僅價優兒黨蘭興養獸"
    "內軍農淨準幾鳳憑擊劉創刪劑剝劇勸辦務勵勁勞勢勳匯區醫華協單衛卻廠廳歷厲壓厭廁廂"
    "廈廚縣參雙變敘疊葉號嘆啟嗆嗚喚驕倣"
)


def audit_reference_group(group_key: str, filename: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    """Audit a G0-G3 reference-based group CSV."""
    ids = [r["id"] for r in rows]
    dup_ids = len(ids) - len(set(ids))
    critical_cols = ["id", "source_en", "ref_cn", "google_zh"]
    empty_cells = sum(1 for r in rows for c in critical_cols if not str(r.get(c, "")).strip())
    non_zh = sum(1 for r in rows if not re.search(r"[\u4e00-\u9fff]", r.get("google_zh", "")))
    space_ids = [r["id"] for r in rows if CJK_SPACE_RE.search(r.get("ref_cn", ""))]
    trad_ids = [
        r["id"]
        for r in rows
        if sum(1 for ch in r.get("ref_cn", "") if ch in TRAD_CHARS) >= 1
    ]
    return {
        "group": group_key,
        "file": filename,
        "evaluation_type": "reference_based (Part A)",
        "rows": len(rows),
        "duplicate_ids": dup_ids,
        "empty_critical_cells": empty_cells,
        "non_zh_outputs": non_zh,
        "ref_cn_cjk_space_count": len(space_ids),
        "ref_cn_traditional_char_count": len(trad_ids),
        "ref_cn_traditional_char_ids": trad_ids,
    }


def audit_paired_noise_group(group_key: str, filename: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    """Audit G4 paired noisy-vs-clean consistency CSV."""
    ids = [r["id"] for r in rows]
    dup_ids = len(ids) - len(set(ids))
    critical_cols = ["id", "source_en", "source_en_clean", "google_zh", "google_clean_zh"]
    empty_cells = sum(1 for r in rows for c in critical_cols if not str(r.get(c, "")).strip())
    non_zh_noisy = sum(1 for r in rows if not re.search(r"[\u4e00-\u9fff]", r.get("google_zh", "")))
    non_zh_clean = sum(1 for r in rows if not re.search(r"[\u4e00-\u9fff]", r.get("google_clean_zh", "")))
    identical_en = sum(
        1
        for r in rows
        if r["source_en"].strip().lower() == r["source_en_clean"].strip().lower()
    )
    identical_zh = sum(
        1 for r in rows if r["google_zh"].strip() == r["google_clean_zh"].strip()
    )
    return {
        "group": group_key,
        "file": filename,
        "evaluation_type": "paired_noise_consistency_and_qe (Part B)",
        "rows": len(rows),
        "duplicate_ids": dup_ids,
        "empty_critical_cells": empty_cells,
        "non_zh_outputs": non_zh_noisy + non_zh_clean,
        "identical_en_pairs": identical_en,
        "exact_identical_zh_outputs": identical_zh,
    }
