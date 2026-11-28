# Step 3 Data Quality Audit Report (Aggregated from G0–G4)

- **Generated at**: `2026-11-28T13:09:12`
- **Source**: Aggregated directly from per-group `audit.json` files (zero metric recomputation).
- **Policy**: Zero rows were silently dropped; raw files in `./experiment/results/` were never modified.

## 1. Main Experimental Groups (G0–G4)

| Group | File | Rows | Duplicate IDs | Empty Critical Cells | Non-ZH Output | `ref_cn` CJK-Space Rows | `ref_cn` Traditional-Char Rows |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| G0 | `control_translated.csv` | 100 | 0 | 0 | 0 | 0 | 0 |
| G1 | `group1_translated.csv` | 100 | 0 | 0 | 0 | 41 | 2 |
| G2 | `group2_translated.csv` | 100 | 0 | 0 | 0 | 54 | 0 |
| G3 | `group3_translated.csv` | 100 | 0 | 0 | 0 | 64 | 1 |
| G4 | `group4_translated.csv` | 100 | 0 | 0 | 0 | N/A | N/A |

## 2. Normalization & Supplemental Files Disclosure

- **In-memory CJK whitespace normalization for `chrF++`**: Strips whitespace strictly between adjacent Chinese characters `(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff]) -> ''` in memory before `chrF++` scoring to remove TED2020/OpenSubtitles subtitle line-break spaces without altering raw CSV files. `bert-base-chinese` natively ignores Chinese whitespace.
- **G1** Traditional-character `ref_cn` IDs (2): `G1_0043, G1_0409` (kept intact, not silently dropped).
- **G3** Traditional-character `ref_cn` IDs (1): `G3_OS_0506` (kept intact, not silently dropped).
- **G4 (Paired Check)**: `source_en == source_en_clean`: **0**; byte-identical `google_zh == google_clean_zh`: **12 / 100**.
- **Supplemental file excluded from Part A/B & 100-row human sample**: `group3_mtnt_translated.csv` (60 rows, monolingual Reddit EN source from MTNT without `ref_cn`; preserved in `results/` for optional qualitative examples).
