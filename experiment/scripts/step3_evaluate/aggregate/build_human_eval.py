#!/usr/bin/env python3
"""
Stratified 100-Sentence 3-Rater, 3-Dimension Human Evaluation Workbook Builder
==============================================================================
Samples 20 sentences per group (G0-G4 = 100 sentences, fixed random_seed=42)
from `./experiment/results/` (read-only) and saves a formatted multi-sheet workbook
to `./experiment/quality/aggregate/human_eval_100_3raters.xlsx`.

Three independent 1-5 evaluation dimensions per rater (R1, R2, R3):
  1. Adequacy                  (语义忠实度)
  2. Fluency                   (中文自然流畅度)
  3. Pragmatic Appropriateness (语气、语域、言语行为与交际意图保留度)
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

STEP3_DIR = Path(__file__).resolve().parents[1]
if str(STEP3_DIR) not in sys.path:
    sys.path.insert(0, str(STEP3_DIR))

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from common.io_utils import EXPERIMENT_DIR, QUALITY_DIR, RESULTS_DIR, load_config, read_csv_rows

OUT_XLSX = QUALITY_DIR / "aggregate" / "human_eval_100_3raters.xlsx"


def main() -> None:
    cfg = load_config()
    seed = int(cfg["random_seed"])
    n_per_group = int(cfg["human_sample_per_group"])
    rng = random.Random(seed)

    print(f"=== [Human Eval Builder] Stratified {n_per_group}/group x 3 Dimensions x 3 Raters (seed={seed}) ===")
    sampled_rows: list[dict[str, str]] = []
    for gkey in ["G0", "G1", "G2", "G3", "G4"]:
        gmeta = cfg["groups"][gkey]
        _, rows = read_csv_rows(RESULTS_DIR / gmeta["file"])
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        chosen = [rows[i] for i in sorted(indices[:n_per_group])]
        for r in chosen:
            is_g4 = gkey == "G4"
            context_note = (
                r.get("idiom")
                or r.get("error_types")
                or r.get("domain")
                or r.get("corpus_source")
                or ""
            )
            sampled_rows.append(
                {
                    "sample_no": str(len(sampled_rows) + 1),
                    "group": gkey,
                    "id": r["id"],
                    "context_note": context_note,
                    "source_en": r["source_en"],
                    "ref_cn": "N/A (Evaluate directly against source_en + source_en_clean)"
                    if is_g4
                    else r["ref_cn"],
                    "source_en_clean_G4": r["source_en_clean"] if is_g4 else "N/A",
                    "google_zh": r["google_zh"],
                    "google_clean_zh_G4_ref": r["google_clean_zh"] if is_g4 else "N/A",
                }
            )

    wb = openpyxl.Workbook()
    font_title = Font(name="Calibri", size=13, bold=True, color="FFFFFF")
    font_hdr = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
    font_sub = Font(name="Calibri", size=10.5, bold=True, color="1F2937")
    font_body = Font(name="Calibri", size=10.5, color="111827")
    thin = Side(border_style="thin", color="D1D5DB")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    fill_navy = PatternFill("solid", fgColor="1E3A5F")
    fill_r1 = PatternFill("solid", fgColor="1D4ED8")
    fill_r2 = PatternFill("solid", fgColor="047857")
    fill_r3 = PatternFill("solid", fgColor="7C3AED")
    fill_r1_soft = PatternFill("solid", fgColor="EFF6FF")
    fill_r2_soft = PatternFill("solid", fgColor="ECFDF5")
    fill_r3_soft = PatternFill("solid", fgColor="F5F3FF")
    fill_g4_soft = PatternFill("solid", fgColor="FFFBEB")
    fill_gray = PatternFill("solid", fgColor="F3F4F6")

    # ---- Sheet 1: Scoring_Rubric ----
    ws_rubric = wb.active
    ws_rubric.title = "Scoring_Rubric"
    rubric_rows = [
        ["Human Translation Evaluation Protocol & 1–5 Three-Dimension Scoring Rubric (Google Translate, En → Zh)", "", "", ""],
        ["Sampling Design", f"Stratified random sample: {n_per_group} sentences per group (G0–G4) = 100 sentences total (random_seed={seed}).", "", ""],
        ["Independence Rule", "Three teammates (Rater 1, Rater 2, Rater 3) MUST score the same 100 sentences independently. Adequacy, Fluency, and Pragmatic Appropriateness MUST be scored independently and cannot substitute for one another.", "", ""],
        ["", "", "", ""],
        [
            "Score",
            "Adequacy (语义忠实度：是否准确传达原意)",
            "Fluency (流畅度：中文表达是否自然通顺)",
            "Pragmatic Appropriateness (语用得体度：语气、语域、言语行为与交际意图)",
        ],
        [
            "5",
            "完整准确地传达原意（含习语、非典型结构与隐含语义）",
            "非常自然，完全符合中文表达习惯",
            "完全保留原文的语气、语域（正式/口语）、情感色彩与交际意图",
        ],
        [
            "4",
            "基本准确，只有轻微偏差或极小信息误差",
            "比较自然，只有少量表达问题或轻微翻译腔",
            "基本符合原文语气与语域，仅有细微的风格或礼貌程度偏差",
        ],
        [
            "3",
            "保留主要意思，但存在明显遗漏、偏差或习语生硬直译",
            "基本通顺，但存在明显语序或措辞问题",
            "传达了字面意思，但语域明显偏移（如口语译得过于书面，或语气变淡）",
        ],
        [
            "2",
            "存在严重误译、关键信息丢失或语义扭曲",
            "表达生硬，语法或搭配问题明显",
            "语气、反讽、感叹或交际意图被明显曲解（如威胁/抱怨变成客套话）",
        ],
        [
            "1",
            "基本无法传达原文意思或完全答非所问",
            "难以理解，表达支离破碎/不通顺",
            "语用意图完全失效或产生相反的社交/语境效果",
        ],
        ["", "", "", ""],
        [
            "Special Guideline for G4 (JFLEG Noisy Input)",
            "G4 has no Chinese reference (`ref_cn = N/A`). Judge Adequacy & Pragmatic Appropriateness by comparing `google_zh` directly against `source_en`, consulting `source_en_clean_G4` to verify the learner's intended meaning. `google_clean_zh_G4_ref` is for qualitative reference only.",
            "",
            "",
        ],
        [
            "Error Type Taxonomy (Dropdown)",
            "None | Literal_Idiom | Syntax_Misparse | Pragmatic_Register | Noise_Failure | Omission_Addition | Lexical_Mistranslation | Disfluent_Style | Other",
            "",
            "",
        ],
        [
            "Exploratory Indicator",
            "Fluent but Inadequate Translation Rate = Count(Adequacy <= 2 AND Fluency >= 4) / Valid Rated Sentences. NOTE: Exploratory indicator defined for this study (NOT a standardized MT metric); always report numerator, denominator, and ratio together.",
            "",
            "",
        ],
    ]
    for r_idx, row_vals in enumerate(rubric_rows, start=1):
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws_rubric.cell(row=r_idx, column=c_idx, value=val)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            cell.border = border
            cell.font = font_body
        if r_idx == 1:
            ws_rubric.merge_cells("A1:D1")
            ws_rubric["A1"].fill = fill_navy
            ws_rubric["A1"].font = font_title
            ws_rubric.row_dimensions[1].height = 28
        elif r_idx in (2, 3, 12, 13, 14):
            ws_rubric.merge_cells(start_row=r_idx, start_column=2, end_row=r_idx, end_column=4)
            ws_rubric.cell(row=r_idx, column=1).font = font_sub
            ws_rubric.cell(row=r_idx, column=1).fill = fill_gray
            ws_rubric.row_dimensions[r_idx].height = 44 if r_idx >= 12 else 34
        elif r_idx == 5:
            for c_idx in range(1, 5):
                ws_rubric.cell(row=r_idx, column=c_idx).fill = fill_navy
                ws_rubric.cell(row=r_idx, column=c_idx).font = font_hdr
            ws_rubric.row_dimensions[r_idx].height = 28
        elif 6 <= r_idx <= 10:
            ws_rubric.cell(row=r_idx, column=1).alignment = Alignment(horizontal="center", vertical="center")
            ws_rubric.cell(row=r_idx, column=1).font = font_sub
            ws_rubric.row_dimensions[r_idx].height = 30
    ws_rubric.column_dimensions["A"].width = 26
    ws_rubric.column_dimensions["B"].width = 44
    ws_rubric.column_dimensions["C"].width = 42
    ws_rubric.column_dimensions["D"].width = 46

    # ---- Sheet 2: Evaluation_Sheet ----
    # Columns: A..I (1..9) item metadata; J..N (10..14) R1; O..S (15..19) R2; T..X (20..24) R3
    ws = wb.create_sheet(title="Evaluation_Sheet")
    headers = [
        "sample_no", "group", "id", "context_note", "source_en",
        "ref_cn", "source_en_clean_G4", "google_zh", "google_clean_zh_G4_ref",
        "R1_Adequacy", "R1_Fluency", "R1_Pragmatic", "R1_ErrorType", "R1_Comment",
        "R2_Adequacy", "R2_Fluency", "R2_Pragmatic", "R2_ErrorType", "R2_Comment",
        "R3_Adequacy", "R3_Fluency", "R3_Pragmatic", "R3_ErrorType", "R3_Comment",
    ]
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=c_idx, value=h)
        cell.font = font_hdr
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
        if c_idx <= 9:
            cell.fill = fill_navy
        elif c_idx <= 14:
            cell.fill = fill_r1
        elif c_idx <= 19:
            cell.fill = fill_r2
        else:
            cell.fill = fill_r3
    ws.row_dimensions[1].height = 28

    score_col_indices = {1, 2, 10, 11, 12, 15, 16, 17, 20, 21, 22}
    for r_idx, item in enumerate(sampled_rows, start=2):
        vals = [
            int(item["sample_no"]), item["group"], item["id"], item["context_note"],
            item["source_en"], item["ref_cn"], item["source_en_clean_G4"],
            item["google_zh"], item["google_clean_zh_G4_ref"],
            None, None, None, None, None,
            None, None, None, None, None,
            None, None, None, None, None,
        ]
        is_g4 = item["group"] == "G4"
        for c_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.font = font_body
            cell.border = border
            if c_idx in score_col_indices:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            if c_idx <= 9 and is_g4:
                cell.fill = fill_g4_soft
            elif 10 <= c_idx <= 14:
                cell.fill = fill_r1_soft
            elif 15 <= c_idx <= 19:
                cell.fill = fill_r2_soft
            elif 20 <= c_idx <= 24:
                cell.fill = fill_r3_soft
        ws.row_dimensions[r_idx].height = 42

    dv_score = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True)
    dv_score.error = "Score must be an integer between 1 and 5."
    dv_score.errorTitle = "Invalid Score"
    ws.add_data_validation(dv_score)
    for col_letter in ["J", "K", "L", "O", "P", "Q", "T", "U", "V"]:
        dv_score.add(f"{col_letter}2:{col_letter}101")

    dv_err = DataValidation(
        type="list",
        formula1='"None,Literal_Idiom,Syntax_Misparse,Pragmatic_Register,Noise_Failure,Omission_Addition,Lexical_Mistranslation,Disfluent_Style,Other"',
        allow_blank=True,
    )
    ws.add_data_validation(dv_err)
    for col_letter in ["M", "R", "W"]:
        dv_err.add(f"{col_letter}2:{col_letter}101")

    col_widths = {
        1: 10, 2: 8, 3: 18, 4: 22, 5: 42, 6: 36, 7: 38, 8: 36, 9: 36,
        10: 12, 11: 11, 12: 13, 13: 18, 14: 24,
        15: 12, 16: 11, 17: 13, 18: 18, 19: 24,
        20: 12, 21: 11, 22: 13, 23: 18, 24: 24,
    }
    for c_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(c_idx)].width = width
    ws.freeze_panes = "F2"

    # ---- Sheet 3: Auto_Summary ----
    ws_sum = wb.create_sheet(title="Auto_Summary")
    sum_headers = [
        "Group",
        "R1_Adeq", "R1_Flu", "R1_Prag",
        "R2_Adeq", "R2_Flu", "R2_Prag",
        "R3_Adeq", "R3_Flu", "R3_Prag",
        "Pooled_Adeq", "Pooled_Flu", "Pooled_Prag",
    ]
    for c_idx, h in enumerate(sum_headers, start=1):
        cell = ws_sum.cell(row=1, column=c_idx, value=h)
        cell.font = font_hdr
        cell.fill = fill_navy
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = border

    for idx, gkey in enumerate(["G0", "G1", "G2", "G3", "G4"], start=2):
        ws_sum.cell(row=idx, column=1, value=gkey).font = font_sub
        ws_sum.cell(row=idx, column=1).border = border
        formulas = [
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$J$2:$J$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$K$2:$K$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$L$2:$L$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$O$2:$O$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$P$2:$P$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$Q$2:$Q$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$T$2:$T$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$U$2:$U$101),"")',
            f'=IFERROR(AVERAGEIF(Evaluation_Sheet!$B$2:$B$101,"{gkey}",Evaluation_Sheet!$V$2:$V$101),"")',
            f'=IFERROR(AVERAGE(B{idx},E{idx},H{idx}),"")',
            f'=IFERROR(AVERAGE(C{idx},F{idx},I{idx}),"")',
            f'=IFERROR(AVERAGE(D{idx},G{idx},J{idx}),"")',
        ]
        for offset, formula in enumerate(formulas, start=2):
            c = ws_sum.cell(row=idx, column=offset, value=formula)
            c.number_format = "0.00"
            c.alignment = Alignment(horizontal="center")
            c.border = border

    ws_sum.cell(
        row=9, column=1,
        value="Exploratory Indicator: Fluent but Inadequate Translation Rate (Adequacy <= 2 AND Fluency >= 4; NOT standardized)",
    ).font = font_sub
    ws_sum.merge_cells("A9:G9")
    for c_idx, h in enumerate(["Rater", "Numerator (Adeq<=2 & Flu>=4)", "Denominator (Valid Rated)", "Rate (%)"], start=1):
        c = ws_sum.cell(row=10, column=c_idx, value=h)
        c.font = font_hdr
        c.fill = fill_navy
        c.border = border
        c.alignment = Alignment(horizontal="center")

    for offset, (rname, acol, fcol) in enumerate([("Rater 1", "J", "K"), ("Rater 2", "O", "P"), ("Rater 3", "T", "U")], start=11):
        ws_sum.cell(row=offset, column=1, value=rname).border = border
        ws_sum.cell(row=offset, column=2, value=f'=COUNTIFS(Evaluation_Sheet!${acol}$2:${acol}$101,"<=2",Evaluation_Sheet!${fcol}$2:${fcol}$101,">=4")').border = border
        ws_sum.cell(row=offset, column=3, value=f'=COUNTIFS(Evaluation_Sheet!${acol}$2:${acol}$101,">=1",Evaluation_Sheet!${fcol}$2:${fcol}$101,">=1")').border = border
        c_rate = ws_sum.cell(row=offset, column=4, value=f'=IF(C{offset}>0, B{offset}/C{offset}, "")')
        c_rate.number_format = "0.0%"
        c_rate.border = border

    ws_sum.cell(row=14, column=1, value="Pooled (All 3 Raters)").font = font_sub
    ws_sum.cell(row=14, column=1).border = border
    ws_sum.cell(row=14, column=2, value="=SUM(B11:B13)").border = border
    ws_sum.cell(row=14, column=3, value="=SUM(C11:C13)").border = border
    c_pr = ws_sum.cell(row=14, column=4, value='=IF(C14>0, B14/C14, "")')
    c_pr.number_format = "0.0%"
    c_pr.border = border

    for c_idx in range(1, 14):
        ws_sum.column_dimensions[get_column_letter(c_idx)].width = 16

    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)
    print(f"  [saved] {OUT_XLSX.relative_to(EXPERIMENT_DIR.parent)} (100 stratified rows, 3 dimensions x 3 raters)")


if __name__ == "__main__":
    main()
