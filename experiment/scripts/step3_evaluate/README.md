# Step 3: Translation Evaluation (`step3_evaluate`)

按实验组别完全拆分的模块化评测流水线。每组拥有独立入口脚本与独立结果目录，支持逐组运行、逐组检查，最后由 `aggregate/aggregate.py` 纯下游汇总（绝不重算指标）。

## 1. 目录对应关系（代码与产出 1:1 镜像分离）

```text
./experiment/scripts/step3_evaluate/       ./experiment/quality/
├── common/                                ├── G0/  (sentence_scores.csv, summary.csv, lowest15_*, audit.json)
│   ├── io_utils.py                        ├── G1/  (同上，保留 idiom & idiom_zh_meaning)
│   ├── metrics.py                         ├── G2/  (同上，保留 syntax_type)
│   └── audit_utils.py                     ├── G3/  (同上，保留 slang_matched)
├── G0/evaluate.py                         ├── G4/  (consistency_scores.csv, summary.csv, lowest15_*, audit.json)
├── G1/evaluate.py                         └── aggregate/
├── G2/evaluate.py                             ├── data_quality_report.md
├── G3/evaluate.py                             ├── eval_config_snapshot.json
├── G4/evaluate.py                             ├── part_a_g0_g3_group_summary.csv
└── aggregate/                                 ├── part_a_g0_g3_all_sentence_scores.csv
    ├── aggregate.py                           ├── part_a_lowest15_chrf_global.csv
    ├── build_human_eval.py                    ├── part_a_lowest15_bertscore_global.csv
    └── analyze_human_eval.py                  ├── part_b_g4_summary.csv
                                               ├── human_eval_100_3raters.xlsx
                                               └── figures/ (fig1, fig1b, fig2)
```

## 2. 评测逻辑与概念边界

1. **G0–G3（Part A 参考译文匹配）**：以 `ref_cn` 为参考，独立计算 `chrF++`（`sacrebleu word_order=2`，内存去除字幕汉字间空格）与中文 `BERTScore-F1`（`bert-base-chinese`, `lang="zh"`, `rescale_with_baseline=False`）。两项指标独立报告，不混合成综合分，也不等同于人工 Adequacy/Fluency。
2. **G4（Part B 抗噪一致性）**：比较 Google 翻译对“病句”与“规范句”的两份输出（`google_zh` vs. `google_clean_zh`）。**仅衡量输出稳定性/一致性，不能证明翻译正确**，且不与 G0–G3 混排。
3. **人工评测与探索性指标**：`Adequacy`（1–5）与 `Fluency`（1–5）必须由三位组员独立评分；`Fluent but Inadequate Translation Rate = Count(Adequacy ≤ 2 且 Fluency ≥ 4) / 有效评分数` 为探索性指标，非标准化基准指标，必须同时报告分子、分母与比例。

## 3. 逐组运行与检查命令

### 第一步：逐组独立运行自动评测（可任意单跑某一组排查）
```bash
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/G0/evaluate.py
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/G1/evaluate.py
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/G2/evaluate.py
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/G3/evaluate.py
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/G4/evaluate.py
```

### 第二步：跨组汇总与出图（纯下游读取，不重算指标）
```bash
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/aggregate/aggregate.py
```

### 第三步：生成 100 句 3 人人工评测 Excel（`seed=42`，每组 20 句）
```bash
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/aggregate/build_human_eval.py
```

### 第四步：三人独立打分完成后，汇总人工统计并生成图 2
```bash
./experiment/.venv/bin/python ./experiment/scripts/step3_evaluate/aggregate/analyze_human_eval.py
```
