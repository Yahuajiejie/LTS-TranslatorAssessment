# Step 3: Translation Evaluation (Modular, Cross-Platform & RTX 5090 Ready)

## 1. Evaluation Design & Conceptual Boundaries

1. **Part A (G0–G3, 400 sentences, reference-based against `ref_cn`)**:
   - **`chrF++`** (`sacrebleu`, `word_order=2`, `β=2`): character & word n-gram overlap; deletes subtitle whitespace between adjacent Chinese characters in memory (raw CSVs never modified).
   - **`BERTScore-F1`** (`bert-base-chinese`, `lang="zh"`, `rescale_with_baseline=False`): contextual Chinese embedding similarity.
   - **`COMET-DA`** (`Unbabel/wmt22-comet-da`): neural MT evaluation taking `(source_en, google_zh, ref_cn)`.
   - All three metrics are reported **separately** (never combined into an unvalidated composite score) and are **distinct from human Adequacy/Fluency/Pragmatic ratings**.

2. **Part B (G4, 100 paired JFLEG sentences, strictly independent from G0–G3)**:
   - **Output Consistency** (`google_zh` vs. `google_clean_zh`): `chrF++` consistency, `BERTScore-F1` consistency, and exact-match rate. Measures **stability under noise ONLY** — does NOT prove translation correctness.
   - **Reference-Free QE** (`Unbabel/wmt22-cometkiwi-da`): evaluates both `google_zh` (erroneous input) and `google_clean_zh` (corrected input) against `source_en_clean` (writer's intended meaning) to estimate noise-induced quality drop (`delta = noisy - clean`).
   - G4 is **never** ranked alongside G0–G3.

3. **Four-Step Statistical Significance Analysis (G0–G3, per metric independently)**:
   - **Step 1**: Descriptive Statistics (`Mean`, `SD`, `SE`, `95% CI`, `Median`, `Q1`, `Q3`, `IQR`, `Min`, `Max`, Shapiro–Wilk normality)
   - **Step 2**: Welch's One-Way ANOVA (`F_welch`, `df1`, `df2`, `p`) + Brown–Forsythe Levene variance test & Kruskal–Wallis robustness check
   - **Step 3**: Games–Howell post-hoc pairwise comparisons (exact studentized range `p_adj` + ΔMean 95% CI)
   - **Step 4**: Effect sizes + 95% Bootstrap CIs (Omnibus Welch-adjusted $\omega^2$; Pairwise Hedges' $g$)
   - For G4 CometKiwi QE: paired $t$-test + Wilcoxon signed-rank + paired Hedges' $g_z$ with 95% CI.

4. **Human Evaluation (3 Raters × 3 Dimensions × 100 Stratified Sentences)**:
   - Stratified sample: 20 sentences/group (G0–G4, `random_seed=42`)
   - Three independent 1–5 dimensions: **Adequacy**, **Fluency**, and **Pragmatic Appropriateness**
   - Exploratory indicator: `Fluent but Inadequate Translation Rate = Count(Adequacy <= 2 & Fluency >= 4) / Valid Rated` (always reported with numerator, denominator, and ratio; explicitly labeled exploratory).

---

## 2. Directory Structure

```text
experiment/
├── results/                       # Read-only Step 2 Google Translate outputs
├── scripts/step3_evaluate/
│   ├── config.json                # All model names, hyperparameters & seed=42
│   ├── requirements_5090.txt      # Dependencies for RTX 5090 (Ubuntu / Windows)
│   ├── run_all.py                 # Cross-platform ONE-CLICK runner
│   ├── README.md
│   ├── common/
│   │   ├── io_utils.py            # CSV/JSON I/O & runtime environment snapshot
│   │   ├── audit_utils.py         # Read-only data quality checks
│   │   ├── metrics.py             # chrF++, Chinese BERTScore, COMET-DA, CometKiwi QE
│   │   └── stats_utils.py         # 4-step statistical analysis (Welch, Games-Howell, ω², Hedges' g)
│   ├── G0/evaluate.py             # Independent G0 scorer
│   ├── G1/evaluate.py             # Independent G1 scorer
│   ├── G2/evaluate.py             # Independent G2 scorer
│   ├── G3/evaluate.py             # Independent G3 scorer
│   ├── G4/evaluate.py             # Independent G4 consistency + CometKiwi QE scorer
│   └── aggregate/
│       ├── aggregate.py           # Cross-group summary, 4-step stats & figures (NO recomputation)
│       ├── build_human_eval.py    # Builds 3-dimension, 3-rater Excel workbook
│       └── analyze_human_eval.py  # Analyzes completed Excel workbook & plots Fig 2
└── quality/                       # Generated outputs (mirrored per group + aggregate)
    ├── G0..G3/                    # sentence_scores.csv, summary.csv, lowest15_*.csv, audit.json
    ├── G4/                        # consistency_scores.csv, summary.csv, lowest15_*.csv, audit.json
    └── aggregate/                 # Cross-group tables, stat_*.csv, statistical_report.md,
                                   # data_quality_report.md, human_eval_100_3raters.xlsx, figures/
```

---

## 3. Running on RTX 5090 (Ubuntu / Windows)

### Step A: Create Python 3.10 or 3.11 Environment & Install Dependencies

**Ubuntu (bash):**
```bash
cd /path/to/LTSPresentation
python3.11 -m venv .venv_5090
source .venv_5090/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r experiment/scripts/step3_evaluate/requirements_5090.txt
```

**Windows (PowerShell):**
```powershell
cd C:\path\to\LTSPresentation
py -3.11 -m venv .venv_5090
.\.venv_5090\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r experiment\scripts\step3_evaluate\requirements_5090.txt
```

### Step B: Authorize Gated Model `Unbabel/wmt22-cometkiwi-da` (Required for G4 QE)
- `Unbabel/wmt22-comet-da` (G0–G3) is **ungated** and downloads automatically.
- `Unbabel/wmt22-cometkiwi-da` (G4 QE) is a **gated** Hugging Face model:
  1. Log in to Hugging Face and click **"Agree and access repository"** at:
     `https://huggingface.co/Unbabel/wmt22-cometkiwi-da`
  2. Authenticate once in your terminal:
     ```bash
     huggingface-cli login
     ```
     (Or set `HF_TOKEN=hf_xxx...` in your environment.)
  *(If you do not authorize CometKiwi, `G4/evaluate.py` will print a clear warning and still finish consistency metrics cleanly.)*

### Step C: One-Click Run (Full Pipeline including COMET-DA & CometKiwi QE)
```bash
python experiment/scripts/step3_evaluate/run_all.py
```

### Useful Flags & Individual Scripts
- **Run without COMET (e.g. quick check on macOS without `unbabel-comet`)**:
  ```bash
  python experiment/scripts/step3_evaluate/run_all.py --skip-comet
  ```
- **Re-run without overwriting completed human ratings Excel**:
  ```bash
  python experiment/scripts/step3_evaluate/run_all.py --skip-human-workbook
  ```
- **Run a single group independently**:
  ```bash
  python experiment/scripts/step3_evaluate/G0/evaluate.py
  python experiment/scripts/step3_evaluate/G4/evaluate.py
  python experiment/scripts/step3_evaluate/aggregate/aggregate.py
  ```
- **After all 3 teammates complete `human_eval_100_3raters.xlsx`**:
  ```bash
  python experiment/scripts/step3_evaluate/aggregate/analyze_human_eval.py
  ```
