"""I/O helpers, project paths, config loader, and runtime environment snapshot."""

from __future__ import annotations

import csv
import json
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

import bert_score
import matplotlib
import numpy as np
import openpyxl
import pandas as pd
import sacrebleu
import scipy
import torch
import transformers

STEP3_DIR = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = STEP3_DIR.parents[1]
RESULTS_DIR = EXPERIMENT_DIR / "results"
QUALITY_DIR = EXPERIMENT_DIR / "quality"
CONFIG_PATH = STEP3_DIR / "config.json"


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        raise FileNotFoundError(f"Required input CSV not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def write_csv_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  [saved] {path.relative_to(EXPERIMENT_DIR.parent)} ({len(df)} rows)")


def write_json(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [saved] {path.relative_to(EXPERIMENT_DIR.parent)}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _get_comet_version() -> str:
    try:
        import comet
        return str(getattr(comet, "__version__", "installed"))
    except Exception:
        return "not_installed"


def collect_runtime_snapshot(
    cfg: dict[str, Any],
    bert_meta: dict[str, Any],
    comet_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "random_seed": cfg["random_seed"],
        "chrf_config": cfg["chrf"],
        "bertscore_runtime": bert_meta,
        "comet_runtime": comet_meta or {"status": "skipped"},
        "package_versions": {
            "sacrebleu": sacrebleu.__version__,
            "bert_score": bert_score.__version__,
            "unbabel_comet": _get_comet_version(),
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "openpyxl": openpyxl.__version__,
        },
    }
