#!/usr/bin/env python3
"""
Step 2 (G4 Noisy / Ungrammatical):
  - Reads ./experiment/corpora/group4/filtered.csv
  - Translates BOTH `source_en` (erroneous -> `google_zh`) AND `source_en_clean` (corrected -> `google_clean_zh`)
    for paired noise-robustness self-consistency analysis.
  - Output: ./experiment/results/group4_translated.csv
"""

from __future__ import annotations

import csv
import json
import random
import time
from datetime import date
from pathlib import Path

import requests
from deep_translator import GoogleTranslator
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
INPUT_CSV = EXPERIMENT_DIR / "corpora" / "group4" / "filtered.csv"
OUTPUT_CSV = EXPERIMENT_DIR / "results" / "group4_translated.csv"
CACHE_PATH = EXPERIMENT_DIR / "raw_cache" / "google_cache" / "group4.json"

GTX_URL = "https://translate.googleapis.com/translate_a/single"
MIN_DELAY_SEC = 0.45
MAX_DELAY_SEC = 0.85
MAX_RETRIES = 4


def load_cache(path: Path) -> dict[str, str]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path: Path, cache: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def translate_gtx(session: requests.Session, text: str) -> str:
    params = {"client": "gtx", "sl": "en", "tl": "zh-CN", "dt": "t", "q": text}
    r = session.get(GTX_URL, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    translated = "".join(seg[0] for seg in data[0] if seg and seg[0]).strip()
    if not translated:
        raise RuntimeError("Empty translation returned by gtx endpoint")
    return translated


def translate_with_retry(
    session: requests.Session, translator: GoogleTranslator, text: str
) -> str:
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            return translate_gtx(session, text)
        except Exception as gtx_err:
            try:
                res = translator.translate(text)
                if res and str(res).strip():
                    return str(res).strip()
            except Exception:
                pass
            last_err = gtx_err
            wait = (2 ** attempt) * 1.5 + random.uniform(0.2, 0.8)
            print(f"\n  [retry {attempt + 1}/{MAX_RETRIES}] {gtx_err} -> sleeping {wait:.1f}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts for text={text!r}: {last_err}")


def main() -> None:
    print(f"=== [Step 2: G4 Noisy/JFLEG] Translating paired sentences via Google Translate ===")
    with open(INPUT_CSV, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        in_fields = list(reader.fieldnames or [])
        rows = list(reader)

    cache = load_cache(CACHE_PATH)
    session = requests.Session()
    translator = GoogleTranslator(source="en", target="zh-CN")
    today = date.today().isoformat()

    out_fields = in_fields + ["google_zh", "google_clean_zh", "translated_at"]
    out_rows: list[dict] = []
    api_calls = 0

    for row in tqdm(rows, desc="G4 Noisy (paired)"):
        src_noisy = row["source_en"].strip()
        src_clean = row["source_en_clean"].strip()

        if src_noisy in cache:
            zh_noisy = cache[src_noisy]
        else:
            zh_noisy = translate_with_retry(session, translator, src_noisy)
            cache[src_noisy] = zh_noisy
            api_calls += 1
            save_cache(CACHE_PATH, cache)
            time.sleep(random.uniform(MIN_DELAY_SEC, MAX_DELAY_SEC))

        if src_clean in cache:
            zh_clean = cache[src_clean]
        else:
            zh_clean = translate_with_retry(session, translator, src_clean)
            cache[src_clean] = zh_clean
            api_calls += 1
            save_cache(CACHE_PATH, cache)
            time.sleep(random.uniform(MIN_DELAY_SEC, MAX_DELAY_SEC))

        out_row = dict(row)
        out_row["google_zh"] = zh_noisy
        out_row["google_clean_zh"] = zh_clean
        out_row["translated_at"] = today
        out_rows.append(out_row)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"  [done] {OUTPUT_CSV} ({len(out_rows)} rows, {api_calls} live API calls)")


if __name__ == "__main__":
    main()
