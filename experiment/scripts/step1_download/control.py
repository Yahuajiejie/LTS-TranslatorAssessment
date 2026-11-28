#!/usr/bin/env python3
"""
G0 Control (规范书面语对照组)
- Official Source : Meta FLORES-200 (eng_Latn <-> zho_Hans, dev + devtest = 2,009 parallel sentences)
- Output Dir      : ./experiment/corpora/control/
- Native Columns  : id, source_en, ref_cn, corpus_source, word_count
"""

from __future__ import annotations

import csv
import re
import tarfile
from pathlib import Path

import requests
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "control"

FLORES200_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FIELDNAMES = ["id", "source_en", "ref_cn", "corpus_source", "word_count"]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—]+$")
SPECIALIZED_JARGON_RE = re.compile(
    r"\b(protein|gene|genome|cell|cellular|virus|viral|bacteria|enzyme|dna|rna|molecule|molecular|"
    r"chromosome|antibody|clinical|pathology|syndrome|chemotherapy|quantum|isotope|theorem|"
    r"algorithm|cryptography|microorganism|photosynthesis|mitochondria|hormone|foetal|fetal|"
    r"plumage|carotenoid|organism|species|anatomy|specimen|neurolog\w*|cardiac|pulmonary)\b",
    re.IGNORECASE,
)


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text))


def proper_noun_ratio(text: str) -> float:
    tokens = re.findall(r"[A-Za-z]+", text)
    if len(tokens) <= 1:
        return 0.0
    mid_caps = sum(1 for tok in tokens[1:] if tok[0].isupper() and tok != "I")
    return mid_caps / (len(tokens) - 1)


def avg_word_len(text: str) -> float:
    tokens = re.findall(r"[A-Za-z]+", text)
    return (sum(len(t) for t in tokens) / len(tokens)) if tokens else 99.0


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache hit] {dest.name}")
        return dest
    print(f"  [downloading] {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    tmp.rename(dest)
    return dest


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path} ({len(rows)} rows)")


def main() -> None:
    print("=== [G0 Control] FLORES-200 (eng_Latn -> zho_Hans) ===")
    archive_path = download_file(FLORES200_URL, RAW_CACHE_DIR / "flores200_dataset.tar.gz")

    rows_total: list[dict] = []
    with tarfile.open(archive_path, "r:gz") as tar:
        members = {m.name: m for m in tar.getmembers()}
        for split in ("dev", "devtest"):
            en_key = next((k for k in members if k.endswith(f"/{split}/eng_Latn.{split}")), None)
            zh_key = next((k for k in members if k.endswith(f"/{split}/zho_Hans.{split}")), None)
            if not en_key or not zh_key:
                raise RuntimeError(f"Missing FLORES-200 files for split={split}")
            en_lines = tar.extractfile(members[en_key]).read().decode("utf-8").splitlines()
            zh_lines = tar.extractfile(members[zh_key]).read().decode("utf-8").splitlines()
            for idx, (en, zh) in enumerate(zip(en_lines, zh_lines), start=1):
                en_clean = clean_ws(en)
                rows_total.append(
                    {
                        "id": f"G0_{split}_{idx:04d}",
                        "source_en": en_clean,
                        "ref_cn": clean_ws(zh),
                        "corpus_source": f"FLORES-200 ({split})",
                        "word_count": count_words(en_clean),
                    }
                )

    write_csv(OUT_DIR / "total.csv", rows_total)

    # Filter rules for clean standard SVO formal prose:
    # 1. Word count 12-24
    # 2. Starts with uppercase letter, ends with period '.', no digits/quotes/parens/colons/semicolons
    # 3. Excludes specialized biology/medical/technical jargon
    # 4. Low proper-noun ratio (<= 0.08), <= 2 commas, everyday average word length (4.0-5.8)
    scored: list[tuple[float, dict]] = []
    for r in rows_total:
        en = r["source_en"]
        wc = r["word_count"]
        if not (12 <= wc <= 24):
            continue
        if not (en and en[0].isupper() and en.endswith(".")):
            continue
        if not CLEAN_EN_RE.match(en):
            continue
        if re.search(r'[0-9"“”\(\)\[\];:/—–?!]', en):
            continue
        if SPECIALIZED_JARGON_RE.search(en):
            continue
        pnr = proper_noun_ratio(en)
        awl = avg_word_len(en)
        comma_cnt = en.count(",")
        if pnr > 0.12 or comma_cnt > 2 or not (3.8 <= awl <= 6.0):
            continue
        score = pnr * 20.0 + abs(wc - 17) * 0.3 + comma_cnt * 0.8 + abs(awl - 4.8)
        scored.append((score, r))

    scored.sort(key=lambda x: x[0])
    write_csv(OUT_DIR / "filtered.csv", [r for _, r in scored[:100]])


if __name__ == "__main__":
    main()
