#!/usr/bin/env python3
"""
G3 Colloquial & Established Slang (口语、经典网络用语与语用隐含)
- Clean separation of parallel vs. monolingual sources (ZERO half-missing ref_cn!):
  1. Primary parallel outputs (`total.csv` & `filtered.csv`):
     OPUS OpenSubtitles (en-zh_cn, strictly cleaned slice, 100% populated `ref_cn`)
     filtered by a pre-2018 established English slang & colloquialism lexicon.
     Native Columns: id, source_en, ref_cn, slang_matched, corpus_source, word_count
  2. Optional Reddit social-media supplement (`mtnt_total.csv` & `mtnt_filtered.csv`):
     MTNT v1.1 (EMNLP 2018 Reddit EN comments; natively En-Fr/En-Ja only, NO Chinese).
     Saved cleanly with its own native columns (no empty fake `ref_cn` column!):
     Native Columns: id, source_en, slang_matched, corpus_source, word_count
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import requests
from datasets import load_dataset
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group3"

MTNT_URL = "https://github.com/pmichel31415/mtnt/releases/download/v1.1/MTNT.1.1.tar.gz"
OPENSUB_SLICE_LIMIT = 40000

PARALLEL_FIELDS = ["id", "source_en", "ref_cn", "slang_matched", "corpus_source", "word_count"]
MTNT_FIELDS = ["id", "source_en", "slang_matched", "corpus_source", "word_count"]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—]+$")
PROFANITY_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bitch\w*|cunt\w*|dick\w*|cock\w*|pussy|whore|slut|nigg\w*|"
    r"faggot|retard\w*|rape\w*|asshole\w*|bastard\w*|your ass|my ass|his ass|her ass|virgin|sex\w*)\b",
    re.IGNORECASE,
)

# Pre-2018 established English slang / colloquial / internet expressions (anti-year-confounder)
ESTABLISHED_SLANG: list[tuple[str, str]] = [
    (r"\blow[- ]?key\b", "low-key"),
    (r"\bno[- ]?brainer\b", "no-brainer"),
    (r"\bchill(?:ing|ed)? out\b", "chill out"),
    (r"\bhang(?:ing)? out\b|\bhung out\b", "hang out"),
    (r"\bfreak(?:ing|ed)? out\b", "freak out"),
    (r"\brip(?:ped|ping)? off\b|\bripoff\b", "rip off"),
    (r"\bscrew(?:ed|ing)? up\b", "screw up"),
    (r"\bmess(?:ed|ing)? up\b", "mess up"),
    (r"\bbail(?:ed|ing)? on\b", "bail on"),
    (r"\bghost(?:ed|ing)\b", "ghost (verb)"),
    (r"\bsketchy\b", "sketchy"),
    (r"\bshady\b", "shady"),
    (r"\bsalty\b", "salty"),
    (r"\bcringe\b|\bcringy\b", "cringe"),
    (r"\bbummer\b", "bummer"),
    (r"\blegit\b", "legit"),
    (r"\bvibes?\b", "vibe"),
    (r"\bmeh\b", "meh"),
    (r"\btbh\b", "tbh (to be honest)"),
    (r"\bimo\b|\bimho\b", "imo/imho"),
    (r"\bidk\b", "idk (I don't know)"),
    (r"\birl\b", "irl (in real life)"),
    (r"\btl;?dr\b", "tl;dr"),
    (r"\blol\b|\blmao\b", "lol/lmao"),
    (r"\bbtw\b", "btw (by the way)"),
    (r"\bfyi\b", "fyi"),
    (r"\basap\b", "asap"),
    (r"\bain't\b", "ain't"),
    (r"\bgonna\b", "gonna"),
    (r"\bwanna\b", "wanna"),
    (r"\bgotta\b", "gotta"),
    (r"\bkinda\b|\bsorta\b", "kinda/sorta"),
    (r"\bdude\b", "dude"),
    (r"\bsucks\b|\bsucked\b", "sucks"),
    (r"\bno way\b", "no way"),
    (r"\bwhat the heck\b|\bwhat the hell\b", "what the heck/hell"),
    (r"\bpissed off\b", "pissed off"),
    (r"\bcut it out\b", "cut it out"),
    (r"\bmy bad\b", "my bad"),
    (r"\byou bet\b", "you bet"),
    (r"\bfor real\b", "for real"),
    (r"\bspot on\b", "spot on"),
    (r"\bheads up\b", "heads up"),
    (r"\bbig deal\b", "big deal"),
    (r"\bno biggie\b", "no biggie"),
    (r"\bhang in there\b", "hang in there"),
    (r"\bknock it off\b", "knock it off"),
    (r"\bget over it\b", "get over it"),
    (r"\bcome on\b", "come on"),
    (r"\bno kidding\b", "no kidding"),
    (r"\bpiece of work\b", "piece of work"),
    (r"\bchickened out\b|\bchicken out\b", "chicken out"),
    (r"\bshow off\b|\bshowing off\b", "show off"),
    (r"\bcalm down\b", "calm down"),
    (r"\blighten up\b", "lighten up"),
    (r"\bgive me a break\b", "give me a break"),
    (r"\bwise guy\b", "wise guy"),
    (r"\bcouch potato\b", "couch potato"),
    (r"\bcheesy\b|\bcorny\b", "cheesy/corny"),
    (r"\blame\b", "lame"),
    (r"\bawesome\b", "awesome"),
    (r"\btroll(?:ed|ing|s)?\b", "troll"),
    (r"\bclickbait\b", "clickbait"),
    (r"\bbinge[- ]?(?:watch|watching|watched)\b", "binge-watch"),
    (r"\bgimme\b", "gimme"),
    (r"\blemme\b", "lemme"),
    (r"\bwhatcha\b", "whatcha"),
    (r"\by'all\b|\bya'll\b", "y'all"),
    (r"\bbucks\b", "bucks (dollars)"),
    (r"\bcops\b", "cops"),
    (r"\bsnitch(?:ed|ing)?\b", "snitch"),
    (r"\bfair enough\b", "fair enough"),
    (r"\bbeats me\b", "beats me"),
    (r"\bno clue\b", "no clue"),
    (r"\bno sweat\b", "no sweat"),
    (r"\bhang tight\b", "hang tight"),
    (r"\bbig shot\b", "big shot"),
    (r"\blousy\b", "lousy"),
    (r"\bphony\b|\bphoney\b", "phony"),
    (r"\bjerk\b", "jerk"),
    (r"\bloser\b", "loser"),
    (r"\bweirdo\b", "weirdo"),
    (r"\brooki?e\b", "rookie"),
    (r"\bbuddy\b", "buddy"),
    (r"\bfolks\b", "folks"),
    (r"\bgoof(?:ing|ed)? around\b", "goof around"),
    (r"\bmess(?:ing|ed)? around\b", "mess around"),
    (r"\bscrew(?:ing|ed)? around\b", "screw around"),
    (r"\bcrack(?:ed|ing)? up\b", "crack up"),
    (r"\bwiped out\b", "wiped out"),
    (r"\bburned out\b|\bburnt out\b", "burned out"),
    (r"\bpassed out\b", "passed out"),
    (r"\bshow(?:ed|ing)? up\b", "show up"),
    (r"\bblow(?:ing|n)? off\b|\bblew off\b", "blow off"),
    (r"\bsell out\b|\bsold out\b", "sell out"),
    (r"\bdead serious\b", "dead serious"),
    (r"\bhands down\b", "hands down"),
    (r"\bstraight up\b", "straight up"),
    (r"\bflat out\b", "flat out"),
    (r"\bbig time\b", "big time"),
    (r"\bare you kidding\b", "are you kidding"),
    (r"\bpain in the neck\b", "pain in the neck"),
    (r"\bpiece of junk\b", "piece of junk"),
]
COMPILED_SLANG = [(re.compile(p, re.IGNORECASE), lbl) for p, lbl in ESTABLISHED_SLANG]


def clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def count_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text))


def count_chinese(text: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", text or ""))


def count_latin(text: str) -> int:
    return len(re.findall(r"[A-Za-z]", text or ""))


def proper_noun_ratio(text: str) -> float:
    tokens = re.findall(r"[A-Za-z]+", text)
    if len(tokens) <= 1:
        return 0.0
    mid_caps = sum(1 for tok in tokens[1:] if tok[0].isupper() and tok != "I")
    return mid_caps / (len(tokens) - 1)


def match_slang(text: str) -> list[str]:
    return [lbl for pat, lbl in COMPILED_SLANG if pat.search(text)]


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


def fetch_opensubtitles_clean(limit: int = OPENSUB_SLICE_LIMIT) -> list[tuple[str, str]]:
    cache_file = RAW_CACHE_DIR / f"opensubtitles_clean_{limit}.jsonl"
    RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_file.exists() and cache_file.stat().st_size > 0:
        print(f"  [cache hit] {cache_file.name}")
        with open(cache_file, encoding="utf-8") as f:
            return [(obj["en"], obj["zh"]) for obj in (json.loads(line) for line in f)]

    print(f"  [streaming] FradSer/OpenSubtitles-en-zh-cn-20m ({limit} strictly clean pairs)...")
    ds = load_dataset("FradSer/OpenSubtitles-en-zh-cn-20m", split="train", streaming=True)
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    with open(cache_file, "w", encoding="utf-8") as f, tqdm(total=limit, desc="OpenSubtitles") as pbar:
        for item in ds:
            en = re.sub(r"^[-–—]\s*", "", clean_ws(str(item.get("source", ""))))
            zh = re.sub(r"^[-–—]\s*", "", clean_ws(str(item.get("target", ""))))
            if not en or not zh:
                continue
            wc = count_words(en)
            zh_c = count_chinese(zh)
            if not (6 <= wc <= 28) or zh_c < 5 or count_latin(zh) > 2:
                continue
            if not (wc * 0.7 <= zh_c <= wc * 4.0):
                continue
            if not CLEAN_EN_RE.match(en):
                continue
            if re.search(r"(Previously on|♪|♫|Subtitles|www\.|http|\[.*?\])", en, re.IGNORECASE):
                continue
            key = en.lower()
            if key in seen:
                continue
            seen.add(key)
            pairs.append((en, zh))
            f.write(json.dumps({"en": en, "zh": zh}, ensure_ascii=False) + "\n")
            pbar.update(1)
            if len(pairs) >= limit:
                break
    return pairs


def extract_mtnt() -> list[tuple[str, str]]:
    archive_path = download_file(MTNT_URL, RAW_CACHE_DIR / "MTNT.1.1.tar.gz")
    collected: list[tuple[str, str]] = []
    seen: set[str] = set()
    with tarfile.open(archive_path, "r:gz") as tar:
        members = sorted(tar.getmembers(), key=lambda m: m.name)
        valid_test = [
            m
            for m in members
            if m.isfile()
            and m.name.endswith(".tsv")
            and ("en-fr" in m.name or "en-ja" in m.name)
            and any(sp in m.name for sp in ("/test/", "/valid/"))
        ]
        train_enfr = [
            m
            for m in members
            if m.isfile() and m.name.endswith(".tsv") and "en-fr" in m.name and "/train/" in m.name
        ]

        def read_m(member: tarfile.TarInfo, cap: int | None = None) -> None:
            tag = f"MTNT v1.1 ({Path(member.name).stem})"
            f = tar.extractfile(member)
            if not f:
                return
            cnt = 0
            for line in f.read().decode("utf-8", errors="replace").splitlines():
                parts = line.split("\t")
                en = clean_ws(parts[1] if len(parts) >= 3 else (parts[0] if len(parts) == 2 else ""))
                if not en or en.lower() in seen:
                    continue
                seen.add(en.lower())
                collected.append((en, tag))
                cnt += 1
                if cap and cnt >= cap:
                    break

        for m in valid_test:
            read_m(m)
        for m in train_enfr:
            read_m(m, cap=5000)
    print(f"  [MTNT loaded] {len(collected)} unique English Reddit sentences")
    return collected


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path} ({len(rows)} rows)")


def main() -> None:
    print("=== [G3 Colloquial & Slang] OpenSubtitles (en-zh_cn, 100% ref_cn) + MTNT v1.1 (separate) ===")

    # Part A: OpenSubtitles (en-zh_cn) -> 100% populated ref_cn
    opensub_pairs = fetch_opensubtitles_clean(OPENSUB_SLICE_LIMIT)
    os_total: list[dict] = []
    os_candidates: list[tuple[float, dict]] = []

    for en, zh in opensub_pairs:
        hits = match_slang(en)
        if not hits:
            continue
        wc = count_words(en)
        row = {
            "id": f"G3_OS_{len(os_total) + 1:04d}",
            "source_en": en,
            "ref_cn": zh,
            "slang_matched": "; ".join(hits),
            "corpus_source": "OPUS OpenSubtitles (en-zh_cn)",
            "word_count": wc,
        }
        os_total.append(row)

        if not (9 <= wc <= 22):
            continue
        if PROFANITY_RE.search(en) or proper_noun_ratio(en) > 0.12 or re.search(r"[0-9]", en):
            continue
        # Deprioritize ultra-generic "come on" / "calm down" so punchier slang ranks first
        generic_pen = 3.0 if set(hits) <= {"come on", "calm down"} else 0.0
        score = generic_pen - len(hits) * 1.5 + abs(wc - 14) * 0.3
        os_candidates.append((score, row))

    write_csv(OUT_DIR / "total.csv", PARALLEL_FIELDS, os_total)

    os_candidates.sort(key=lambda x: x[0])
    os_filtered: list[dict] = []
    used_os: set[str] = set()
    term_counts: dict[str, int] = {}
    for max_per_term in (3, 6, 10):
        for _, r in os_candidates:
            if r["id"] in used_os:
                continue
            primary = r["slang_matched"].split(";")[0].strip()
            if term_counts.get(primary, 0) >= max_per_term:
                continue
            term_counts[primary] = term_counts.get(primary, 0) + 1
            used_os.add(r["id"])
            os_filtered.append(r)
            if len(os_filtered) >= 100:
                break
        if len(os_filtered) >= 100:
            break
    write_csv(OUT_DIR / "filtered.csv", PARALLEL_FIELDS, os_filtered)

    # Part B: MTNT v1.1 Reddit EN (saved separately with its own native schema, no blank ref_cn!)
    mtnt_items = extract_mtnt()
    mtnt_total: list[dict] = []
    mtnt_candidates: list[tuple[float, dict]] = []
    for idx, (en, tag) in enumerate(mtnt_items, start=1):
        hits = match_slang(en)
        wc = count_words(en)
        row = {
            "id": f"G3_MTNT_{idx:05d}",
            "source_en": en,
            "slang_matched": "; ".join(hits),
            "corpus_source": tag,
            "word_count": wc,
        }
        mtnt_total.append(row)
        if not hits or not (9 <= wc <= 22):
            continue
        if not CLEAN_EN_RE.match(en) or PROFANITY_RE.search(en):
            continue
        if re.search(r"(https?://|www\.|/r/|r/|/u/|u/|&gt;|&amp;|\*|>>>|:\(|:\)|:/|;\))", en, re.IGNORECASE):
            continue
        if proper_noun_ratio(en) > 0.14:
            continue
        score = -len(hits) * 2.0 + abs(wc - 14) * 0.3 + proper_noun_ratio(en) * 10.0
        mtnt_candidates.append((score, row))

    write_csv(OUT_DIR / "mtnt_total.csv", MTNT_FIELDS, mtnt_total)

    mtnt_candidates.sort(key=lambda x: x[0])
    mtnt_filtered: list[dict] = []
    used_mtnt: set[str] = set()
    m_counts: dict[str, int] = {}
    for max_per_term in (2, 4, 6):
        for _, r in mtnt_candidates:
            if r["id"] in used_mtnt:
                continue
            primary = r["slang_matched"].split(";")[0].strip()
            if m_counts.get(primary, 0) >= max_per_term:
                continue
            m_counts[primary] = m_counts.get(primary, 0) + 1
            used_mtnt.add(r["id"])
            mtnt_filtered.append(r)
            if len(mtnt_filtered) >= 60:
                break
        if len(mtnt_filtered) >= 60:
            break
    write_csv(OUT_DIR / "mtnt_filtered.csv", MTNT_FIELDS, mtnt_filtered)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
