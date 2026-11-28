#!/usr/bin/env python3
"""
G1 Idioms (语境中的英语习语与非字面语义，原生带专业人工中文译文 ref_cn)
- Why not davidstap/IdiomsInCtx-MT?
  Verified live: Hugging Face `davidstap/IdiomsInCtx-MT` only has ['de-en', 'en-de', 'ru-en']
  and lacks Chinese reference translations (`ref_cn`).
- Official Parallel Source:
  OPUS TED2020 (en-zh_cn, ~380k professionally human-translated TED talk sentences)
  matched against a curated high-frequency non-compositional English idiom lexicon
  (augmented with Chinese figurative glosses from Fudan IdiomKB).
- Output Dir     : ./experiment/corpora/group1/
- Native Columns : id, source_en, ref_cn, idiom, idiom_zh_meaning, corpus_source, word_count
"""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
RAW_CACHE_DIR = EXPERIMENT_DIR / "raw_cache"
OUT_DIR = EXPERIMENT_DIR / "corpora" / "group1"

TED2020_URLS = [
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/en-zh_cn.txt.zip",
    "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/en-zh.txt.zip",
]
IDIOMKB_EN_URL = (
    "https://raw.githubusercontent.com/lishuang-w/IdiomKB/main/data/en_idiom_meaning.json"
)

FIELDNAMES = [
    "id",
    "source_en",
    "ref_cn",
    "idiom",
    "idiom_zh_meaning",
    "corpus_source",
    "word_count",
]

CLEAN_EN_RE = re.compile(r"^[A-Za-z0-9\s.,!?;:'\"“”‘’\-–—()]+$")

# Curated high-frequency, non-compositional everyday English idioms (all made of common words).
# Optional third element: regex of literal-usage false positives to exclude.
CURATED_IDIOMS: list[tuple[str, str, str | None]] = [
    ("break the ice", "打破僵局；破冰", r"\b(ship|water|frozen|lake|pond|glacier)\b"),
    ("spill the beans", "泄密；说漏嘴", r"\b(cook|kitchen|pot|bowl|coffee)\b"),
    ("under the weather", "身体不舒服；状态不佳", None),
    ("piece of cake", "小菜一碟；轻而易举", r"\b(eat|ate|eating|slice|another|chocolate|birthday|bake)\b"),
    ("on thin ice", "如履薄冰；处境危险", r"\b(skate|skating|lake|pond|arctic|polar)\b"),
    ("beat around the bush", "拐弯抹角", None),
    ("an arm and a leg", "花大价钱；极其昂贵", None),
    ("burn the midnight oil", "挑灯夜战；熬夜工作学习", None),
    ("let the cat out of the bag", "无意中泄密；露馅", None),
    ("barking up the wrong tree", "找错对象；搞错方向", None),
    ("in hot water", "陷入麻烦；处境不妙", r"\b(boil|bath|shower|tea|wash|rinse|pour|soak|cup)\b"),
    ("on the fence", "犹豫不决；持观望态度", r"\b(climb|jump|paint|wire|wooden|yard|garden)\b"),
    ("cut corners", "偷工减料；走捷径", None),
    ("call it a day", "今天到此为止；收工", None),
    ("out of hand", "失控；难以控制", None),
    ("back to square one", "回到原点；从头再来", None),
    ("add fuel to the fire", "火上浇油", None),
    ("silver lining", "一线希望；逆境中的好的一面", None),
    ("blessing in disguise", "因祸得福；塞翁失马", None),
    ("cold feet", "临阵退缩；打退堂鼓", r"\b(socks|shoes|warm|snow|freeze|freezing)\b"),
    ("see eye to eye", "看法一致；意见相合", None),
    ("elephant in the room", "显而易见却避而不谈的问题", None),
    ("burn bridges", "过河拆桥；断绝后路", None),
    ("turn a blind eye", "睁一只眼闭一只眼；视而不见", None),
    ("in the same boat", "同舟共济；处境相同", r"\b(ocean|sea|river|lake|fish|fishing|sail|row)\b"),
    ("miss the boat", "错失良机", r"\b(harbor|ferry|port|dock|ticket)\b"),
    ("missed the boat", "错失良机", r"\b(harbor|ferry|port|dock|ticket)\b"),
    ("bite the bullet", "咬紧牙关硬着头皮做", None),
    ("the last straw", "压垮骆驼的最后一根稻草", None),
    ("out of the blue", "出乎意料；突然", None),
    ("on cloud nine", "欣喜若狂", None),
    ("grain of salt", "半信半疑；有所保留地看待", r"\b(sugar|pepper|cook|recipe|taste|tablespoon)\b"),
    ("up in the air", "悬而未决；尚未确定", r"\b(jump|throw|fly|ball|plane|balloon|hands|arms|feet|dust)\b"),
    ("bend over backwards", "竭尽全力；曲意迎合", None),
    ("draw the line", "划清界限；设定底线", r"\b(pencil|pen|paper|canvas|chalk|ruler)\b"),
    ("drop the ball", "搞砸；失误", r"\b(basketball|football|tennis|catch|throw|bounce)\b"),
    ("dropped the ball", "搞砸；失误", r"\b(basketball|football|tennis|catch|throw|bounce)\b"),
    ("make ends meet", "勉强维持生计；收支相抵", None),
    ("off the hook", "脱身；免于受罚", r"\b(phone|fish|coat|hang)\b"),
    ("throw in the towel", "认输；放弃", None),
    ("walking on eggshells", "小心翼翼；如履薄冰", None),
    ("walk on eggshells", "小心翼翼；如履薄冰", None),
    ("jump the gun", "操之过急；抢跑", None),
    ("play it by ear", "见机行事", None),
    ("ring a bell", "听起来耳熟", r"\b(door|church|school|alarm|bike)\b"),
    ("rings a bell", "听起来耳熟", r"\b(door|church|school|alarm|bike)\b"),
    ("second thoughts", "重新考虑；动摇", None),
    ("weather the storm", "渡过难关", None),
    ("wild goose chase", "徒劳无功的追寻", None),
    ("word of mouth", "口耳相传；口碑", None),
    ("wrap my head around", "理解；想通", None),
    ("wrap your head around", "理解；想通", None),
    ("wrap our heads around", "理解；想通", None),
    ("think outside the box", "跳出固有思维框架；创新思考", None),
    ("thinking outside the box", "跳出固有思维框架；创新思考", None),
    ("hit the nail on the head", "一针见血；说到点子上", None),
    ("eat humble pie", "低头认错；忍气吞声", None),
    ("out on a limb", "置身险地；冒险表态", r"\b(tree|branch|monkey|bird|cat)\b"),
    ("tip of the iceberg", "冰山一角", r"\b(antarctic|arctic|titanic|glacier|ocean)\b"),
    ("a double-edged sword", "双刃剑", None),
    ("double-edged sword", "双刃剑", None),
    ("reinvent the wheel", "重复造轮子；白费力气重做已有之物", None),
    ("level playing field", "公平竞争环境", None),
    ("bite off more than", "贪多嚼不烂；不自量力", None),
    ("rainy day", "未雨绸缪；以备不时之需", r"\b(umbrella|wet|coat|drizzle|thunder|outside)\b"),
    ("pull strings", "动用关系；幕后操纵", r"\b(guitar|violin|puppet|piano)\b"),
    ("no strings attached", "无附加条件", None),
    ("face the music", "承担后果；面对现实", None),
    ("hit the ground running", "立刻进入状态；迅速展开工作", None),
    ("at the drop of a hat", "毫不犹豫；立刻", None),
    ("get the ball rolling", "开始行动；启动某事", None),
    ("on the same page", "达成共识；想法一致", r"\b(book|chapter|read|reading|textbook|paper)\b"),
    ("break the bank", "倾家荡产；花费过高", None),
    ("under the rug", "掩盖问题；隐瞒不报", r"\b(vacuum|sweep|dust|floor|carpet)\b"),
    ("in a nutshell", "简而言之；概括地说", None),
    ("the bottom line", "底线；最关键的因素", None),
    ("food for thought", "引人深思的东西", None),
    ("light at the end of the tunnel", "困境尽头的曙光；看到希望", None),
    ("a dime a dozen", "多如牛毛；极为常见", None),
    ("take with a grain of salt", "有所保留地看待；半信半疑", None),
    ("rule of thumb", "经验法则；大致标准", None),
    ("step up to the plate", "挺身而出；承担责任", None),
    ("throw under the bus", "出卖；把某人当替罪羊", None),
    ("read between the lines", "体会言外之意", None),
    ("get cold feet", "临阵退缩；打退堂鼓", None),
    ("burn the candle at both ends", "日夜操劳；过度透支精力", None),
    ("a fish out of water", "格格不入；如鱼离水", None),
    ("penny for your thoughts", "说说你在想什么", None),
    ("hit the road", "出发；上路", None),
    ("take the plunge", "孤注一掷；下定决心去做", None),
    ("cross that bridge", "船到桥头自然直；到时候再说", None),
    ("in the spotlight", "处于聚光灯下；备受关注", None),
    ("test the waters", "试水；先探探风声", r"\b(sample|pollution|river|ocean|chemical|ph)\b"),
    ("raise the bar", "提高标准", None),
    ("slippery slope", "滑坡效应；危险的开端", r"\b(ski|snow|mountain|ice|hill|mud)\b"),
    ("silver bullet", "灵丹妙药；万能良方", None),
    ("magic bullet", "灵丹妙药；特效办法", None),
    ("glass ceiling", "玻璃天花板；无形晋升障碍", r"\b(building|roof|architecture|window)\b"),
    ("vicious cycle", "恶性循环", None),
    ("wake-up call", "警钟；当头棒喝", r"\b(hotel|alarm|morning|reception)\b"),
    ("comfort zone", "舒适区", None),
    ("blind spot", "盲区；认知盲点", r"\b(mirror|car|truck|driving|retina|optic)\b"),
    ("go the extra mile", "加倍努力；多走一步", None),
    ("cut to the chase", "直奔主题；开门见山", None),
    ("through thick and thin", "同甘共苦；无论顺境逆境", None),
    ("pass the buck", "推卸责任；踢皮球", None),
    ("open a can of worms", "惹出一堆麻烦；揭开棘手问题", None),
    ("jump on the bandwagon", "随大流；跟风", None),
    ("push the envelope", "突破极限；挑战边界", None),
    ("break the mold", "打破常规；推陈出新", None),
    ("cross the line", "越界；做得太过分", r"\b(finish|border|race|run|track|street)\b"),
    ("crossed the line", "越界；做得太过分", r"\b(finish|border|race|run|track|street)\b"),
    ("out of the woods", "脱离险境；度过难关", r"\b(walk|hike|forest|tree|camp|deer|bear)\b"),
    ("hit rock bottom", "跌至谷底", None),
    ("turn the tables", "扭转局势；反败为胜", None),
    ("behind closed doors", "关起门来；秘密地", None),
    ("under the radar", "悄无声息；不引人注目", r"\b(aircraft|plane|missile|military|pilot)\b"),
    ("connect the dots", "把零散线索串联起来；融会贯通", None),
    ("pull the plug", "叫停；终止支持", r"\b(bathtub|sink|outlet|cord|socket)\b"),
    ("red flag", "危险信号；警示标志", r"\b(beach|race|waving|banner|parade)\b"),
    ("red flags", "危险信号；警示标志", r"\b(beach|race|waving|banner|parade)\b"),
    ("low-hanging fruit", "唾手可得的成果；容易摘取的目标", r"\b(tree|apple|orchard|harvest|eat)\b"),
    ("hit a wall", "撞墙；遇到瓶颈", r"\b(car|crash|brick|drive|drove|smash)\b"),
    ("break new ground", "开辟新天地；取得突破", None),
    ("black sheep", "害群之马；另类", r"\b(wool|farm|herd|flock|pasture)\b"),
    ("rock the boat", "兴风作浪；打破现状", r"\b(lake|river|wave|ocean|canoe)\b"),
    ("strike a chord", "引起共鸣；触动心弦", r"\b(piano|guitar|violin|music|note)\b"),
    ("struck a chord", "引起共鸣；触动心弦", r"\b(piano|guitar|violin|music|note)\b"),
    ("fall through the cracks", "被忽视；漏网", r"\b(floor|sidewalk|wall|pavement)\b"),
    ("off the charts", "爆表；远超寻常", None),
    ("out of the loop", "蒙在鼓里；不了解内情", None),
    ("in the loop", "知情；参与其中", None),
    ("take a toll", "造成沉重代价/损耗", None),
    ("took a toll", "造成沉重代价/损耗", None),
    ("shed light on", "阐明；使……更清楚", None),
    ("bring to the table", "贡献；带来优势/方案", r"\b(dinner|plate|fork|food|dish|meal)\b"),
    ("turn the tide", "扭转局面；力挽狂澜", None),
    ("uphill battle", "艰苦的斗争；硬仗", None),
    ("long shot", "希望渺茫的尝试；孤注一掷", r"\b(camera|film|basketball|gun|rifle)\b"),
    ("gut feeling", "直觉；本能判断", None),
    ("drop in the bucket", "沧海一粟；杯水车薪", None),
    ("tip the scales", "改变平衡；起决定性作用", None),
    ("cold turkey", "突然彻底戒断", r"\b(thanksgiving|sandwich|roast|oven|eat)\b"),
    ("ivory tower", "象牙塔；脱离现实的学术圈", None),
    ("wild card", "未知数；变数", None),
    ("domino effect", "多米诺效应；连锁反应", None),
    ("snowball effect", "滚雪球效应", None),
    ("pandora's box", "潘多拉魔盒；祸患之源", None),
    ("achilles' heel", "阿喀琉斯之踵；致命弱点", None),
    ("trojan horse", "特洛伊木马；暗藏隐患之物", None),
]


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


def download_first_available(urls: list[str], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cache hit] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"  [downloading] {url}")
            resp = requests.get(url, stream=True, timeout=60)
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0))
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=dest.name
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            tmp.rename(dest)
            return dest
        except Exception as exc:
            print(f"  [try next] {url} failed: {exc}")
            last_err = exc
    raise RuntimeError(f"All download URLs failed: {last_err}")


def load_idiomkb_glosses() -> dict[str, str]:
    cache_file = RAW_CACHE_DIR / "en_idiom_meaning.json"
    try:
        download_first_available([IDIOMKB_EN_URL], cache_file)
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return {
            clean_ws(str(x.get("idiom", ""))).lower(): clean_ws(str(x.get("zh_meaning", "")))
            for x in data
            if x.get("idiom") and x.get("zh_meaning")
        }
    except Exception:
        return {}


def load_ted2020_pairs(zip_path: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        en_name = next((n for n in names if n.endswith(".en")), None)
        zh_name = next((n for n in names if n.endswith(".zh_cn") or n.endswith(".zh")), None)
        if not en_name or not zh_name:
            raise RuntimeError(f"Unexpected files inside {zip_path.name}: {names}")
        en_lines = zf.read(en_name).decode("utf-8", errors="replace").splitlines()
        zh_lines = zf.read(zh_name).decode("utf-8", errors="replace").splitlines()
    assert len(en_lines) == len(zh_lines), "Line count mismatch in TED2020 archive"
    print(f"  [loaded TED2020] {len(en_lines):,} parallel En-Zh sentences")
    return list(zip(en_lines, zh_lines))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [saved] {path} ({len(rows)} rows)")


def main() -> None:
    print("=== [G1 Idioms] OPUS TED2020 (en-zh_cn) x Figurative English Idiom Lexicon ===")
    zip_path = download_first_available(TED2020_URLS, RAW_CACHE_DIR / "TED2020_en_zh_cn.txt.zip")
    kb_glosses = load_idiomkb_glosses()
    pairs = load_ted2020_pairs(zip_path)

    compiled = [
        (
            re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE),
            phrase,
            kb_glosses.get(phrase.lower(), zh_default),
            re.compile(excl, re.IGNORECASE) if excl else None,
        )
        for phrase, zh_default, excl in CURATED_IDIOMS
    ]

    rows_total: list[dict] = []
    candidates: list[tuple[float, dict]] = []
    seen_en: set[str] = set()

    for en_raw, zh_raw in pairs:
        en = clean_ws(en_raw)
        zh = clean_ws(zh_raw)
        if not en or not zh:
            continue
        # Quick pre-check: valid Chinese reference with no bilingual English leak
        zh_c = count_chinese(zh)
        if zh_c < 5 or count_latin(zh) > 3:
            continue

        matched = None
        for pat, phrase, zh_meaning, excl_re in compiled:
            if pat.search(en):
                if excl_re and excl_re.search(en):
                    continue
                matched = (phrase, zh_meaning)
                break
        if not matched:
            continue

        key = en.lower()
        if key in seen_en:
            continue
        seen_en.add(key)

        phrase, zh_meaning = matched
        wc = count_words(en)
        row = {
            "id": f"G1_{len(rows_total) + 1:04d}",
            "source_en": en,
            "ref_cn": zh,
            "idiom": phrase,
            "idiom_zh_meaning": zh_meaning,
            "corpus_source": "OPUS TED2020 (en-zh_cn)",
            "word_count": wc,
        }
        rows_total.append(row)

        # Strict quality filtering for filtered.csv:
        # 1. Word count 10-22 (concise complete sentence suitable for slides & blind eval)
        # 2. Starts uppercase, ends with standard sentence punctuation, clean Latin text
        # 3. No digits/parentheses/stage cues like "(Laughter)", low proper-noun ratio
        # 4. Reasonable EN-ZH length correspondence
        if not (10 <= wc <= 22):
            continue
        if not (en[0].isupper() and en[-1] in ".?!"):
            continue
        if not CLEAN_EN_RE.match(en):
            continue
        if re.search(r"[0-9\(\)\[\]♪]", en):
            continue
        if not (wc * 0.8 <= zh_c <= wc * 3.8):
            continue
        pnr = proper_noun_ratio(en)
        if pnr > 0.10:
            continue
        # Prefer punchy, strongly figurative idioms over borderline phrases like "bottom line"
        borderline_penalty = 3.0 if phrase in {"the bottom line", "rule of thumb", "in a nutshell", "in the spotlight"} else 0.0
        score = borderline_penalty + abs(wc - 15) * 0.35 + pnr * 20.0
        candidates.append((score, row))

    write_csv(OUT_DIR / "total.csv", rows_total)

    # Allow up to 3 distinct contextual sentences per idiom (prioritizing 1 per idiom first for max diversity)
    candidates.sort(key=lambda x: x[0])
    filtered_rows: list[dict] = []
    used_ids: set[str] = set()
    idiom_counts: dict[str, int] = {}

    for max_per_idiom in (1, 2, 3):
        for _, r in candidates:
            if r["id"] in used_ids:
                continue
            ik = r["idiom"].lower()
            if idiom_counts.get(ik, 0) >= max_per_idiom:
                continue
            idiom_counts[ik] = idiom_counts.get(ik, 0) + 1
            used_ids.add(r["id"])
            filtered_rows.append(r)
            if len(filtered_rows) >= 100:
                break
        if len(filtered_rows) >= 100:
            break

    write_csv(OUT_DIR / "filtered.csv", filtered_rows)


if __name__ == "__main__":
    main()
