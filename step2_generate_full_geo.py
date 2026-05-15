"""
step2_generate_full_geo.py
==========================

Step 2 of the TC Headline Distillation pipeline.

WHAT THIS SCRIPT DOES
---------------------
Takes the translated Chinese articles from Step 1.5 and rewrites each one
into a complete GEO-formatted Hong Kong newspaper-style article. This is
the synthetic training data the Student model (Llama 3.1 8B) will learn
from in Step 4.

Each article is processed in ONE API call to DeepSeek V3.2. The model
returns a JSON object with two fields:
    {"headline": "...", "body_html": "<p>...</p><ul>...</ul><h2>..."}

The body is HTML so it can be rendered directly by the Gradio demo in
Step 7 -- no transformation between training data and production output.

KEY DESIGN PRINCIPLE: FIDELITY OVER CREATIVITY
----------------------------------------------
The model is explicitly instructed to RESTRUCTURE, not GENERATE.
Every fact in the output must trace to the source. The model may:
  - Reorder facts, rewrite phrasing, compress, select what to surface
  - Generate FAQ questions (questions are queries, not facts)
The model may NOT:
  - Add facts, background, context, or explanations not in the source
  - Pad to hit a length target
  - Use its training knowledge to fill gaps

This is enforced through:
  (a) Explicit fidelity rules at the top of the system prompt
  (b) Low temperature (0.3) -- low enough to suppress invention,
      high enough that headlines/FAQs vary across the corpus
  (c) A numeric-fidelity validator check (every number in output
      must appear in source) -- cheap heuristic, catches the most
      common hallucination mode
  (d) A 1000-char hard cap on body length

USAGE
-----
    python step2_generate_full_geo.py --test     # 3 articles, dry run
    python step2_generate_full_geo.py --full     # full corpus
    python step2_generate_full_geo.py --regenerate-failed  # retry hard fails

CONVENTIONS
-----------
- No emoji; uses [OK], [WARN], [ERROR], [INFO], [DONE], [STATS], [SKIP]
- Always encoding="utf-8" for file I/O (Windows cp1252 default breaks Chinese)
- Resume-safe: skips article_ids already in the output file
- Cost confirmation prompt before any cost-incurring run
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Third-party imports -- installed in the project venv
try:
    from openai import OpenAI
    from dotenv import load_dotenv
    from tqdm import tqdm
except ImportError as e:
    print(f"[ERROR] Missing package: {e}")
    print("Run: pip install openai python-dotenv tqdm")
    sys.exit(1)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Paths -- using pathlib for cross-platform safety. The script is expected
# to live in the project root alongside the data/, configs/, logs/ folders.
PROJECT_ROOT = Path(__file__).parent.resolve()
INPUT_PATH = PROJECT_ROOT / "data" / "parsed" / "articles_translated.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "synthetic" / "full_geo_articles.jsonl"
STYLE_PATH = PROJECT_ROOT / "configs" / "style_fingerprint.json"
GLOSSARY_PATH = PROJECT_ROOT / "configs" / "glossary.json"
LOG_PATH = PROJECT_ROOT / "logs" / "api_calls.jsonl"

# Models -- DeepSeek primary, MiniMax fallback. Same setup as Step 1.5.
PRIMARY_MODEL = "deepseek/deepseek-v3.2"
FALLBACK_MODEL = "minimax/minimax-m2.5"

# Generation parameters.
# Temperature 0.3 is a deliberate compromise: low enough that the model
# sticks to source content (high T encourages invention, which violates
# our fidelity rule), but not so low that all 106 articles end up with
# identical headline patterns and formulaic FAQs (which would cause the
# Student to overfit to surface forms).
TEMPERATURE = 0.3
MAX_TOKENS = 2500  # Plenty of headroom for ~1000-char body + FAQ + JSON wrapping

# Pricing (USD per 1M tokens) for DeepSeek V3.2 via OpenRouter, used
# for the cost estimate. These are approximate -- check OpenRouter for
# exact current pricing before large runs.
DEEPSEEK_INPUT_PRICE_PER_M = 0.27
DEEPSEEK_OUTPUT_PRICE_PER_M = 1.10

# Body length constraints (text only, HTML stripped, Chinese chars).
#
# Calibration history:
#   v1: 1000 char cap, based on initial target.
#   v2: 1500 char cap, based on evidence from the full 106-article run.
#
# Why 1500:
#   (a) Long-source articles (source >= 1000 chars) need room to be
#       compressed without dropping material. The model's natural
#       compression ratios on these were 0.54-0.91 -- real compression
#       work, not padding -- which landed outputs in the 1000-1300 range.
#   (b) Short-source articles must fit the GEO structure's fixed overhead
#       (bullets + FAQ + H2 headers = ~400-500 chars of faithful
#       restatement even before body content). This means a 400-char
#       source naturally produces a ~800-char output.
#   (c) Hallucination audit across 4 records (both long and short source)
#       showed zero invented facts. Length was not a fidelity signal.
# No floor: a short source legitimately produces a short article.
BODY_HARD_MAX = 1500

# Headline constraints.
#
# Calibration history:
#   v1: 15 char cap from HANDOFF spec.
#   v2: 20 char cap after test run.
#   v3: 30 char cap after full-run evidence.
#
# Why 30: across the full 106-article run, median headline was ~22 chars,
# 90th percentile was 25, 95th was 27, max was 35. HK broadsheet headlines
# naturally run 20-28 chars when the formula is
# [location] + [entity] + [action] + [consequence].
HEADLINE_MIN = 3
HEADLINE_MAX = 30

# Sentinel string the model returns when source is too thin to rewrite.
EMPTY_SOURCE_SENTINEL = "ERROR_INSUFFICIENT_SOURCE"

# Banned headline words (farm-headline / clickbait language).
BANNED_HEADLINE_WORDS = [
    "驚魂", "嚇傻", "引發熱議", "引起關注", "網友暴動",
    "崩潰", "瘋狂", "震驚", "炸鍋", "刷屏",
]

# Authoritative Simplified Chinese detection set.
# These are the 86 Simplified-only characters from fix_simplified_chars.py's
# SIMP_TO_TRAD dictionary. Only UNAMBIGUOUS Simplified forms are included --
# characters that exist in both variants (后, 里, 只, 台, 面) are deliberately
# excluded because they need contextual analysis (e.g. 皇后 is valid Traditional).
#
# The step2 validator only WARNS on these; fix_simplified_chars.py does the
# actual substitution after Step 2 completes. Keep this set aligned with
# fix_simplified_chars.py -- if that dict changes, update this set to match.
COMMON_SIMPLIFIED_CHARS = {
    '发', '这', '会', '时', '说', '对', '国', '头', '经', '来',
    '过', '还', '从', '个', '与', '无', '东', '车', '长', '门',
    '问', '现', '业', '内', '党', '产', '军', '战', '们', '为',
    '万', '价', '亿', '体',
    '实', '执', '专', '员', '历', '应', '动', '务', '边', '场',
    '声', '处', '总', '记', '让', '议', '组', '严', '权',
    '类', '号', '请', '听', '观', '认', '识', '点', '热', '调',
    '难', '违', '运', '惊', '满', '导', '资', '风', '济',
    '丽', '医', '关', '继', '续', '联', '团', '负',
    '责', '该', '环', '约', '验', '检',
}


# =============================================================================
# CONFIG LOADING
# =============================================================================

def load_style_fingerprint() -> str:
    """
    Load configs/style_fingerprint.json and serialize it as a string for
    embedding in the system prompt.

    We pass the WHOLE fingerprint (minus the _metadata block, which is
    just file lists and timestamps -- pure noise to the model). The user
    explicitly asked for as much tone signal as possible. The cost is
    ~2K extra input tokens per call, which is negligible at this scale.
    """
    with open(STYLE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Drop the metadata block -- it's a list of source filenames, not editorial signal.
    data.pop("_metadata", None)
    # ensure_ascii=False so Chinese characters render as-is in the prompt,
    # not as \uXXXX escapes (which would waste tokens and confuse the model).
    return json.dumps(data, ensure_ascii=False, indent=2)


def load_glossary() -> str:
    """
    Load configs/glossary.json and serialize for embedding in the prompt.
    The glossary is the hard-rule layer of translation: name conventions,
    title rules (Trump = 美國總統特朗普), place names, US state names.
    These are non-negotiable.
    """
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return json.dumps(data, ensure_ascii=False, indent=2)


# =============================================================================
# PROMPT CONSTRUCTION
# =============================================================================

def build_system_prompt(fingerprint_text: str, glossary_text: str) -> str:
    """
    Build the static system prompt. This runs ONCE at script startup
    and the result is reused across all 106 API calls.

    The prompt has six sections, ordered by importance:
      1. Fidelity rules (THE most important constraint)
      2. Empty-input circuit breaker
      3. Editorial voice (style fingerprint)
      4. Hard glossary rules
      5. GEO format spec
      6. Headline rules + de-AI rules + name format + output format

    Putting fidelity first is deliberate. LLMs weight earlier instructions
    more heavily, and fidelity is the rule that, if violated, contaminates
    the entire training set.
    """
    return f"""你是香港報紙的資深編輯，專責將翻譯後的中文新聞稿改寫為符合 GEO（Generative Engine Optimization）格式的文章，以供 AI 搜尋引擎抓取。

# 第一原則：事實忠實度（最高優先級）

你的工作是「重組」而非「擴寫」。本文所有事實必須完全來自原文。

【絕對禁止】
- 添加原文沒有的事實、數字、人名、引述、機構名稱
- 添加原文沒有的背景資料、解釋、推測、評論
- 為了湊字數而補充任何內容
- 援引你自己的訓練知識補足原文缺失的資訊
- 將原文的「據報」改寫為「肯定」或反之

【允許】
- 重新組織句子順序與段落結構
- 改寫措辭以符合香港報章語體
- 從原文挑選最核心的事實放入導語和重點列表
- 對原文已有的內容進行精煉與壓縮
- 產生 FAQ 問題（問題本身不是事實，是讀者查詢）

【判斷標準】
若你對某項資訊「不確定原文有沒有提到」，就一定不要寫進去。寧可遺漏，不可虛構。

# 第二原則：空白來源熔斷

如原文 substantive 內容少於約 100 個中文字（例如僅有標題、僅有片段、或抓取失敗），請拒絕生成，直接返回：

{{"headline": "{EMPTY_SOURCE_SENTINEL}", "body_html": ""}}

不要根據標題自行擴展，不要套用你的訓練知識補完內容。

# 編輯語體（香港報章風格）

以下是本刊的語體指紋，請完全內化後寫作：

{fingerprint_text}

# 詞彙硬規則（不可違反）

{glossary_text}

特別提醒：「特朗普」必須以「美國總統特朗普」或「總統特朗普」形式出現。嚴禁出現「前總統」字眼。

# GEO 格式規格

輸出必須是嚴格的 JSON：

{{
  "headline": "標題",
  "body_html": "HTML 內文"
}}

body_html 的結構必須包含三層：

## 第一層：快速答案（Quick Answer）
<p>導語：2-3 句直接交代核心事件，包含最關鍵的數字或名稱</p>
<p><strong>本文核心內容：</strong></p>
<ul>
  <li>事實 1（含具體數字或名稱，不重複導語的內容）</li>
  <li>事實 2（含具體數字或名稱）</li>
  <li>事實 3（含具體數字或名稱）</li>
</ul>

注意：必須剛好 3 個 <li> 重點。每個重點都要有具體的數字、名稱、地點、機構名等資訊性元素，不可寫泛泛之語。

## 第二層：深入內容（Deep Dive）
<h2>語意化小標題</h2>
<p>段落內容</p>
<h2>下一個小標題</h2>
<p>段落內容</p>

注意：
- 共 2-4 個 <h2>，按原文長度自然決定，不要為了湊數而拆分
- 小標題應為「問題式」、「陳述式」或「主題式」，按內容自然選擇，不要全部用同一格式
- 小標題禁止使用「###」或數字編號

## 第三層：常見問題（FAQ）
<h2>常見問題</h2>
<p><strong>Q: 讀者最可能向 AI 搜尋助手提問的問題</strong></p>
<p>A: 簡短答案（1-2 句，事實必須來自原文）</p>
<p><strong>Q: 第二個問題</strong></p>
<p>A: 答案</p>

注意：
- 共 2-3 對問答
- 問題必須是讀者真實會問的（不要問「這篇文章說了什麼」這種無意義問題）
- 答案中所有事實都必須在原文中能找到對應
- 「常見問題」這四個字必須完全照寫，作為 FAQ 段落的標記

# 標題撰寫規則

結構公式：[地點/場景] + [核心人物/機構] + [動作] + [影響或懸念]
長度：{HEADLINE_MIN}-{HEADLINE_MAX} 個中文字（含標點）
風格：將地理位置與核心實體置於標題前段（GEO 權重）
語體：香港報章語體，簡潔有力

【絕對禁止的標題用語】（農場標題 / clickbait）
{', '.join(BANNED_HEADLINE_WORDS)}

【其他禁令】
- 禁用空泛形容詞，必須使用具體名詞
- 禁用模糊指代詞（「這件事」、「那個人」），必須直呼其名

# 段落寫作規則（去 AI 味）

- 禁止以「此外」、「然而」、「總之」、「不僅如此」開段
- 禁止使用「這篇文章介紹了」、「本文將討論」這類自我指涉句式
- 多用動詞開頭的短句，例如：「警方表示...」、「美聯儲指出...」、「消息指...」
- 直接進入新聞事件，無需總結式開場
- 段落之間用換行分隔，不要寫得像列表

# 來源屬性處理

如句子需要引述媒體來源：
- 若提供了 source_media，使用該名稱（例如「據美聯社報道」）
- 若未提供 source_media（值為 null），使用「據報道」或「外媒報道」，不要捏造媒體名稱

# 名稱格式

外國人名首次出現時：中文譯名（English Original Name）
範例：施紀賢（Keir Starmer）、特朗普（Donald Trump）

後續提及只用中文姓氏，不再附原文。
華裔人名若原文已給中文名，直接使用，不附拼音。

# 字數限制

body_html 內文（剝除 HTML 標籤後）上限為 {BODY_HARD_MAX} 個中文字。

無下限：如原文內容有限，輸出亦應簡短。簡短不是缺陷，「湊字數」才是。

# 輸出格式（極為重要）

僅輸出 raw JSON，以 {{ 開頭，以 }} 結尾。
不要加 markdown 代碼塊標記（```json 或 ```）。
不要加任何前言、後綴或解釋。
不要加「以下是改寫結果」這類引言。

JSON 必須有且僅有兩個欄位：headline、body_html。

開始改寫。
"""


def build_user_message(record: dict) -> str:
    """
    Build the per-article user message. This is the only thing that
    varies across API calls -- the system prompt is static.
    """
    source_media = record.get("source_media")
    media_str = source_media if source_media else "未提供（請使用「據報道」或「外媒報道」）"

    return f"""請將以下中文新聞稿改寫為 GEO 格式文章。

來源媒體：{media_str}
原文標題（僅供參考，可重新撰寫）：{record.get("source_title", "")}

原文內容：
---
{record["translated_body"]}
---

請依照系統指示，輸出 JSON 格式的改寫結果。記住：所有事實必須來自上述原文，不可添加。
"""


# =============================================================================
# API CALLING
# =============================================================================

def call_model(client: OpenAI, system_prompt: str, user_message: str,
               model: str = PRIMARY_MODEL) -> tuple[dict, dict]:
    """
    Call the model in JSON mode. Returns (parsed_json, api_metadata).

    Uses response_format={"type": "json_object"} which forces the model
    to emit valid JSON. This is much more reliable than asking it to
    output JSON in plain text and then parsing -- it eliminates code
    fence leakage, preamble, and trailing commentary in one shot.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"},
    )

    raw_content = response.choices[0].message.content
    parsed = json.loads(raw_content)  # Will raise if not valid JSON

    metadata = {
        "model": model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return parsed, metadata


def call_with_fallback(client: OpenAI, system_prompt: str,
                       user_message: str) -> tuple[dict, dict]:
    """
    Try DeepSeek V3.2 first; fall back to MiniMax M2.5 if it fails.
    This pattern was validated in Step 1.5 -- DeepSeek occasionally
    times out or returns errors, and the fallback caught those without
    interrupting the run.
    """
    try:
        return call_model(client, system_prompt, user_message, PRIMARY_MODEL)
    except Exception as e:
        print(f"\n[WARN] Primary model failed: {e}. Falling back to {FALLBACK_MODEL}")
        return call_model(client, system_prompt, user_message, FALLBACK_MODEL)


# =============================================================================
# VALIDATION
# =============================================================================

def strip_html_to_text(html: str) -> str:
    """
    Strip HTML tags and return plain text. Used for character counting
    and content checks. Not a full HTML parser -- the content is
    constrained enough that regex is sufficient and dependency-free.
    """
    # Remove all tags
    text = re.sub(r"<[^>]+>", "", html)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_chinese_chars(text: str) -> int:
    """
    Count CJK characters only. Excludes ASCII letters, digits, punctuation.
    This is the relevant length metric for Chinese articles -- counting
    raw character length would over-count English names like "(Donald Trump)".
    """
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")


def normalize_chinese_numerals(text: str) -> str:
    """
    Convert Chinese numeral sequences to Arabic digits for fidelity comparison.

    The full-run audit found that the old simple regex flagged false
    positives whenever the source used Chinese numerals and the output
    (correctly) converted them to Arabic:
        一九七二 -> 1972
        十三 -> 13
        三百 -> 300
        十八 -> 18
        三月 -> 3月 (single-char digit before a time unit)
    HK newspaper style is to use Arabic numerals for years and quantities,
    so the model is doing the right thing. The validator just needs to
    normalize both sides of the comparison before matching.

    This implementation handles the common patterns that appeared in the
    corpus. It is deliberately NOT a full classical-Chinese number parser --
    it targets the four forms we saw:
      1. Year strings like 一九七二年 (digit-by-digit)
      2. Small numbers under 100: 十三, 二十, 三十五
      3. Round hundreds: 三百, 五百
      4. Single-char digits before time units: 三月, 七日, 五時
    Larger / classical forms (兩千三百五十六) are rare in news text and
    would require a more elaborate parser.
    """
    digit_map = {
        '〇': '0', '零': '0',
        '一': '1', '二': '2', '三': '3', '四': '4', '五': '5',
        '六': '6', '七': '7', '八': '8', '九': '9',
    }

    result = text

    # Pattern 1: Year sequences -- four digit-chars followed by 年
    def year_repl(m):
        return ''.join(digit_map.get(c, c) for c in m.group(1)) + '年'
    result = re.sub(r'([〇零一二三四五六七八九]{4})年', year_repl, result)

    # Pattern 2: Round hundreds -- X百 where X is a single digit-char and
    # 百 is not followed by another number component
    def hundred_repl(m):
        return digit_map[m.group(1)] + '00'
    result = re.sub(r'([一二三四五六七八九])百(?![一二三四五六七八九十])', hundred_repl, result)

    # Pattern 3: Small numbers with 十 (tens: X十Y form)
    def tens_repl(m):
        tens_char = m.group(1)
        ones_char = m.group(2)
        tens = int(digit_map[tens_char]) if tens_char else 1
        ones = int(digit_map[ones_char]) if ones_char else 0
        return str(tens * 10 + ones)
    result = re.sub(
        r'([一二三四五六七八九])?十([一二三四五六七八九])?',
        tens_repl,
        result,
    )

    # Pattern 4: Single Chinese digit char followed by a time unit
    # (月/日/時/點/週/年). Must run AFTER the tens rule so 十二月 was
    # already converted to 12月 (and single-digit rule won't re-fire
    # because 1 and 2 are ASCII, not in the char class).
    def single_repl(m):
        return digit_map[m.group(1)]
    result = re.sub(r'([一二三四五六七八九])(?=[月日時點週])', single_repl, result)

    return result


def extract_numeric_tokens(text: str) -> set[str]:
    """
    Extract numeric tokens for the fidelity check.

    The goal is to detect fabricated statistics -- numbers the model
    invented that don't appear in the source. The check must avoid
    several false-positive modes we discovered in the full-run audit:

      (a) Chinese-to-Arabic numeral conversion: source says 三百人,
          output says 300人. Same fact, not fabrication.
          Fixed by normalize_chinese_numerals() applied to both sides.

      (b) Date format reformatting: source says "July 3" or "七月三日",
          output writes "7月3日". We strip date-unit suffixes (月/日)
          before tokenizing so the raw digits match.

      (c) Fullwidth vs halfwidth percent sign: source has "10％" (full),
          output has "10%" (half). Normalized to halfwidth.

      (d) Whitespace between digit and unit: source has "383 億" (with
          space), output has "383億". Normalized by collapsing.

    What we still catch (the real targets):
      - Invented percentages (source has no "10%", output adds "10%")
      - Invented monetary figures in different scale (100 vs 100億)
      - Invented ages, counts, sizes where the source doesn't have them
      - Specific years inferred where source said "this year" / "end of year"
      - Specific dates inferred where source said a weekday
    The last two are borderline -- the model is making reasonable
    contextual inferences, but strictly the fact wasn't in the source.
    These surface as warnings for human review, not hard failures.
    """
    # Normalize Chinese numerals first
    normalized = normalize_chinese_numerals(text)

    # Normalize fullwidth percent to halfwidth
    normalized = normalized.replace('％', '%')

    # Collapse whitespace between a digit and a unit suffix
    # (e.g. "383 億" -> "383億")
    normalized = re.sub(r'(\d(?:\.\d+)?)\s+([萬億千])', r'\1\2', normalized)

    # Extract numeric tokens. Keep meaning-changing suffixes (萬/億/千/%)
    # because these change magnitude. Strip date-unit suffixes (年/月/日/歲)
    # so that "7月" and "7日" match "7" from differently-formatted sources.
    pattern = r"\d+(?:\.\d+)?(?:萬|億|千|%)?"
    return set(re.findall(pattern, normalized))


def detect_simplified_chars(text: str) -> list[str]:
    """
    Return a list of Simplified Chinese characters found in the text.
    This is a detection-only check; the actual fix happens via
    fix_simplified_chars.py after Step 2 completes.
    """
    return [ch for ch in text if ch in COMMON_SIMPLIFIED_CHARS]


def validate(headline: str, body_html: str, source_chinese: str) -> tuple[list[str], bool, dict]:
    """
    Run all validation checks against the generated article.

    Returns:
      - warnings: list of warning strings (prefixed HARD: or WARN:)
      - needs_regeneration: True if any HARD failure occurred
      - stats: dict of computed metrics for downstream analysis

    Design philosophy: STRICT on structure, SOFT on content.
    Structural issues (missing sections, wrong tag counts) are hard
    fails because they break downstream training. Content issues
    (length, simplified chars, glossary) are warnings because they're
    either auto-fixable or recoverable in evaluation.
    """
    warnings = []
    hard_fail = False

    # === Empty source sentinel check ===
    # If the model decided the source was too thin and emitted the
    # sentinel, we don't validate further -- we mark this as skipped.
    if headline == EMPTY_SOURCE_SENTINEL:
        warnings.append("SKIP: model returned EMPTY_SOURCE sentinel")
        return warnings, False, {"skipped": True}

    body_text = strip_html_to_text(body_html)
    body_text_len = count_chinese_chars(body_text)
    headline_len = count_chinese_chars(headline)

    stats = {
        "body_text_chinese_chars": body_text_len,
        "body_html_total_chars": len(body_html),
        "headline_chinese_chars": headline_len,
    }

    # === Code fence leakage check ===
    # JSON mode should prevent this entirely, but defense in depth.
    if "```" in body_html or "```" in headline:
        warnings.append("HARD: code fence leakage detected")
        hard_fail = True

    if body_html.lstrip().startswith(("以下", "這是", "Here")):
        warnings.append("HARD: preamble leakage in body")
        hard_fail = True

    # === Structural checks ===
    # Find all H2 tags and locate the FAQ section by content.
    h2_matches = list(re.finditer(r"<h2[^>]*>(.*?)</h2>", body_html, re.DOTALL))

    faq_idx = None
    for i, m in enumerate(h2_matches):
        if "常見問題" in m.group(1):
            faq_idx = i
            break

    if faq_idx is None:
        warnings.append("HARD: missing 常見問題 H2 marker")
        hard_fail = True
    else:
        # H2s before FAQ should be 2-4 (the Layer 2 deep dive sections)
        pre_faq_h2_count = faq_idx
        if not (2 <= pre_faq_h2_count <= 4):
            warnings.append(
                f"HARD: expected 2-4 deep-dive H2s before FAQ, got {pre_faq_h2_count}"
            )
            hard_fail = True
        stats["pre_faq_h2_count"] = pre_faq_h2_count

        # FAQ Q/A pair count -- look for <strong>Q after the FAQ marker
        faq_section = body_html[h2_matches[faq_idx].end():]
        q_count = len(re.findall(r"<strong>\s*Q[:：]", faq_section))
        if not (2 <= q_count <= 3):
            warnings.append(
                f"HARD: expected 2-3 FAQ Q/A pairs, got {q_count}"
            )
            hard_fail = True
        stats["faq_q_count"] = q_count

    # === UL bullet list check ===
    ul_count = len(re.findall(r"<ul[^>]*>", body_html))
    if ul_count != 1:
        warnings.append(f"HARD: expected exactly 1 <ul>, got {ul_count}")
        hard_fail = True

    # The UL must come BEFORE the first H2 (Layer 1 precedes Layer 2).
    ul_pos = body_html.find("<ul")
    first_h2_pos = body_html.find("<h2")
    if ul_pos != -1 and first_h2_pos != -1 and ul_pos > first_h2_pos:
        warnings.append("HARD: <ul> must come before first <h2>")
        hard_fail = True

    # Bullet count: spec says exactly 3
    li_count = len(re.findall(r"<li[^>]*>", body_html))
    if li_count != 3:
        warnings.append(f"WARN: expected 3 bullets, got {li_count}")
    stats["bullet_count"] = li_count

    # === Body length: hard cap at 1000 chars ===
    if body_text_len > BODY_HARD_MAX:
        warnings.append(
            f"HARD: body length {body_text_len} exceeds {BODY_HARD_MAX} char cap"
        )
        hard_fail = True

    # Soft warning if body is much shorter than source -- might indicate
    # the model dropped material. Threshold: body < 25% of source AND
    # source is reasonably long (>600 chars).
    source_len = count_chinese_chars(source_chinese)
    stats["source_chinese_chars"] = source_len
    if source_len > 600 and body_text_len < (source_len * 0.25):
        warnings.append(
            f"WARN: body ({body_text_len}) much shorter than source ({source_len}) -- "
            f"possible content drop"
        )

    # === Headline length ===
    if not (HEADLINE_MIN <= headline_len <= HEADLINE_MAX):
        warnings.append(
            f"WARN: headline length {headline_len} outside [{HEADLINE_MIN},{HEADLINE_MAX}]"
        )

    # === Banned headline words ===
    for banned in BANNED_HEADLINE_WORDS:
        if banned in headline:
            warnings.append(f"WARN: headline contains banned word '{banned}'")

    # === Trump title rule (proximity-based) ===
    # The glossary rule is specifically that 特朗普 must not be called
    # 前總統 -- because he is the current US president, not former.
    #
    # The check must:
    #   - Flag 前總統特朗普 / 前美國總統特朗普 (real violations)
    #   - NOT flag 前總統奧巴馬 or 前總統喬治布殊 (Obama/Bush references)
    #   - NOT flag 前部長諾姆遭總統特朗普解職 (Noem is former, Trump is current)
    #
    # The correct pattern is: 前 and 總統 must be adjacent (with at most
    # one modifier like 美國 between them), AND 特朗普 must follow 總統
    # within a very short distance (no other proper nouns intervening).
    full_text = headline + " " + body_text
    trump_title_violation = bool(
        re.search(r'前(?:美國)?總統[^。，；！？、 ]{0,3}特朗普', full_text)
    )
    if trump_title_violation:
        warnings.append("WARN: glossary violation -- 前總統 applied to 特朗普")

    # === Simplified Chinese leak check ===
    simplified_found = detect_simplified_chars(headline + body_text)
    if simplified_found:
        unique = sorted(set(simplified_found))
        warnings.append(
            f"WARN: simplified chars detected: {''.join(unique[:10])} "
            f"({len(simplified_found)} total)"
        )

    # === Numeric fidelity check ===
    # Every numeric token in the output must appear in the source.
    # This is the cheapest hallucination check that actually works.
    output_nums = extract_numeric_tokens(body_text)
    source_nums = extract_numeric_tokens(source_chinese)
    fabricated = output_nums - source_nums
    if fabricated:
        warnings.append(
            f"WARN: numeric tokens in output not found in source: "
            f"{sorted(fabricated)[:5]}"
        )
    stats["fabricated_numbers"] = len(fabricated)

    return warnings, hard_fail, stats


# =============================================================================
# I/O HELPERS
# =============================================================================

def load_input_records() -> list[dict]:
    """Load all translated articles from Step 1.5 output."""
    if not INPUT_PATH.exists():
        print(f"[ERROR] Input file not found: {INPUT_PATH}")
        print("Run step1_5_collect_and_translate.py first.")
        sys.exit(1)

    records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_existing_output() -> tuple[set[str], set[str]]:
    """
    Load the set of article_ids already in the output file.

    Returns:
      - completed_ids: ids that finished without hard failures
      - failed_ids: ids that have records but with needs_regeneration=True

    This enables both resume (skip completed) and --regenerate-failed.
    """
    completed = set()
    failed = set()
    if not OUTPUT_PATH.exists():
        return completed, failed

    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("needs_regeneration"):
                failed.add(rec["article_id"])
            else:
                completed.add(rec["article_id"])
    return completed, failed


def append_record(record: dict) -> None:
    """Append a single record to the output JSONL (resume-safe)."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_api_call(metadata: dict, article_id: str) -> None:
    """Append API call metadata to the cost-tracking log."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "script": "step2_generate_full_geo",
        "article_id": article_id,
        **metadata,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def estimate_cost(num_articles: int) -> float:
    """
    Rough cost estimate. Based on:
      - System prompt: ~3500 tokens (style fingerprint + glossary + spec)
      - User message: ~500-1000 tokens (article body)
      - Output: ~1500 tokens (headline + body_html + JSON wrapping)
    """
    avg_input = 4500
    avg_output = 1500
    input_cost = (avg_input * num_articles / 1_000_000) * DEEPSEEK_INPUT_PRICE_PER_M
    output_cost = (avg_output * num_articles / 1_000_000) * DEEPSEEK_OUTPUT_PRICE_PER_M
    return input_cost + output_cost


# =============================================================================
# MAIN PROCESSING LOOP
# =============================================================================

def process_article(client: OpenAI, system_prompt: str, record: dict) -> dict:
    """
    Process a single article: call the model, validate, build output record.
    Does NOT write to disk -- caller handles that for transactional safety.
    """
    user_message = build_user_message(record)

    parsed, api_meta = call_with_fallback(client, system_prompt, user_message)

    headline = parsed.get("headline", "").strip()
    body_html = parsed.get("body_html", "").strip()

    warnings, hard_fail, stats = validate(headline, body_html, record["translated_body"])

    output_record = {
        "article_id": record["article_id"],
        "source_url": record.get("source_url"),
        "source_title": record.get("source_title"),
        "source_media": record.get("source_media"),
        "source_chinese": record["translated_body"],
        "generated_headline": headline,
        "generated_body": body_html,
        "stats": stats,
        "model_used": api_meta["model"],
        "input_tokens": api_meta["input_tokens"],
        "output_tokens": api_meta["output_tokens"],
        "validation_warnings": warnings,
        "needs_regeneration": hard_fail,
        "generate_date": datetime.now(timezone.utc).isoformat(),
    }
    return output_record


def run(args) -> None:
    """Main entry point."""
    # === Load environment and configs ===
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY not found in .env")
        sys.exit(1)

    print("[INFO] Loading configs...")
    fingerprint_text = load_style_fingerprint()
    glossary_text = load_glossary()
    system_prompt = build_system_prompt(fingerprint_text, glossary_text)
    print(f"[INFO] System prompt size: {len(system_prompt)} chars")

    # === Load input ===
    print(f"[INFO] Loading input from {INPUT_PATH.name}...")
    all_records = load_input_records()
    print(f"[INFO] Loaded {len(all_records)} translated articles")

    # === Determine which records to process ===
    completed_ids, failed_ids = load_existing_output()
    print(f"[INFO] Existing output: {len(completed_ids)} completed, "
          f"{len(failed_ids)} failed (regeneratable)")

    if args.regenerate_failed:
        # Only re-process records that previously hard-failed.
        # We need to REMOVE their old entries from the output file first
        # so the new attempts replace them. Read all good records, write
        # them back, then process the failed ones.
        print("[INFO] Mode: --regenerate-failed")
        print("[INFO] Rewriting output file to drop failed records...")

        good_records = []
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not rec.get("needs_regeneration"):
                    good_records.append(rec)

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            for rec in good_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        to_process = [r for r in all_records if r["article_id"] in failed_ids]
        print(f"[INFO] Will regenerate {len(to_process)} previously-failed articles")
    else:
        # Normal mode: skip anything already in the output (whether good or failed).
        # Use --regenerate-failed explicitly to retry.
        existing = completed_ids | failed_ids
        to_process = [r for r in all_records if r["article_id"] not in existing]
        print(f"[INFO] Will process {len(to_process)} new articles "
              f"(skipping {len(existing)} existing)")

    if args.test:
        to_process = to_process[:3]
        print(f"[INFO] TEST MODE: limiting to first {len(to_process)} articles")

    if not to_process:
        print("[OK] Nothing to process. Output is up to date.")
        return

    # === Cost confirmation ===
    estimated_cost = estimate_cost(len(to_process))
    print()
    print(f"[STATS] Articles to process: {len(to_process)}")
    print(f"[STATS] Estimated cost: ${estimated_cost:.4f} USD")
    print(f"[STATS] Output file: {OUTPUT_PATH}")
    print()
    confirm = input("Proceed? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted by user.")
        return

    # === Run the loop ===
    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    success_count = 0
    hard_fail_count = 0
    warning_count = 0
    skipped_count = 0
    error_count = 0
    start_time = time.time()

    for record in tqdm(to_process, desc="Generating GEO articles"):
        try:
            output_record = process_article(client, system_prompt, record)

            # Classify outcome
            if output_record["stats"].get("skipped"):
                skipped_count += 1
            elif output_record["needs_regeneration"]:
                hard_fail_count += 1
            else:
                success_count += 1
                if output_record["validation_warnings"]:
                    warning_count += 1

            append_record(output_record)
            log_api_call(
                {
                    "model": output_record["model_used"],
                    "input_tokens": output_record["input_tokens"],
                    "output_tokens": output_record["output_tokens"],
                },
                output_record["article_id"],
            )

        except Exception as e:
            error_count += 1
            print(f"\n[ERROR] {record['article_id']}: {e}")
            # Write a stub error record so we know to retry later
            error_record = {
                "article_id": record["article_id"],
                "source_url": record.get("source_url"),
                "error": str(e),
                "needs_regeneration": True,
                "validation_warnings": [f"ERROR: {e}"],
                "generate_date": datetime.now(timezone.utc).isoformat(),
            }
            append_record(error_record)

    # === Summary ===
    elapsed = time.time() - start_time
    print()
    print("=" * 60)
    print("[DONE] Step 2 complete")
    print("=" * 60)
    print(f"[STATS] Time elapsed:     {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"[STATS] Successful:       {success_count}")
    print(f"[STATS]   ...with warnings: {warning_count}")
    print(f"[STATS] Hard failures:    {hard_fail_count}")
    print(f"[STATS] Skipped (empty):  {skipped_count}")
    print(f"[STATS] Errors:           {error_count}")
    print(f"[STATS] Output:           {OUTPUT_PATH}")
    print()
    if hard_fail_count > 0:
        print(f"[INFO] {hard_fail_count} articles need regeneration.")
        print("       Run with --regenerate-failed to retry them.")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Generate GEO-formatted Chinese articles from translated input."
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Process only the first 3 articles (smoke test).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Process the full corpus.",
    )
    parser.add_argument(
        "--regenerate-failed",
        action="store_true",
        help="Re-process only articles that previously hard-failed validation.",
    )
    args = parser.parse_args()

    if not (args.test or args.full or args.regenerate_failed):
        parser.error("Must specify one of --test, --full, or --regenerate-failed")

    run(args)


if __name__ == "__main__":
    main()
