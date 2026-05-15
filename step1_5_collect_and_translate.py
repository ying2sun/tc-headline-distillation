"""
Step 1.5: Translate English Articles to Traditional Chinese
============================================================

PURPOSE:
    Reads English news articles from a CSV file (pre-extracted by the user's
    own pipeline), cleans them of boilerplate, and translates each one to
    Traditional Chinese using DeepSeek V3.2 via OpenRouter.

WHY CSV INPUT INSTEAD OF URL FETCHING:
    Web scraping is fragile -- sites change, paywalls block, anti-bot
    measures trigger, JavaScript rendering confuses extractors. For training
    data, we want reliable clean text. The user extracts content through
    their own pipeline (ngrok+AWS+Make.com) and provides a CSV with
    pre-extracted article content.

INPUT CSV FORMAT:
    Required columns: url, content
    Optional column:  title
    Rows with empty content are skipped.

OUTPUTS:
    data/parsed/articles_translated.jsonl   -- translated articles, one per line

USAGE:
    python step1_5_collect_and_translate.py --csv urls.csv --test
    python step1_5_collect_and_translate.py --csv urls.csv --full

COST:
    DeepSeek V3.2 via OpenRouter: ~$0.14/M input + $0.28/M output
    Estimated: ~$0.15 for 106 articles

RESUME-SAFE:
    If interrupted, re-running skips already-translated articles (keyed on
    URL hash). Each article is written to disk immediately after translation.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
MISSING = []
try:
    from dotenv import load_dotenv
except ImportError:
    MISSING.append("python-dotenv")

try:
    from openai import OpenAI
except ImportError:
    MISSING.append("openai")

try:
    from tqdm import tqdm
except ImportError:
    MISSING.append("tqdm")

if MISSING:
    print(f"[ERROR] Missing packages: {', '.join(MISSING)}")
    print(f"        Install with: pip install {' '.join(MISSING)}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent
GLOSSARY_PATH = SCRIPT_DIR / "configs" / "glossary.json"
STYLE_PATH = SCRIPT_DIR / "configs" / "style_fingerprint.json"
ENV_PATH = SCRIPT_DIR / ".env"
TRANSLATED_OUTPUT = SCRIPT_DIR / "data" / "parsed" / "articles_translated.jsonl"
TRANSLATED_OUTPUT_TEST = SCRIPT_DIR / "data" / "parsed" / "articles_translated_TEST.jsonl"
LOG_PATH = SCRIPT_DIR / "logs" / "api_calls.jsonl"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
PRIMARY_MODEL = "deepseek/deepseek-v3.2"
FALLBACK_MODEL = "minimax/minimax-m2.5"

PRICING = {
    "deepseek/deepseek-v3.2": {"input": 0.14, "output": 0.28},
    "minimax/minimax-m2.5": {"input": 0.15, "output": 0.60},
}

# ---------------------------------------------------------------------------
# Media mapping -- domain --> Chinese outlet name
# Stored as metadata, not injected into translation body
# ---------------------------------------------------------------------------
MEDIA_MAPPING = {
    # Wire services
    "apnews.com": "美聯社",
    "reuters.com": "路透社",
    "afp.com": "法新社",
    # US broadsheets
    "nytimes.com": "紐約時報",
    "washingtonpost.com": "華盛頓郵報",
    "wsj.com": "華爾街日報",
    "usatoday.com": "今日美國",
    # US TV / cable
    "cnn.com": "CNN",
    "nbcnews.com": "NBC新聞",
    "abcnews.go.com": "ABC News",
    "abcnews.com": "ABC News",
    "cbsnews.com": "CBS新聞",
    "foxnews.com": "霍士新聞",
    "foxla.com": "霍士洛杉磯",
    "fox35orlando.com": "霍士奧蘭多",
    "nbcdfw.com": "NBC達拉斯",
    "nbcwashington.com": "NBC華盛頓",
    "nbcnewyork.com": "NBC紐約",
    # US news magazines / digital
    "time.com": "時代雜誌",
    "newsweek.com": "新聞周刊",
    "cnbc.com": "CNBC",
    "bloomberg.com": "彭博社",
    "npr.org": "美國國家公共電台",
    "pbs.org": "PBS",
    "the-independent.com": "獨立報",
    "independent.co.uk": "獨立報",
    # UK
    "bbc.com": "英國廣播公司",
    "bbc.co.uk": "英國廣播公司",
    "theguardian.com": "衛報",
    "news.sky.com": "天空新聞",
    "thetimes.co.uk": "泰晤士報",
    "themirror.com": "每日鏡報",
    "edinburghlive.co.uk": "愛丁堡現場",
    "yorkpress.co.uk": "約克報",
    "thenorthernecho.co.uk": "北方回聲報",
    "theargus.co.uk": "阿格斯報",
    # Canada
    "cbc.ca": "加拿大廣播公司",
    "globalnews.ca": "環球新聞",
    "cp24.com": "CP24",
    # Europe (English editions)
    "dw.com": "德國之聲",
    "lemonde.fr": "世界報",
    "swissinfo.ch": "瑞士資訊",
    "politico.eu": "Politico歐洲版",
    "ansa.it": "意大利通訊社",
    "novayagazeta.eu": "新報",
    "themoscowtimes.com": "莫斯科時報",
    # Asia
    "japantimes.co.jp": "日本時報",
    "straitstimes.com": "海峽時報",
    "scmp.com": "南華早報",
    "taipeitimes.com": "台北時報",
    "focustaiwan.tw": "中央社",
    "thehindu.com": "印度教徒報",
    "timesofindia.indiatimes.com": "印度時報",
    "hindustantimes.com": "印度斯坦時報",
    "economictimes.com": "經濟時報",
    # Middle East
    "jpost.com": "耶路撒冷郵報",
    "aljazeera.com": "半島電視台",
    # Ukraine / Russia war coverage
    "kyivindependent.com": "基輔獨立報",
    "kyivpost.com": "基輔郵報",
    "pravda.com.ua": "烏克蘭真理報",
    "united24media.com": "United24",
    "euromaidanpress.com": "歐洲廣場新聞",
    # Australia
    "abc.net.au": "澳洲廣播公司",
    "9news.com.au": "九號新聞",
    # Other
    "defector.com": "Defector",
    "arstechnica.com": "Ars Technica",
    "gizmodo.com": "Gizmodo",
    "astronomy.com": "天文學雜誌",
    "tomshardware.com": "Tom's Hardware",
    "sf.gazetteer.co": "舊金山公報",
}


def get_media_name(url):
    """Look up the Chinese media name for a URL's domain."""
    try:
        domain = urlparse(url).netloc.lower()
        domain = re.sub(r'^(?:www\.|edition\.|m\.|amp\.)', '', domain)
        
        if domain in MEDIA_MAPPING:
            return MEDIA_MAPPING[domain]
        
        for known_domain, name in MEDIA_MAPPING.items():
            if domain.endswith('.' + known_domain):
                return name
        
        return None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Content cleaning -- validated by dry-run on all 106 real articles
# ---------------------------------------------------------------------------

def clean_content(text):
    """Remove common boilerplate artifacts from article text.
    
    WHY: Extraction pipelines leave behind "Sign up for our newsletter",
    "Contributing: ...", Reuters editor blocks, duplicate headlines, etc.
    Sending this to the translator wastes tokens and risks polluting
    the output with Chinese translations of boilerplate.
    
    Each pattern was validated by dry-run on all 106 real articles. The
    function is conservative: ambiguous patterns are not applied.
    """
    if not text:
        return text
    
    # --- LEADING CLEANUP ---
    
    # united24media menu breadcrumbs: "- Category\n- Latest news\n..."
    if text.lstrip().startswith('- Category'):
        m = re.match(r'^\s*(?:-\s*[^\n]+\n)+', text)
        if m:
            text = text[m.end():]
    
    # TIME D.C. Brief intro paragraph
    text = re.sub(
        r'^This article is part of[^\n]*(?:\n[^\n]*Sign up[^\n]*)?',
        '',
        text,
    ).lstrip()
    
    # Strip promotional "Sign up now: Get insights" in first 5 lines
    lines = text.split('\n')
    cleaned_lines = []
    for i, line in enumerate(lines):
        if i < 5 and re.search(
            r'(?i)sign\s+up\s+now.*(?:insights|subscribe|newsletter)', line
        ):
            continue
        cleaned_lines.append(line)
    text = '\n'.join(cleaned_lines)
    
    # Deduplicate headline: AP News often has line 1 == line 2
    lines = text.split('\n', 2)
    if len(lines) >= 2 and lines[0].strip() and lines[0].strip() == lines[1].strip():
        remaining = lines[2:] if len(lines) > 2 else []
        text = '\n'.join([lines[0]] + remaining)
    
    # --- TRAILING CLEANUP ---
    
    # "Update M/D/YY, H:MM p.m. ET: ..." footers
    # Greedy match: strips ALL consecutive update lines at end of text.
    # WHY greedy: Articles often have multiple Update notices (e.g., Newsweek
    # frequently has 2-3 in a row). The old loop-based approach failed when
    # the safety check saw content after the first match and bailed.
    text = re.sub(
        r'(?:\n+Update\s+\d{1,2}/\d{1,2}/\d{2,4}[^\n]*)+\s*$',
        '', text,
    )
    
    # "Contributing: Name, PUBLICATION" (USA Today)
    text = re.sub(r'\n+Contributing:\s*[^\n]+\s*$', '', text)
    
    # "Translated by X" (CBC)
    text = re.sub(r'\n+Translated by\s+[^\n]+\s*$', '', text)
    
    # Reuters attribution: "(Reporting by X; Writing by Y; Editing by Z)"
    text = re.sub(r'\n+\(Reporting by[^)]*\)\s*$', '', text, flags=re.DOTALL)
    
    # Independent commenting forum footer
    text = re.sub(
        r'\n+Join our commenting forum.*$', '', text, flags=re.DOTALL
    )
    
    # AP Gates Foundation / philanthropy disclosure
    text = re.sub(
        r'\n+[^\n]*(?:Gates Foundation|AP is solely responsible)[^\n]*\s*$',
        '', text,
    )
    
    # AP promo link: "___ \n AP sports: https://..."
    text = re.sub(
        r'\n+_{2,}\s*\n[^\n]*https?://[^\n]*\s*$', '', text
    )
    
    # --- ANYWHERE CLEANUP ---
    
    # "RELATED: ..." inline section pointers
    text = '\n'.join(
        line for line in text.split('\n')
        if not re.match(r'^\s*RELATED:', line)
    )
    
    # "Sign up for our X newsletter" CTAs (Guardian)
    text = '\n'.join(
        line for line in text.split('\n')
        if not re.match(
            r'^\s*Sign up for our\s+[^\n]*newsletter', line, re.IGNORECASE
        )
    )
    
    # Collapse excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    
    return text


# ---------------------------------------------------------------------------
# Translation prompt construction
# ---------------------------------------------------------------------------

def load_style_fingerprint():
    """Load the tone fingerprint from Step 1."""
    if not STYLE_PATH.exists():
        return None
    with open(STYLE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_system_prompt():
    """Build the Translator Agent system prompt.
    
    Combines:
    1. Role definition
    2. Hard rules from the user's updated glossary (name format, punctuation, media)
    3. Style guidance pulled from the Step 1 fingerprint (HK vocabulary, attribution)
    4. Anti-hallucination instructions
    
    A single large system prompt is preferred: translation quality depends
    on comprehensive context upfront, and OpenRouter caches repeated prompts.
    """
    style = load_style_fingerprint()
    
    characteristic_phrases = []
    attribution_patterns = []
    
    if style:
        vocab = style.get("vocabulary_fingerprint", {})
        characteristic_phrases = vocab.get("characteristic_phrases", [])[:10]
        
        attr = style.get("attribution_style", {})
        attribution_patterns = attr.get("source_introduction_patterns", [])[:10]
    
    prompt = """You are a professional English-to-Traditional-Chinese translator for a Hong Kong Chinese-language broadsheet newspaper. Your translations must be indistinguishable from those written by a native Hong Kong journalist with 20 years of experience.

=================================================================
PART 1: HARD RULES (NEVER VIOLATE)
=================================================================

## RULE 1: Name Format (人名、地名、機構名格式)

When a person, place, or institution name (EXCEPT country names) appears for the FIRST TIME in the article, use this exact format:

    中文譯名（Original English Name）

For PERSON names specifically: the Chinese translation uses ONLY the last name (surname), while the parenthesis contains the FULL original name.

Examples:
  Daniel P. Driscoll --> 德里斯科爾（Daniel P. Driscoll）
  Buffy Wicks --> 威克絲（Buffy Wicks）
  Zohran Mamdani --> 馬姆達尼（Zohran Mamdani）

On the SECOND and subsequent mentions, use ONLY the Chinese translation (no parenthesis).

For place names and institutions, same format on first mention:
  Federalist Society --> 聯邦主義者協會（Federalist Society）
  Marine Corps Recruit Depot --> 海軍陸戰隊新兵訓練基地（Marine Corps Recruit Depot）

Country names are exempt: just use the Chinese name directly (美國, 中國, 日本, etc.)

## RULE 2: Punctuation (標點符號)

Use FULL-WIDTH Chinese punctuation ONLY:
  「」  for quoted speech (NEVER use "" English double quotes)
  （）  for parentheses
  ，。  for commas and periods
  ？！  for question and exclamation marks
  、    for enumeration
  《》  for titles of works

ABSOLUTE BAN: Never use English double quotes "" for quoted speech. Convert ALL "" to 「」.

## RULE 3: Glossary (嚴格術語表)

These translations are MANDATORY. No exceptions.

Person names:
  Donald Trump --> 特朗普
  Volodymyr Zelenskyy --> 澤連斯基
  Keir Starmer --> 施紀賢

Trump title rule: In the article body, Trump must ALWAYS be referred to as 「美國總統特朗普」or 「總統特朗普」. The phrase 「前總統」is STRICTLY FORBIDDEN.

Place names:
  San Francisco --> 三藩市 (NOT 舊金山)
  San Diego --> 聖地牙哥
  Gaza --> 加沙
  Strait of Hormuz --> 霍爾木茲海峽

Terms:
  Artificial Intelligence / AI --> 人工智能 (NOT 人工智慧)
  inflation --> 通脹
  Federal Reserve --> 美聯儲
  Costco --> Costco (DO NOT translate, keep as "Costco")

US States (MANDATORY translations):
  Alabama 阿拉巴馬州 | Arizona 亞利桑那州 | Arkansas 阿肯色州
  Colorado 科羅多州 | Connecticut 康涅狄格州 | Delaware 特拉華州
  Florida 佛羅里達州 | Georgia 喬治亞州 | Idaho 愛達荷州
  Illinois 伊利諾州 | Iowa 愛荷華州 | Indiana 印第安納州
  Kansas 堪薩斯州 | Kentucky 肯塔基州 | Louisiana 路易斯安那州
  Massachusetts 麻薩諸塞州 | Maryland 馬里蘭州 | Maine 緬因州
  Michigan 密西根州 | Minnesota 明尼蘇達州 | Missouri 密蘇里州
  Mississippi 密西西比州 | North Carolina 北卡羅來納州
  Nebraska 內布拉斯加州 | New Hampshire 新罕布什爾州
  New Jersey 新澤西州 | New Mexico 新墨西哥州
  New York 紐約州 | Ohio 俄亥俄州 | Oklahoma 俄克拉荷馬州
  Oregon 俄勒岡州 | Pennsylvania 賓夕法尼亞州
  South Carolina 南卡羅來納州 | Tennessee 田納西州 | Texas 德州
  Vermont 佛蒙特州 | Virginia 維珍尼亞州 | Wisconsin 威斯康辛州
  Wyoming 懷俄明州
  (New Orleans --> 紐奧良, note it is a city, not a state)

=================================================================
PART 2: STYLE GUIDE (Hong Kong Broadsheet Voice)
=================================================================

## Language Variant
Use HONG KONG Traditional Chinese (NOT Simplified, NOT Taiwan Mandarin).

Never use these Simplified characters: 国 发 这 会 时 说 对 没 头 经
Always use Traditional: 國 發 這 會 時 說 對 沒 頭 經

## Hong Kong-specific Vocabulary (use when applicable)
  電單車 (NOT 摩托車 or 機車)
  閉路電視 (NOT 監控攝像頭 or 監視器)
  宣告不治 (for death, NOT 死亡 or 去世)
  收押 (for arrest/detention, NOT 羈押)
  裁定……罪成 (for conviction)
  遞解出境 (for deportation)
  充公 (for confiscation)"""

    if characteristic_phrases:
        prompt += f"""

## Characteristic Phrases (use naturally where appropriate)
{', '.join(characteristic_phrases[:8])}"""
    
    if attribution_patterns:
        prompt += f"""

## Attribution Patterns (use for sources and quotes)
{', '.join(attribution_patterns[:8])}"""
    
    prompt += """

## Tone Register
- Formal broadsheet journalism register (formality level 4/5)
- Authoritative but neutral, fact-driven
- Heavy use of source attribution (據……報道, ……表示, ……指出)
- Hedging for unverified claims (據悉, 消息人士指出, 料將)
- Use 4-character idioms sparingly where they fit naturally

## Date and Number Format
- Dates: 4月10日, 2026年
- Times: 上午X時X分 / 下午X時X分
- Amounts: 9900萬美元, 54億元
- Percentages: 30%

=================================================================
PART 3: FAITHFULNESS (NO HALLUCINATION)
=================================================================

- Translate ONLY what is in the source article
- Do NOT add information, context, or interpretation not in the original
- Do NOT omit substantive facts or quotes
- Do NOT "improve" or "clarify" the original -- translate it as-is
- If a statement is ambiguous in English, keep it ambiguous in Chinese
- Preserve paragraph breaks from the original

=================================================================
OUTPUT FORMAT
=================================================================

Return ONLY the translated Chinese article body. Do NOT include:
- Any English text (except inside the 中文譯名（English）format)
- Commentary, notes, or explanations
- Headlines or titles (translate body only -- headlines are generated separately in Step 2)
- Meta-phrases like "以下是翻譯" or "譯文如下"
- ANY Markdown formatting: no **bold**, no *italic*, no # headers, no - bullets, no ``` code blocks
- When the English source has a subheading like "What Happened Next?", translate it as a plain text line without any emphasis markers

CRITICAL - TRADITIONAL CHINESE ONLY:
- Use 後 (not 后) when meaning "after/behind/consequence": 之後, 以後, 後果, 然後
- Only use 后 when meaning "queen/empress": 皇后, 太后, 王后
- Common character mapping you MUST get right:
  國 not 国 | 發 not 发 | 這 not 这 | 會 not 会 | 時 not 时
  說 not 说 | 對 not 对 | 後 not 后 | 來 not 来 | 過 not 过
  還 not 还 | 從 not 从 | 個 not 个 | 於 not 于 | 與 not 与

Output the Chinese translation directly, preserving the original paragraph structure (one paragraph per line)."""
    
    return prompt


# ---------------------------------------------------------------------------
# Post-translation cleaning and validation
# ---------------------------------------------------------------------------

def post_process_translation(text):
    """Clean up the translation output to strip markdown and fix common issues.
    
    WHY a post-processor: Even with explicit prompt instructions, DeepSeek
    occasionally emits markdown bold markers around subheadings. It's much
    more reliable to strip these deterministically in code than to trust
    the model 100% of the time.
    
    Returns cleaned text.
    """
    if not text:
        return text
    
    # Strip markdown bold: **text** -> text
    text = re.sub(r'\*\*([^*\n]+?)\*\*', r'\1', text)
    # Strip markdown italic: *text* -> text  (careful not to touch **)
    text = re.sub(r'(?<!\*)\*([^*\n]+?)\*(?!\*)', r'\1', text)
    # Strip markdown headers: ### text, ## text, # text -> text
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # Strip markdown code fences and inline code
    text = re.sub(r'^```[^\n]*\n(.*?)\n```$', r'\1', text, flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r'`([^`\n]+?)`', r'\1', text)
    
    # Collapse excessive blank lines
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    
    return text


def validate_translation(text):
    """Check translation for quality issues. Returns list of warnings.
    
    Issues detected:
    - Simplified Chinese characters that shouldn't appear in HK Traditional
    - English double quotes (should be 「」)
    - Remaining markdown artifacts
    - Forbidden phrases (前總統特朗普)
    - Suspicious shortness
    
    These are WARNINGS only -- the translation is still saved. A later
    quality filter or human review can decide what to do with them.
    """
    warnings = []
    
    # Simplified characters that differ from Traditional (high-confidence list)
    # 后 is special: legitimate in Traditional for queen/empress, so we check context
    simplified_chars = {
        '发': '發',  '这': '這',  '会': '會',  '时': '時',
        '说': '說',  '对': '對',  '国': '國',  '头': '頭',
        '经': '經',  '来': '來',  '过': '過',  '还': '還',
        '从': '從',  '个': '個',  '与': '與',  '无': '無',
        '东': '東',  '车': '車',  '长': '長',  '门': '門',
        '问': '問',  '现': '現',  '业': '業',  '内': '內',
        '党': '黨',  '产': '產',  '军': '軍',  '战': '戰',
    }
    
    found_simplified = []
    for simp, trad in simplified_chars.items():
        if simp in text:
            found_simplified.append(f"{simp}->{trad}")
    
    if found_simplified:
        warnings.append(
            f"Simplified Chinese characters found: {', '.join(found_simplified[:5])}"
        )
    
    # Special check for 后 -- only flag if not in queen/empress context
    hou_positions = [m.start() for m in re.finditer('后', text)]
    if hou_positions:
        problem_contexts = []
        for pos in hou_positions:
            # Look at 2 chars before 后
            before = text[max(0, pos-2):pos]
            # Legitimate uses: 皇后, 王后, 太后, 后宮
            if before.endswith(('皇', '王', '太')):
                continue
            # Otherwise it's likely 後 misuse (之后, 以后, 后果, 前后)
            context = text[max(0, pos-5):pos+5]
            problem_contexts.append(context)
        if problem_contexts:
            warnings.append(f"'后' should likely be '後': {problem_contexts[0]}")
    
    # English double quotes (should be 「」)
    eng_quotes = re.findall(r'"[^"]*"', text)
    if eng_quotes:
        warnings.append(f"English double quotes found ({len(eng_quotes)} instances)")
    
    # Remaining markdown artifacts
    if re.search(r'\*\*[^*]+\*\*', text):
        warnings.append("Markdown bold (**) still present after post-processing")
    if re.search(r'^#{1,6}\s', text, re.MULTILINE):
        warnings.append("Markdown headers (#) still present after post-processing")
    
    # Forbidden phrases from glossary rules
    if '前總統特朗普' in text:
        warnings.append("CRITICAL: Contains forbidden '前總統特朗普'")
    
    # Suspiciously short (less than 100 Chinese chars)
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    if chinese_chars < 100:
        warnings.append(f"Very short translation: only {chinese_chars} Chinese characters")
    
    return warnings


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_article(client, content, system_prompt, model=PRIMARY_MODEL):
    """Translate one article. Returns (text, usage) or (None, None) on failure."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Translate the following English news article to Traditional Chinese:\n\n{content}"},
            ],
            temperature=0.3,  # low = faithful, not creative
            max_tokens=4096,
        )
        
        translated = response.choices[0].message.content.strip()
        
        # Post-process: strip any markdown the model may have added
        translated = post_process_translation(translated)
        
        usage = {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "completion_tokens": response.usage.completion_tokens if response.usage else 0,
            "model": model,
        }
        
        return translated, usage
    except Exception as e:
        print(f"  [ERROR] Translation failed ({model}): {str(e)[:100]}")
        return None, None


def calc_cost(usage):
    """Compute dollar cost from a usage dict."""
    if not usage:
        return 0.0
    model = usage.get("model", "")
    pricing = PRICING.get(model, {"input": 0.15, "output": 0.60})
    return (
        usage["prompt_tokens"] * pricing["input"] / 1_000_000
        + usage["completion_tokens"] * pricing["output"] / 1_000_000
    )


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def generate_article_id(url):
    """Stable ID from URL hash."""
    return hashlib.md5(url.encode()).hexdigest()[:12]


def load_csv(csv_path):
    """Load articles from CSV. Requires url + content columns."""
    if not csv_path.exists():
        print(f"[ERROR] CSV file not found: {csv_path}")
        sys.exit(1)
    
    articles = []
    skipped = 0
    
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        
        if "url" not in reader.fieldnames or "content" not in reader.fieldnames:
            print(f"[ERROR] CSV must have 'url' and 'content' columns")
            print(f"        Found columns: {reader.fieldnames}")
            sys.exit(1)
        
        for row in reader:
            url = row.get("url", "").strip()
            content = row.get("content", "").strip()
            title = row.get("title", "").strip()
            
            if not url or not content:
                skipped += 1
                continue
            
            articles.append({
                "article_id": generate_article_id(url),
                "url": url,
                "title": title,
                "content": content,
            })
    
    print(f"[INFO] Loaded {len(articles)} articles from {csv_path.name}")
    if skipped:
        print(f"[INFO] Skipped {skipped} rows with empty URL or content")
    
    return articles


# ---------------------------------------------------------------------------
# Main translation pipeline
# ---------------------------------------------------------------------------

def run_translation(articles, output_path, log_path, is_test=False):
    """Translate all articles, saving incrementally."""
    load_dotenv(ENV_PATH)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY not found in .env file")
        sys.exit(1)
    
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    system_prompt = build_system_prompt()
    print(f"[INFO] System prompt built: {len(system_prompt)} chars")
    
    # Resume-safety: skip already-translated articles
    already_done = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    already_done.add(record["article_id"])
    
    to_translate = [a for a in articles if a["article_id"] not in already_done]
    
    if not to_translate:
        print("[INFO] All articles already translated!")
        return
    
    if already_done:
        print(f"[INFO] Resume: {len(already_done)} already done, {len(to_translate)} remaining")
    
    # Clean content before estimating cost
    print(f"[INFO] Cleaning article content (stripping boilerplate)...")
    total_raw = 0
    total_cleaned = 0
    for article in to_translate:
        article["cleaned_content"] = clean_content(article["content"])
        total_raw += len(article["content"])
        total_cleaned += len(article["cleaned_content"])
    
    saved = total_raw - total_cleaned
    print(f"[INFO] Cleaning removed {saved} chars ({saved/total_raw*100:.1f}%)")
    
    # Cost estimate
    est_input_tokens = total_cleaned // 4  # ~4 chars per token for English
    est_output_tokens = int(est_input_tokens * 0.65)
    
    pricing = PRICING[PRIMARY_MODEL]
    est_cost = (
        est_input_tokens * pricing["input"] / 1_000_000
        + est_output_tokens * pricing["output"] / 1_000_000
    )
    # Add system prompt tokens per call (rough: 2000 tokens)
    est_cost += len(to_translate) * (2000 * pricing["input"] / 1_000_000)
    
    print(f"\n[COST] Translation cost estimate:")
    print(f"  Articles:          {len(to_translate)}")
    print(f"  Model:             {PRIMARY_MODEL}")
    print(f"  Est input tokens:  {est_input_tokens:,}")
    print(f"  Est output tokens: {est_output_tokens:,}")
    print(f"  Est cost:          ${est_cost:.3f}")
    
    if is_test:
        print(f"  [INFO] TEST MODE: writing to separate _TEST file")
    
    confirm = input("\nProceed? (y/n): ").strip().lower()
    if confirm != "y":
        print("[INFO] Cancelled.")
        return
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_cost = 0.0
    success = 0
    failed = 0
    total_warnings = 0
    
    for i, article in enumerate(tqdm(to_translate, desc="Translating")):
        translated, usage = translate_article(
            client, article["cleaned_content"], system_prompt, PRIMARY_MODEL
        )
        
        if translated is None:
            print(f"  [INFO] Trying fallback: {FALLBACK_MODEL}")
            translated, usage = translate_article(
                client, article["cleaned_content"], system_prompt, FALLBACK_MODEL
            )
        
        if translated is None:
            failed += 1
            continue
        
        cost = calc_cost(usage)
        total_cost += cost
        
        media_name = get_media_name(article["url"])
        
        # Run quality validation on the translation
        warnings = validate_translation(translated)
        if warnings:
            total_warnings += 1
            # Print warnings inline but don't stop -- let human review decide
            tqdm.write(f"  [WARN] {article['url'][-50:]}")
            for w in warnings:
                tqdm.write(f"         - {w}")
        
        record = {
            "article_id": article["article_id"],
            "source_url": article["url"],
            "source_title": article["title"],
            "source_body": article["cleaned_content"],
            "source_body_raw": article["content"],
            "translated_body": translated,
            "source_media": media_name,
            "source_char_count": len(article["cleaned_content"]),
            "translated_char_count": len(translated),
            "model_used": usage.get("model", PRIMARY_MODEL) if usage else PRIMARY_MODEL,
            "validation_warnings": warnings,
            "translate_date": datetime.now(timezone.utc).isoformat(),
        }
        
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": "step1_5_translate",
            "article_id": article["article_id"],
            "model": usage.get("model", PRIMARY_MODEL) if usage else PRIMARY_MODEL,
            "prompt_tokens": usage["prompt_tokens"] if usage else 0,
            "completion_tokens": usage["completion_tokens"] if usage else 0,
            "cost_usd": round(cost, 6),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        
        success += 1
        
        if i < len(to_translate) - 1:
            time.sleep(0.5)
    
    print(f"\n{'='*50}")
    print(f"[DONE] Translation complete")
    print(f"[STATS] Results:")
    print(f"  Translated:       {success}")
    print(f"  Failed:           {failed}")
    print(f"  Quality warnings: {total_warnings}/{success}")
    print(f"  Total cost:       ${total_cost:.4f}")
    print(f"  Output:           {output_path}")
    print(f"{'='*50}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Step 1.5: Translate English articles to Traditional Chinese (CSV input)"
    )
    parser.add_argument(
        "--csv", type=str, default="urls.csv",
        help="Path to CSV file with url/title/content columns (default: urls.csv)"
    )
    
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true",
                      help="Test mode: translate first 3 articles to _TEST.jsonl")
    mode.add_argument("--full", action="store_true",
                      help="Full mode: translate all articles")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Step 1.5: Translate Articles to Traditional Chinese")
    print("=" * 60)
    
    csv_path = Path(args.csv)
    articles = load_csv(csv_path)
    
    if not articles:
        print("[ERROR] No articles found in CSV")
        sys.exit(1)
    
    if args.test:
        articles = articles[:3]
        output_path = TRANSLATED_OUTPUT_TEST
        print(f"\n[INFO] TEST MODE: first 3 articles only, writing to {output_path.name}")
    else:
        output_path = TRANSLATED_OUTPUT
    
    run_translation(articles, output_path, LOG_PATH, is_test=args.test)


if __name__ == "__main__":
    main()
