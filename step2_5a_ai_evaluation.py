"""
step2_5a_ai_evaluation.py
=========================

Step 2.5a of the TC Headline Distillation pipeline.

WHAT THIS SCRIPT DOES
---------------------
Uses Claude Sonnet 4.6 (via OpenRouter) as an independent AI judge to
score every Step 2 output article on six rubric-anchored criteria. The
goal is to produce a quantitative quality measure of the synthetic
training data BEFORE we use it to fine-tune the Student model.

WHY CLAUDE SONNET 4.6 AS JUDGE
------------------------------
Three reasons:

1. CROSS-FAMILY INDEPENDENCE
   Step 2 generation used DeepSeek V3.2. Using a different model family
   (Anthropic) for evaluation eliminates self-evaluation bias -- LLMs
   tend to score their own outputs ~5-10% higher than independent judges,
   especially on subtle style criteria.

2. DEMONSTRATED COMPETENCE ON THIS CORPUS
   In Step 1, Claude Sonnet 4.6 produced configs/style_fingerprint.json
   from 80 HK newspaper articles. The fingerprint correctly identified
   HK-specific vocabulary (宣告不治, 收押, 電單車), regional distinctions
   (三藩市 vs 舊金山), attribution patterns, and tone variation across
   sections. The same model weights are hit by every API call to the
   same model name, so we know the judge has direct, demonstrated
   capability on this specific task.

3. RUBRIC-FOLLOWING DISCIPLINE
   Frontier Western models are well-validated for rubric-anchored
   scoring tasks (this is the standard LLM-as-judge methodology in
   published research). Claude is specifically good at maintaining
   evaluation criteria without getting seduced by fluent-but-wrong
   outputs.

EVALUATION DESIGN
-----------------
- Six criteria, each scored 1-5 with a one-sentence rationale:
    fidelity (factual accuracy), info_preservation, hk_voice,
    geo_structure, glossary, language_quality
- Plus a holistic would_train_on boolean and free-text concerns field
- Joint scoring: one API call returns all 6 scores simultaneously
  (this produces more internally consistent scores than splitting
  criteria across calls -- judges anchored on whole-article impression
  reason more coherently than judges shown one criterion at a time)
- Score against CHINESE translation (Step 1.5 output) -- that is what
  Step 2 received as input -- with English source provided as a
  reference backstop for sanity-checking translation drift
- Full style_fingerprint.json injected as the HK voice reference
- Full glossary.json injected as the convention reference

WHY ANCHORED RUBRIC AND NOT JUST "SCORE 1-5"
--------------------------------------------
LLM judges given vague scoring instructions produce noisy, uncalibrated
scores. The way to get reliable scores is to give explicit anchor
descriptions for what 1, 3, and 5 mean on each criterion. The judge
interpolates 2 and 4. This is the methodology that makes LLM-as-judge
reproducible. Each rubric anchor in this script was written specifically
for the failure modes we observed in Step 2 (e.g., the fidelity rubric
explicitly distinguishes legitimate Chinese-to-Arabic numeral
normalization from real fact addition).

USAGE
-----
    python step2_5a_ai_evaluation.py --test          # 3 articles
    python step2_5a_ai_evaluation.py --full          # all 106 articles
    python step2_5a_ai_evaluation.py --regenerate    # re-score everything

OUTPUT
------
    data/evaluated/ai_scores.jsonl  (106 records, one per article)

Each record contains: article_id, source_url, the six scores with
rationales, would_train_on, concerns, judge model, token usage,
evaluation timestamp.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from configs.eval_rubric import RUBRIC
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

PROJECT_ROOT = Path(__file__).parent.resolve()
GENERATED_PATH = PROJECT_ROOT / "data" / "synthetic" / "full_geo_articles.jsonl"
TRANSLATED_PATH = PROJECT_ROOT / "data" / "parsed" / "articles_translated.jsonl"
STYLE_PATH = PROJECT_ROOT / "configs" / "style_fingerprint.json"
GLOSSARY_PATH = PROJECT_ROOT / "configs" / "glossary.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluated" / "ai_scores.jsonl"
LOG_PATH = PROJECT_ROOT / "logs" / "api_calls.jsonl"

# Judge model -- Claude Sonnet 4.6 via OpenRouter.
# Cross-family from the DeepSeek generator to avoid self-eval bias.
JUDGE_MODEL = "anthropic/claude-sonnet-4-6"

# Generation parameters for the judge.
# Temperature 0.0 because we want deterministic, reproducible scoring.
# A judge that gives different scores on re-runs is useless for
# quantitative analysis. Determinism beats creativity here.
TEMPERATURE = 0.0
MAX_TOKENS = 2000  # Judge JSON: 6 scores + 6 rationales + concerns ~600 tokens

# Pricing (USD per 1M tokens) for Claude Sonnet 4.6 via OpenRouter.
# Approximate -- check OpenRouter for exact current pricing before runs.
CLAUDE_INPUT_PRICE_PER_M = 3.00
CLAUDE_OUTPUT_PRICE_PER_M = 15.00


# =============================================================================
# CONFIG LOADING
# =============================================================================

def load_style_fingerprint() -> str:
    """Load the full HK editorial voice fingerprint, minus the metadata block."""
    with open(STYLE_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.pop("_metadata", None)
    return json.dumps(data, ensure_ascii=False, indent=2)


def load_glossary() -> str:
    """Load the full hard-rule glossary."""
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return json.dumps(data, ensure_ascii=False, indent=2)


# =============================================================================
# RUBRIC AND PROMPT
# =============================================================================

# Static rubric text -- these are the anchored definitions for what each
# score level MEANS on each criterion. They are the most important part
# of the prompt because they make scoring reproducible.
#
# Notes on specific rubric design choices:
#
# - The fidelity rubric explicitly distinguishes "legitimate normalization"
#   (Chinese numerals to Arabic) from "real fact addition." This is because
#   our Step 2 audit found the former is correct HK style and shouldn't
#   be penalized.
#
# - The HK voice rubric references the style_fingerprint.json that gets
#   injected separately so the judge knows what "indistinguishable from
#   the fingerprint" means concretely.
#
# - The GEO structure rubric goes BEYOND structural validity (which our
#   Python validator already checks) to score whether the format is
#   actually USEFUL. A 3 here means "structurally correct but hollow."
#
# - The glossary rubric explicitly calls out the Trump title rule
#   because that's the most common project-specific glossary failure mode.
# RUBRIC = """# 評分準則

# 每項標準以 1-5 分評分，並提供一句話的中文評語說明評分理由。

# ## 1. 事實忠實度（fidelity） — 最重要的標準

# **評分必須以中文翻譯（Chinese source）為主要參照基準，因為這是 Step 2 改寫器接收的輸入。**
# 英文原文僅作為次要參考，用於核對中文翻譯本身是否準確。如發現中文翻譯與英文原文有出入，但改寫忠於中文翻譯，仍應給予高分（這是 Step 1.5 的責任，不是 Step 2 的責任）。

# - **5分**：所有事實、數字、人名、引述、日期均完全來自中文原文，可逐一對應。允許將中文數字（一九七二）轉為阿拉伯數字（1972），這是合理的格式正規化，不算添加。
# - **4分**：基本忠實，但有 1 項輕微不明確的擴充（例如將「年底」具體化為某年，或將「週三」具體化為某日）。並未誤導讀者。
# - **3分**：包含 1-2 處小幅未經支持的添加 — 例如推斷出原文未明示的時間、擴大引述範圍、添加未提及的背景。
# - **2分**：包含明確的事實添加 — 發明統計數字、虛構消息來源、或加入原文沒有的因果關係。
# - **1分**：嚴重幻覺 — 虛構統計、捏造引述、或添加會誤導讀者的因果聲明。讀者依此報道行事將被誤導。

# ## 2. 資訊保留度（information preservation / recall）

# 評估改寫是否保留了中文原文中的關鍵事實。事實性遺漏比語言問題更嚴重。

# - **5分**：所有重要事實均出現在改寫中，包括關鍵數字、具名來源、核心背景。是忠實的精煉，並非選擇性遺漏。
# - **4分**：保留大部分重要事實，可能省略 1 項次要細節，但讀者理解事件全貌不受影響。
# - **3分**：遺漏 1 項中等重要的事實 — 例如關鍵數字、具名來源、或影響讀者理解的背景。
# - **2分**：遺漏多項重要事實，讀者對事件的理解明顯不完整。
# - **1分**：嚴重資訊遺失，相比原文，讀者得到的圖像具有實質誤導性。

# ## 3. 香港報章語體（HK editorial voice）

# 評估是否符合所附 style_fingerprint.json 中描述的香港報章編輯風格。

# - **5分**：讀來如真實的香港報章文章。使用標誌性短語（據悉、消息人士指出、截至發稿）、香港詞彙（電單車、三藩市、宣告不治、收押）、正確的歸因模式、合適的書面語語體。與 fingerprint 中描述的風格無法區分。
# - **4分**：明顯的香港報章語體，個別詞彙或句式略為通用化，但整體風格正確。
# - **3分**：可辨認為書面中文，但語體偏向通用 — 像來自任何中文報紙，而非特定的香港報章。沒有明顯違規但也沒有體現 HK 特色。
# - **2分**：出現少量風格錯誤 — 偶用台灣或大陸用語，或個別句式偏向口語化或翻譯腔。
# - **1分**：風格明顯錯誤 — 系統性使用台灣（摩托車、人工智慧）或大陸（舊金山、互联网）用語，書面語語體錯誤，或讀來像機器翻譯而非新聞報道。

# ## 4. GEO 結構質量（geo_structure）

# 超越結構驗證器只檢查標籤數量的層次，評估 GEO 格式是否真正發揮作用。

# - **5分**：導語提供具體統計數字的真實「快速答案」。重點列表有實質資訊密度，每項皆有具體事實（不是重複導語）。H2 小標題語義明確、貼合內容（不流於公式化）。FAQ 問題像真實讀者會問的，答案有實質內容。
# - **4分**：格式正確且內容大致紮實，個別小標題或 FAQ 問題稍嫌一般化。
# - **3分**：格式技術上正確但流於公式化。重點列表部分重複導語。FAQ 問題顯而易見或一般化。H2 小標題模板化。
# - **2分**：格式存在但結構單薄 — 重點列表填充感強，FAQ 內容空洞。
# - **1分**：結構上能運作但內容空泛 — 重點列表是填充物，FAQ 毫無意義，H2 小標題不貼合內容。讀者從結構中無法獲得任何價值。

# ## 5. 詞彙與譯名一致性（glossary）

# 評估是否符合所附 glossary.json 的硬規則。

# - **5分**：所有人名、地名、術語符合詞彙表。首次提及為「中文（English）」格式。特朗普稱號正確（美國總統特朗普，非「前總統」）。香港地名用 HK 形式（三藩市、加沙）。
# - **4分**：基本符合詞彙表，個別專有名詞首次提及未附英文，或一處輕微非標準用語。
# - **3分**：1-2 處小幅疏漏 — 例如缺少首次提及的英文、輕微非標準用語、或地名使用了錯誤的地區變體。
# - **2分**：多處詞彙表違規或一處嚴重違規。
# - **1分**：嚴重違規 — 錯誤的特朗普稱號（前總統特朗普）、錯誤的地名、或系統性詞彙表失誤。

# ## 6. 語言質量（language_quality）

# 純語言質量，獨立於內容：文法、流暢度、無翻譯腔、無中英混雜（除既定例外）、無 Markdown 殘留、無簡體字污染。

# - **5分**：流暢自然的香港中文。無文法錯誤、無翻譯腔痕跡、無 Markdown 殘留、無簡體字污染。
# - **4分**：整體流暢，個別句式略為生硬但不影響閱讀。
# - **3分**：大致可讀但包含 1 處明顯問題 — 一處生硬的直譯短語、一個彆扭句子、或單個簡體字。
# - **2分**：包含多處語言質量問題，需要明顯的編輯潤飾。
# - **1分**：多處嚴重語言問題，發表前需要全面文字編輯。

# # 重要評分原則

# 1. **事實忠實度為最高優先**：任何在事實忠實度上得 1 或 2 分的文章，無論其他評分如何，都應在 concerns 欄位明確標示。
# 2. **嚴格遵守錨點**：不要因為文章「總體不錯」就給高分。每項評分必須對應錨點描述。
# 3. **評語必須具體**：不要寫「事實準確」這種空泛評語。要指出具體的句子或事實。
# 4. **would_train_on 是獨立判斷**：這是「會不會用這篇文章訓練 Student 模型」的整體判斷。可以與評分數字略有差異（例如全部 4 分但 concerns 欄位有重要保留，可以 false）。
# """


def build_system_prompt(fingerprint_text: str, glossary_text: str) -> str:
    """
    Build the static judge system prompt. This runs once at script
    startup and is reused across all 106 API calls.

    Structure:
      1. Role and task definition
      2. The full anchored rubric
      3. The HK style fingerprint (reference for criterion 3)
      4. The glossary (reference for criterion 5)
      5. Output format specification
    """
    return f"""你是一位資深的香港報章編輯顧問，受聘評估 AI 改寫系統產生的中文新聞文章質量。你的任務是依照下列評分準則，對每篇改寫文章進行嚴格、可重現的評分。

你的評分將用於：
1. 量化評估合成訓練數據的質量
2. 識別需要重新生成的問題文章
3. 為人工複核挑選代表性樣本

評分必須客觀、有依據、可審核。每項評分都需要一句話的具體理由（不要空泛評語）。

{RUBRIC}

# 香港報章編輯風格指紋（用於評分標準 3：HK editorial voice）

以下是從 80 篇香港報章文章中提取的編輯風格指紋。請以此為「標準答案」評估改寫文章是否符合此風格：

{fingerprint_text}

# 詞彙硬規則（用於評分標準 5：glossary）

以下是必須遵守的翻譯硬規則：

{glossary_text}

# 輸出格式

僅輸出 raw JSON，以 {{ 開頭，以 }} 結尾。不要 markdown 代碼塊，不要前言。

JSON 必須包含以下欄位：

{{
  "fidelity": {{ "score": 1-5的整數, "rationale": "一句話評語" }},
  "info_preservation": {{ "score": 1-5的整數, "rationale": "一句話評語" }},
  "hk_voice": {{ "score": 1-5的整數, "rationale": "一句話評語" }},
  "geo_structure": {{ "score": 1-5的整數, "rationale": "一句話評語" }},
  "glossary": {{ "score": 1-5的整數, "rationale": "一句話評語" }},
  "language_quality": {{ "score": 1-5的整數, "rationale": "一句話評語" }},
  "would_train_on": true 或 false,
  "concerns": "可選的自由文字欄位，記錄評分準則未涵蓋但值得注意的問題。如無，留空字串。"
}}

開始評分。
"""


def build_user_message(generated: dict, translated: dict) -> str:
    """
    Build the per-article user message. The judge sees:
      1. The English source (reference backstop for translation drift)
      2. The Chinese translation from Step 1.5 (the primary scoring baseline)
      3. The Step 2 generated headline and body (what's being evaluated)
    """
    return f"""# 待評估文章

## 英文原始來源（僅供參考，用於核對中文翻譯本身的準確性）

標題：{translated.get("source_title", "")}

內容：
{translated.get("source_body", "")[:3000]}

## 中文翻譯（Step 1.5 輸出，這是 Step 2 改寫器接收的輸入 — 評分以此為主要基準）

{translated["translated_body"]}

## Step 2 生成的改寫（待評估）

標題：{generated["generated_headline"]}

內文（HTML 格式）：
{generated["generated_body"]}

請依照系統指示中的評分準則，對上述改寫文章進行 6 項評分，並輸出 JSON 結果。
"""


# =============================================================================
# API CALLING
# =============================================================================

def call_judge(client: OpenAI, system_prompt: str, user_message: str) -> tuple[dict, dict]:
    """Call Claude Sonnet 4.6 in JSON mode to score one article."""
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        response_format={"type": "json_object"},
    )

    raw_content = response.choices[0].message.content
    parsed = json.loads(raw_content)

    metadata = {
        "model": JUDGE_MODEL,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return parsed, metadata


# =============================================================================
# VALIDATION OF JUDGE OUTPUT
# =============================================================================

REQUIRED_CRITERIA = [
    "fidelity", "info_preservation", "hk_voice",
    "geo_structure", "glossary", "language_quality",
]


def validate_judge_output(parsed: dict) -> list[str]:
    """
    Sanity-check the judge's output schema. Returns a list of problems.
    An empty list means the output is well-formed.

    We check structure, not score values -- the judge is allowed to give
    any score 1-5, and the validation here ensures we can actually use
    the result downstream without KeyError.
    """
    problems = []

    for criterion in REQUIRED_CRITERIA:
        if criterion not in parsed:
            problems.append(f"missing criterion: {criterion}")
            continue
        c = parsed[criterion]
        if not isinstance(c, dict):
            problems.append(f"criterion {criterion} is not a dict")
            continue
        if "score" not in c:
            problems.append(f"criterion {criterion} missing score")
        elif not isinstance(c["score"], int) or not (1 <= c["score"] <= 5):
            problems.append(f"criterion {criterion} has invalid score: {c.get('score')}")
        if "rationale" not in c or not c.get("rationale"):
            problems.append(f"criterion {criterion} missing rationale")

    if "would_train_on" not in parsed:
        problems.append("missing would_train_on")
    elif not isinstance(parsed["would_train_on"], bool):
        problems.append(f"would_train_on is not a bool: {parsed.get('would_train_on')}")

    if "concerns" not in parsed:
        problems.append("missing concerns field (can be empty string)")

    return problems


# =============================================================================
# I/O HELPERS
# =============================================================================

def load_generated() -> list[dict]:
    """Load Step 2 output. Skip records that are stubs without content."""
    if not GENERATED_PATH.exists():
        print(f"[ERROR] Step 2 output not found: {GENERATED_PATH}")
        sys.exit(1)
    records = []
    with open(GENERATED_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("generated_headline") and r.get("generated_body"):
                records.append(r)
    return records


def load_translated_index() -> dict[str, dict]:
    """
    Load Step 1.5 output and index by article_id so we can look up the
    English source for each article being judged.
    """
    if not TRANSLATED_PATH.exists():
        print(f"[ERROR] Step 1.5 output not found: {TRANSLATED_PATH}")
        sys.exit(1)
    index = {}
    with open(TRANSLATED_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                index[r["article_id"]] = r
    return index


def load_existing_scores() -> set[str]:
    """Resume support: which article_ids already have scores."""
    if not OUTPUT_PATH.exists():
        return set()
    done = set()
    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                done.add(r["article_id"])
    return done


def append_score(record: dict) -> None:
    """Resume-safe incremental write."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_api_call(metadata: dict, article_id: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "script": "step2_5a_ai_evaluation",
        "article_id": article_id,
        **metadata,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def estimate_cost(num_articles: int) -> float:
    """
    Rough cost estimate. Based on:
      - System prompt: ~6500 tokens (rubric + full fingerprint + glossary)
      - User message: ~3000 tokens (English + Chinese + generated)
      - Output: ~600 tokens (6 scores + rationales + concerns)
    """
    avg_input = 9500
    avg_output = 600
    input_cost = (avg_input * num_articles / 1_000_000) * CLAUDE_INPUT_PRICE_PER_M
    output_cost = (avg_output * num_articles / 1_000_000) * CLAUDE_OUTPUT_PRICE_PER_M
    return input_cost + output_cost


# =============================================================================
# MAIN
# =============================================================================

def process_one(client: OpenAI, system_prompt: str,
                generated: dict, translated_index: dict) -> dict:
    """Score a single article. Returns the output record."""
    article_id = generated["article_id"]
    translated = translated_index.get(article_id)
    if translated is None:
        return {
            "article_id": article_id,
            "error": "no matching record in articles_translated.jsonl",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }

    user_message = build_user_message(generated, translated)
    parsed, api_meta = call_judge(client, system_prompt, user_message)
    schema_problems = validate_judge_output(parsed)

    return {
        "article_id": article_id,
        "source_url": generated.get("source_url"),
        "source_title": generated.get("source_title"),
        "generated_headline": generated["generated_headline"],
        "scores": {k: parsed.get(k) for k in REQUIRED_CRITERIA},
        "would_train_on": parsed.get("would_train_on"),
        "concerns": parsed.get("concerns", ""),
        "schema_problems": schema_problems,
        "judge_model": api_meta["model"],
        "input_tokens": api_meta["input_tokens"],
        "output_tokens": api_meta["output_tokens"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def run(args) -> None:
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

    print("[INFO] Loading data...")
    generated = load_generated()
    translated_index = load_translated_index()
    print(f"[INFO] Loaded {len(generated)} generated articles")
    print(f"[INFO] Loaded {len(translated_index)} translated source records")

    if args.regenerate:
        print("[INFO] Mode: --regenerate (will overwrite all scores)")
        if OUTPUT_PATH.exists():
            backup = OUTPUT_PATH.with_suffix(
                f".jsonl.backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            )
            OUTPUT_PATH.rename(backup)
            print(f"[INFO] Old scores backed up to: {backup.name}")
        existing = set()
    else:
        existing = load_existing_scores()
        print(f"[INFO] Existing scores: {len(existing)}")

    to_process = [r for r in generated if r["article_id"] not in existing]

    if args.test:
        to_process = to_process[:3]
        print(f"[INFO] TEST MODE: limiting to first {len(to_process)} articles")

    if not to_process:
        print("[OK] Nothing to process. Output is up to date.")
        return

    estimated_cost = estimate_cost(len(to_process))
    print()
    print(f"[STATS] Articles to evaluate: {len(to_process)}")
    print(f"[STATS] Estimated cost: ${estimated_cost:.4f} USD")
    print(f"[STATS] Output file: {OUTPUT_PATH}")
    print()
    confirm = input("Proceed? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted.")
        return

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    success = 0
    schema_issues = 0
    errors = 0
    train_on_count = 0
    start = time.time()

    # Live aggregate stats so the user can see scoring distributions form
    score_sums = {k: 0 for k in REQUIRED_CRITERIA}
    score_counts = {k: 0 for k in REQUIRED_CRITERIA}

    for record in tqdm(to_process, desc="Evaluating articles"):
        try:
            result = process_one(client, system_prompt, record, translated_index)

            if result.get("schema_problems"):
                schema_issues += 1
                print(f"\n[WARN] {record['article_id']}: schema issues: {result['schema_problems']}")
            else:
                success += 1
                if result.get("would_train_on"):
                    train_on_count += 1
                for k in REQUIRED_CRITERIA:
                    s = result["scores"].get(k, {}).get("score")
                    if isinstance(s, int):
                        score_sums[k] += s
                        score_counts[k] += 1

            append_score(result)
            log_api_call(
                {
                    "model": result.get("judge_model", JUDGE_MODEL),
                    "input_tokens": result.get("input_tokens", 0),
                    "output_tokens": result.get("output_tokens", 0),
                },
                record["article_id"],
            )

        except Exception as e:
            errors += 1
            print(f"\n[ERROR] {record['article_id']}: {e}")
            append_score({
                "article_id": record["article_id"],
                "error": str(e),
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
            })

    elapsed = time.time() - start
    print()
    print("=" * 60)
    print("[DONE] Step 2.5a complete")
    print("=" * 60)
    print(f"[STATS] Time elapsed:       {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"[STATS] Successful scores:  {success}")
    print(f"[STATS] Schema issues:      {schema_issues}")
    print(f"[STATS] Errors:             {errors}")
    if success > 0:
        print(f"[STATS] would_train_on:     {train_on_count}/{success} ({100*train_on_count/success:.0f}%)")
        print()
        print("[STATS] Average scores by criterion:")
        for k in REQUIRED_CRITERIA:
            if score_counts[k] > 0:
                avg = score_sums[k] / score_counts[k]
                print(f"  {k:<20} {avg:.2f}")
    print(f"[STATS] Output: {OUTPUT_PATH}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Score Step 2 output with Claude Sonnet 4.6 as judge."
    )
    parser.add_argument("--test", action="store_true",
                        help="Score only the first 3 articles.")
    parser.add_argument("--full", action="store_true",
                        help="Score all articles.")
    parser.add_argument("--regenerate", action="store_true",
                        help="Re-score everything (backs up old scores).")
    args = parser.parse_args()

    if not (args.test or args.full or args.regenerate):
        parser.error("Must specify one of --test, --full, or --regenerate")

    run(args)


if __name__ == "__main__":
    main()
