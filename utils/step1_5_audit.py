"""
step1_5_audit.py
================

Audit script for Step 1.5 translation quality.

WHY THIS EXISTS
---------------
Step 2.5a (the GEO article evaluator) caught 3 articles where the
problem wasn't Step 2's rewriting but Step 1.5's TRANSLATION:

  - 0dc0e077064c: Translator invented person "Daniel P. Driscoll",
    replacing the real author Natascha Wosnick from English source
  - 23e9b725fab9: Translator rendered "Philadelphia" as "三藩市"
  - cea2c62e50fc: Translator rendered "Dallas" as "三藩市"

These share a failure mode: DeepSeek V3.2 defaulting to high-frequency
anchors (三藩市 is the most common US city in Chinese news training
data) when the actual location is unfamiliar or appears under uncertainty.

We caught these via a backstop check, not a primary check. The actual
Step 1.5 error rate could be higher because the Step 2.5a rubric only
glanced at English; it didn't audit it carefully. This script does a
focused translation-only audit so we can characterize the true error
rate before proceeding to Step 3 (training data prep) and Step 4
(fine-tuning). Errors in Step 1.5 propagate forward and contaminate
the Student model unless caught here.

WHAT THIS SCRIPT DOES
---------------------
For each of the 106 records in data/parsed/articles_translated.jsonl,
sends Claude Sonnet 4.6 the English source AND the Chinese translation
(no GEO content, no style fingerprint -- this is a translation-quality
task, not an editorial task) and asks for:

  1. faithfulness (1-5)        -- Does the Chinese accurately convey
                                   the English's facts? No fabrication?
  2. completeness (1-5)         -- Does the Chinese preserve meaningful
                                   English content? No major omissions?
  3. named_entity_accuracy (1-5)-- A focused check on the failure mode
                                   we already know about: are person
                                   names, place names, organizations
                                   rendered correctly with no
                                   substitutions or hallucinations?
  4. severity classification    -- none / minor / moderate / severe
                                   (severe = "would mislead a reader",
                                    triggers re-translation)
  5. flagged_issues list        -- specific concerns with quoted
                                   English/Chinese excerpts so we can
                                   verify the audit by hand

WHY CLAUDE SONNET 4.6 AS THE AUDITOR
------------------------------------
Cross-family independence from the DeepSeek translator. Claude has no
incentive to defend DeepSeek's defaults. Claude was empirically validated
on this corpus during Step 1 (style fingerprint) and Step 2.5a (GEO
judging). Same reasoning as why we used Claude as judge in 2.5a.

USAGE
-----
    python step1_5_audit.py --test   # 3 articles, smoke test
    python step1_5_audit.py --full   # all unaudited articles

OUTPUT
------
    data/evaluated/step1_5_audit.jsonl

Each record contains:
    article_id, source_url, source_title,
    scores: { faithfulness, completeness, named_entity_accuracy }
            each as { score: 1-5, rationale: "..." },
    severity: "none" | "minor" | "moderate" | "severe",
    flagged_issues: [ { english: "...", chinese: "...", problem: "..." } ],
    needs_retranslation: bool,
    auditor_model, audit_date, input_tokens, output_tokens
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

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
INPUT_PATH = PROJECT_ROOT / "data" / "parsed" / "articles_translated.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "evaluated" / "step1_5_audit.jsonl"
LOG_PATH = PROJECT_ROOT / "logs" / "api_calls.jsonl"

# Auditor model -- Claude Sonnet 4.6 via OpenRouter.
# Cross-family from the DeepSeek translator. Same reasoning as Step 2.5a:
# we want a judge that has no incentive to share the translator's biases.
AUDITOR_MODEL = "anthropic/claude-sonnet-4-6"

# Generation parameters.
# Temperature 0.0 for reproducible scoring -- if you re-run the audit
# you should get the same severity classifications.
TEMPERATURE = 0.0
MAX_TOKENS = 2000  # 3 scores + rationales + issue list + severity

# Pricing for cost estimate -- approximate, check OpenRouter for current.
CLAUDE_INPUT_PRICE_PER_M = 3.00
CLAUDE_OUTPUT_PRICE_PER_M = 15.00


# =============================================================================
# THE RUBRIC
# =============================================================================

# Three-criterion rubric. Smaller and more focused than Step 2.5a's six
# criteria because translation auditing is a different task than editorial
# quality scoring. Each criterion has anchored definitions for all 5 levels
# to make scoring reproducible.

RUBRIC = """# 評分準則 (Translation Audit Rubric)

對每個準則給予 1 至 5 分（整數），並提供一句具體的中文說明。
評語必須引用文章中的具體內容，不要寫泛泛之語。

## 1. faithfulness（事實忠實度）— 最重要的準則

評估中文翻譯是否準確傳達英文原文的事實。重點檢查「添加」與「扭曲」。

- **5分**：所有事實、人名、數字、日期、引述、機構名稱、因果關係皆與英文原文完全對應。中文翻譯沒有添加任何原文沒有的內容，沒有扭曲原文的論斷。
- **4分**：基本忠實，但有 1 項輕微的不明確擴充（例如將模糊歸因略為具體化）。並未誤導讀者。
- **3分**：包含 1-2 處小幅未經支持的添加或輕微扭曲 — 例如推斷出原文未明示的細節、將不確定的描述變為確定性陳述。
- **2分**：包含明確的事實扭曲或多處不支持的添加 — 例如人名、地名、機構名與原文不符，或捏造引述。
- **1分**：嚴重虛構或扭曲 — 翻譯憑空產生原文不存在的人物、地點、事件，或將原文核心事實顛倒。讀者依此將被嚴重誤導。

## 2. completeness（資訊完整度）

評估中文翻譯是否保留了英文原文的重要資訊。重點檢查「遺漏」。

- **5分**：英文原文所有重要事實均出現在中文翻譯中，包括關鍵數字、具名來源、核心背景。是忠實的翻譯，不是選擇性摘錄。
- **4分**：保留大部分重要事實，可能省略 1-2 處次要細節或裝飾性描述，不影響讀者理解事件全貌。
- **3分**：遺漏 1 項中等重要的事實 — 例如關鍵數字、具名來源、或影響讀者理解的背景。
- **2分**：遺漏多項重要事實，讀者對事件的理解明顯不完整。
- **1分**：嚴重資訊遺失。中文翻譯只覆蓋了英文原文的一小部分核心內容，相比原文具有實質誤導性。

## 3. named_entity_accuracy（具名實體準確度）

這是專門針對已知失敗模式的檢查。評估翻譯中所有具名實體（人名、地名、機構名）是否正確。

**已知的失敗模式**：DeepSeek V3.2 在面對不熟悉的美國地名時，傾向預設為「三藩市」（San Francisco），這是中文新聞訓練數據中最高頻的美國城市。請特別注意此類錯誤。

- **5分**：所有人名、地名、機構名都與英文原文準確對應。地名使用了正確的中文譯法，人名拼寫正確並使用標準音譯，機構名翻譯準確。
- **4分**：所有實體基本準確，但有 1 處輕微的非標準音譯（例如人名音譯略有差異但能識別為同一人）。
- **3分**：1 處實體錯誤但相對次要（例如次要人物的姓名拼錯、非核心地點的譯法不標準）。
- **2分**：1 處核心實體錯誤（例如主要人物姓名錯誤、核心事件地點錯誤）。
- **1分**：多處實體錯誤或虛構不存在的人物/地點 — 例如將「Philadelphia」譯為「三藩市」、虛構作者姓名、或將機構名張冠李戴。

# 嚴重程度分類 (Severity Classification)

根據以上三項評分及具體問題，將整體翻譯質量歸入以下四類之一：

- **"none"**：所有評分均為 5，沒有任何問題。翻譯與英文原文完全一致。
- **"minor"**：所有評分均 ≥ 4，有極輕微的問題但不涉及核心事實扭曲。例：純粹的風格差異、裝飾性遺漏、輕微的修辭翻譯問題。
- **"moderate"**：有 1-2 項評分為 3，或有非核心的事實偏離。讀者大致能理解事件，但部分細節不準確。
- **"severe"**：任何評分為 1 或 2，或有任何核心事實/實體錯誤（包括但不限於：人名虛構、地點錯誤、引述捏造、關鍵數字錯誤）。讀者將被嚴重誤導。

# 是否需要重新翻譯 (needs_retranslation)

這是一個獨立的 boolean 判斷，不要僅依賴 severity 分類來決定。請按以下原則設定：

**設為 true 的情況**：
- severity 為 "severe"（任何嚴重錯誤）
- severity 為 "moderate"（任何中度事實偏離）
- severity 為 "minor" 但 flagged_issues 中包含**任何會影響讀者理解的語義錯誤** — 例如：
  - 比喻性表達被誤譯為字面意思（reader 會誤解為真實事件）
  - 不確定的描述被翻譯為確定性陳述
  - 任何會在後續 GEO 改寫階段被「忠實保留」並進入訓練資料的事實扭曲

**設為 false 的情況**：
- severity 為 "none"
- severity 為 "minor" 且 flagged_issues 為空，或 flagged_issues 僅包含純粹的風格/裝飾差異（不影響事實理解）

**核心原則**：如果這個翻譯錯誤會被 Step 2 改寫器照單全收並進入訓練 Student 模型的資料，就應該重新翻譯。寧可錯殺，不可放過 — 因為翻譯錯誤會在下游被放大成「複合幻覺」(double hallucination)。

# flagged_issues 列表

如果發現任何問題，請列出 1-5 個最重要的具體問題。每個問題包含：
- english: 從英文原文引用的相關片段（可以縮寫但要能識別）
- chinese: 中文翻譯中對應的（錯誤）內容
- problem: 一句話描述問題

如果沒有問題，flagged_issues 應為空陣列 []。

不要為純粹的風格差異列出 issues — 只列出影響事實準確性或語義理解的問題。
"""


# =============================================================================
# PROMPT CONSTRUCTION
# =============================================================================

def build_system_prompt() -> str:
    """
    Build the static auditor system prompt. Smaller than Step 2.5a's
    prompt because we don't need to inject the style fingerprint or
    glossary -- this is a translation accuracy task, not an editorial
    quality task. The audit is "did the Chinese say what the English
    said," not "is the Chinese in the right voice."
    """
    return f"""你是一位資深的中英新聞翻譯審核專家。你的任務是審核 AI 翻譯系統（DeepSeek V3.2）將英文新聞稿翻譯為繁體中文的準確性。

# 你的角色與審核原則

1. **以英文原文為唯一基準**：英文原文是事實的最終標準。中文翻譯的任何偏離英文原文的內容都應該被識別。
2. **嚴謹一致**：使用下方的 rubric 進行評分。同樣的問題應該得到同樣的分數和嚴重程度分類。
3. **具體理由**：每個分數的 rationale 必須引用文章中的具體內容，不要寫籠統評論。
4. **named_entity_accuracy 是關鍵檢查**：請特別注意人名、地名、機構名是否準確 — 這是已知的失敗模式集中區。
5. **嚴重程度分類有具體後果**：「severe」分類意味著該文章必須重新翻譯。請保守使用，但對於明確的事實錯誤不要手軟。

# 重要：已知失敗模式

DeepSeek V3.2 翻譯有一個已識別的系統性失敗模式：當面對不熟悉的美國地名時，傾向預設為「三藩市」（San Francisco），即使原文明確說的是其他城市（例如 Philadelphia、Dallas）。

**請特別檢查：每個提到的美國地名是否真的對應英文原文的地名？** 不要假設「三藩市」一定是正確的 — 對照英文原文確認。

類似地，請檢查：
- 人名是否真的存在於英文原文中？是否有虛構的人物？
- 機構名是否準確翻譯？
- 數字、日期、百分比是否與原文一致？

# 評分準則

{RUBRIC}

# 輸出格式

僅輸出 raw JSON，以 {{ 開頭，}} 結尾。不要 markdown 代碼塊，不要前言。

JSON 結構：

{{
  "faithfulness": {{
    "score": <1-5 的整數>,
    "rationale": "<一句具體的中文說明，引用具體內容>"
  }},
  "completeness": {{
    "score": <1-5 的整數>,
    "rationale": "<一句具體的中文說明>"
  }},
  "named_entity_accuracy": {{
    "score": <1-5 的整數>,
    "rationale": "<一句具體的中文說明>"
  }},
  "severity": "<none | minor | moderate | severe>",
  "needs_retranslation": <true 或 false>,
  "flagged_issues": [
    {{
      "english": "<英文原文片段>",
      "chinese": "<中文翻譯對應內容>",
      "problem": "<一句話描述問題>"
    }}
  ]
}}

開始審核。
"""


def build_user_message(record: dict) -> str:
    """
    Per-article message containing English source + Chinese translation.
    No truncation -- translation errors can hide anywhere in the article,
    so we send the full English even if it costs more tokens.
    """
    return f"""請審核以下中文翻譯的準確性。

# Article ID
{record["article_id"]}

# Source URL
{record.get("source_url", "")}

# Source Media
{record.get("source_media") or "未知"}

# 英文原文 (English source — 事實的最終標準)
標題：{record.get("source_title", "")}

內容：
---
{record.get("source_body", "")}
---

# 中文翻譯 (Chinese translation by DeepSeek V3.2 — 待審核)
---
{record["translated_body"]}
---

請依照系統指示中的 rubric 進行審核，輸出 JSON 格式的審核結果。
"""


# =============================================================================
# API CALLING
# =============================================================================

def call_auditor(client: OpenAI, system_prompt: str, user_message: str) -> tuple[dict, dict]:
    """
    Call Claude Sonnet 4.6 in JSON mode. Returns (parsed_json, api_metadata).
    """
    response = client.chat.completions.create(
        model=AUDITOR_MODEL,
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
        "model": AUDITOR_MODEL,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return parsed, metadata


# =============================================================================
# OUTPUT VALIDATION
# =============================================================================

REQUIRED_CRITERIA = ["faithfulness", "completeness", "named_entity_accuracy"]
VALID_SEVERITIES = {"none", "minor", "moderate", "severe"}


def validate_audit_output(parsed: dict) -> list[str]:
    """
    Sanity-check the auditor's JSON. Returns a list of problems.
    Empty list = well-formed.
    """
    problems = []

    for criterion in REQUIRED_CRITERIA:
        if criterion not in parsed:
            problems.append(f"missing criterion: {criterion}")
            continue
        c = parsed[criterion]
        if not isinstance(c, dict):
            problems.append(f"{criterion} is not a dict")
            continue
        if "score" not in c:
            problems.append(f"{criterion} missing score")
        elif not isinstance(c["score"], int) or not (1 <= c["score"] <= 5):
            problems.append(f"{criterion} has invalid score: {c.get('score')}")
        if "rationale" not in c or not c.get("rationale"):
            problems.append(f"{criterion} missing rationale")

    if "severity" not in parsed:
        problems.append("missing severity")
    elif parsed["severity"] not in VALID_SEVERITIES:
        problems.append(f"invalid severity: {parsed.get('severity')}")

    if "needs_retranslation" not in parsed:
        problems.append("missing needs_retranslation (must be bool)")
    elif not isinstance(parsed["needs_retranslation"], bool):
        problems.append(f"needs_retranslation is not bool: {parsed.get('needs_retranslation')}")

    if "flagged_issues" not in parsed:
        problems.append("missing flagged_issues (can be empty list)")
    elif not isinstance(parsed["flagged_issues"], list):
        problems.append("flagged_issues is not a list")

    return problems


# =============================================================================
# I/O HELPERS
# =============================================================================

def load_translated_records() -> list[dict]:
    """Load Step 1.5 output."""
    if not INPUT_PATH.exists():
        print(f"[ERROR] Step 1.5 output not found: {INPUT_PATH}")
        sys.exit(1)
    records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_completed_ids() -> set[str]:
    """Resume support: which article_ids already have audits."""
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


def append_record(record: dict) -> None:
    """Resume-safe incremental write."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_api_call(metadata: dict, article_id: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "script": "step1_5_audit",
        "article_id": article_id,
        **metadata,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def estimate_cost(records: list[dict]) -> float:
    """
    Per-article cost depends on English source length, which varies a
    lot in this corpus (1.3K to 10K chars). Use the actual English
    body lengths to estimate input tokens, plus fixed overhead for
    the system prompt and Chinese translation.
    """
    # Constant overhead: system prompt + Chinese translation + structure
    # roughly 2500 tokens per call
    overhead_tokens = 2500
    avg_output = 600

    total_input = 0
    for r in records:
        # English chars to tokens: rough 1 token per 4 chars for English
        en_chars = len(r.get("source_body", ""))
        en_tokens = en_chars // 4
        total_input += overhead_tokens + en_tokens

    total_output = avg_output * len(records)
    input_cost = (total_input / 1_000_000) * CLAUDE_INPUT_PRICE_PER_M
    output_cost = (total_output / 1_000_000) * CLAUDE_OUTPUT_PRICE_PER_M
    return input_cost + output_cost


# =============================================================================
# MAIN PROCESSING LOOP
# =============================================================================

def process_one(client: OpenAI, system_prompt: str, record: dict) -> dict:
    """Audit a single article. Returns the output record."""
    user_message = build_user_message(record)
    parsed, api_meta = call_auditor(client, system_prompt, user_message)
    schema_problems = validate_audit_output(parsed)

    severity = parsed.get("severity", "unknown")
    flagged = parsed.get("flagged_issues", []) or []

    # Trust Claude's needs_retranslation judgment if present, since it
    # had access to the full article and the issue list. Fall back to a
    # conservative rule if the field is missing for any reason:
    #   - severe or moderate -> always retranslate
    #   - minor with any flagged issue -> retranslate (might be a real
    #     semantic error that would propagate as a double-hallucination
    #     into Step 2's training data)
    #   - minor with no flagged issues -> don't retranslate (purely stylistic)
    #   - none -> don't retranslate
    claude_decision = parsed.get("needs_retranslation")
    if isinstance(claude_decision, bool):
        needs_retranslation = claude_decision
    else:
        needs_retranslation = (
            severity in ("severe", "moderate")
            or (severity == "minor" and len(flagged) > 0)
        )

    return {
        "article_id": record["article_id"],
        "source_url": record.get("source_url"),
        "source_title": record.get("source_title"),
        "source_media": record.get("source_media"),
        "scores": {k: parsed.get(k) for k in REQUIRED_CRITERIA},
        "severity": severity,
        "flagged_issues": flagged,
        "needs_retranslation": needs_retranslation,
        "schema_problems": schema_problems,
        "auditor_model": api_meta["model"],
        "input_tokens": api_meta["input_tokens"],
        "output_tokens": api_meta["output_tokens"],
        "audit_date": datetime.now(timezone.utc).isoformat(),
    }


def run(args) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY not found in .env")
        sys.exit(1)

    print("[INFO] Building system prompt...")
    system_prompt = build_system_prompt()
    print(f"[INFO] System prompt size: {len(system_prompt)} chars")

    print("[INFO] Loading translated records...")
    all_records = load_translated_records()
    print(f"[INFO] Loaded {len(all_records)} translated articles")

    completed_ids = load_completed_ids()
    print(f"[INFO] Already audited: {len(completed_ids)}")

    to_process = [r for r in all_records if r["article_id"] not in completed_ids]

    if args.test:
        to_process = to_process[:3]
        print(f"[INFO] TEST MODE: limiting to first {len(to_process)} articles")

    if not to_process:
        print("[OK] Nothing to audit. Output is up to date.")
        return

    estimated_cost = estimate_cost(to_process)
    print()
    print(f"[STATS] Articles to audit: {len(to_process)}")
    print(f"[STATS] Auditor model: {AUDITOR_MODEL}")
    print(f"[STATS] Estimated cost: ${estimated_cost:.4f} USD")
    print(f"[STATS] Output: {OUTPUT_PATH}")
    print()
    confirm = input("Proceed? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted.")
        return

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    success = 0
    schema_issues = 0
    api_errors = 0
    severity_counts = {"none": 0, "minor": 0, "moderate": 0, "severe": 0, "unknown": 0}
    score_sums = {k: 0 for k in REQUIRED_CRITERIA}
    score_counts = {k: 0 for k in REQUIRED_CRITERIA}
    start = time.time()

    for record in tqdm(to_process, desc="Auditing translations"):
        try:
            result = process_one(client, system_prompt, record)

            if result.get("schema_problems"):
                schema_issues += 1
                print(f"\n[WARN] {record['article_id']}: {result['schema_problems']}")
            else:
                success += 1
                sev = result.get("severity", "unknown")
                severity_counts[sev] = severity_counts.get(sev, 0) + 1
                for k in REQUIRED_CRITERIA:
                    s = result["scores"].get(k, {}).get("score")
                    if isinstance(s, int):
                        score_sums[k] += s
                        score_counts[k] += 1

                # Live-print severe issues so the user can spot patterns mid-run
                if sev == "severe":
                    print(f"\n[SEVERE] {record['article_id']}: {record.get('source_title','')[:60]}")
                    for issue in result.get("flagged_issues", [])[:2]:
                        print(f"  EN: {issue.get('english','')[:80]}")
                        print(f"  ZH: {issue.get('chinese','')[:80]}")
                        print(f"  -> {issue.get('problem','')[:100]}")

            append_record(result)
            log_api_call(
                {
                    "model": result.get("auditor_model"),
                    "input_tokens": result.get("input_tokens"),
                    "output_tokens": result.get("output_tokens"),
                },
                record["article_id"],
            )

        except Exception as e:
            api_errors += 1
            print(f"\n[ERROR] {record['article_id']}: {e}")
            append_record({
                "article_id": record["article_id"],
                "error": str(e),
                "audit_date": datetime.now(timezone.utc).isoformat(),
            })

    elapsed = time.time() - start
    print()
    print("=" * 60)
    print("[DONE] Step 1.5 audit complete")
    print("=" * 60)
    print(f"[STATS] Time elapsed:        {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"[STATS] Successful audits:   {success}")
    print(f"[STATS] Schema issues:       {schema_issues}")
    print(f"[STATS] API errors:          {api_errors}")
    print()
    print("[STATS] Severity distribution:")
    for sev in ["none", "minor", "moderate", "severe"]:
        count = severity_counts.get(sev, 0)
        pct = (100 * count / success) if success > 0 else 0
        print(f"  {sev:<10} {count:>4}  ({pct:.0f}%)")
    print()
    if success > 0:
        print("[STATS] Average scores:")
        for k in REQUIRED_CRITERIA:
            if score_counts[k] > 0:
                avg = score_sums[k] / score_counts[k]
                print(f"  {k:<24} {avg:.2f}")
    print()

    # Re-read the file to get accurate needs_retranslation count
    # (the live counter doesn't track it; we tracked severity instead)
    retrans_count = 0
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    if r.get("needs_retranslation"):
                        retrans_count += 1

    print(f"[STATS] Articles flagged needs_retranslation: {retrans_count}")
    print(f"[STATS] Output: {OUTPUT_PATH}")
    if retrans_count > 0:
        print()
        print(f"[INFO] {retrans_count} articles need re-translation before Step 3.")
        print(f"       This includes severe issues PLUS minor/moderate issues")
        print(f"       that would propagate into training data as compound errors.")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Audit Step 1.5 translations against English sources using Claude Sonnet 4.6."
    )
    parser.add_argument("--test", action="store_true",
                        help="Audit only the first 3 articles.")
    parser.add_argument("--full", action="store_true",
                        help="Audit all unaudited articles.")
    args = parser.parse_args()

    if not (args.test or args.full):
        parser.error("Must specify --test or --full")

    run(args)


if __name__ == "__main__":
    main()
