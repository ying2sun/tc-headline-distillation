"""
step1_5_retranslate.py
======================

Re-translate articles that the Step 1.5 audit flagged as needs_retranslation.

WHY THIS EXISTS
---------------
The Step 1.5 audit (step1_5_audit.py) found 11 articles where DeepSeek
V3.2's translation had problems serious enough to propagate into the
training data as compound errors. The failures fell into several
categories:

  - Anchor-fallback for places: Philadelphia/Dallas -> 三藩市
  - Anchor-fallback for brands: Tim Hortons -> 添好運 (a different brand)
  - Fabricated entities: invented author "Daniel P. Driscoll" replacing
    the real Natascha Wosnick
  - Silent omissions: dropping critical paragraphs from longer articles
  - Metaphor flattening: figurative language rendered literally
  - Spurious additions: inserting interpretive content not in source

These failures appear to be in DeepSeek's weights (the model defaults
to high-frequency Chinese-news anchors when the source is unfamiliar),
not something a stronger prompt for the same model can reliably fix.
The clean solution is to re-translate with a different model family.

WHY CLAUDE SONNET 4.6
---------------------
Cross-family from DeepSeek means the same systematic failure modes
are unlikely to repeat. Claude was empirically validated on this exact
corpus three times already: Step 1 (style fingerprint generation),
Step 2.5a (GEO article judging), Step 1.5 audit. All three confirmed
strong HK Traditional Chinese capability on this specific corpus.

WHAT THIS SCRIPT DOES
---------------------
1. Reads data/evaluated/step1_5_audit.jsonl
2. Extracts article_ids where needs_retranslation == True
3. For each one, fetches the original English source from
   articles_translated.jsonl
4. Calls Claude Sonnet 4.6 with a focused HK Traditional Chinese
   translation prompt that explicitly warns about the failure modes
5. Updates articles_translated.jsonl IN PLACE, replacing the
   translated_body field for those articles only
6. Adds metadata fields: translator_model_v2, retranslated_at,
   retranslation_reason (from the audit)
7. Creates a timestamped backup of articles_translated.jsonl first

USAGE
-----
    python step1_5_retranslate.py --dry-run   # show plan, don't call API
    python step1_5_retranslate.py --test      # re-translate first 2 only
    python step1_5_retranslate.py --full      # re-translate all flagged

The script always asks for cost confirmation before making API calls.
"""

import argparse
import json
import os
import shutil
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
TRANSLATED_PATH = PROJECT_ROOT / "data" / "parsed" / "articles_translated.jsonl"
AUDIT_PATH = PROJECT_ROOT / "data" / "evaluated" / "step1_5_audit.jsonl"
GLOSSARY_PATH = PROJECT_ROOT / "configs" / "glossary.json"
LOG_PATH = PROJECT_ROOT / "logs" / "api_calls.jsonl"

# Re-translator model -- Claude Sonnet 4.6 via OpenRouter.
# Different family than DeepSeek to avoid the same failure modes.
RETRANSLATOR_MODEL = "anthropic/claude-sonnet-4-6"

# Generation parameters.
# Temperature 0.0 because translation should be deterministic. We want
# the same input to produce the same output every time. Translation is
# not creative writing.
TEMPERATURE = 0.0

# Pricing (approximate) for cost estimate.
CLAUDE_INPUT_PRICE_PER_M = 3.00
CLAUDE_OUTPUT_PRICE_PER_M = 15.00


# =============================================================================
# CONFIG LOADING
# =============================================================================

def load_glossary() -> str:
    """Load the full glossary as a JSON string."""
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return json.dumps(data, ensure_ascii=False, indent=2)


# =============================================================================
# PROMPT CONSTRUCTION
# =============================================================================

def build_system_prompt(glossary_text: str) -> str:
    """
    Build the translator system prompt.

    Key design choice: this prompt is much more focused than the
    original Step 1.5 prompt. It does ONE thing -- translate English
    to HK Traditional Chinese accurately -- and explicitly warns about
    the specific failure modes we identified in the DeepSeek output.

    The "失敗模式" (failure modes) section is the most important part.
    It's not a generic "be accurate" instruction; it's a list of the
    actual mistakes DeepSeek made on this corpus, told to Claude as
    things to watch out for.
    """
    return f"""你是一位專業的英文-繁體中文新聞翻譯員，專責將英文新聞稿翻譯為香港繁體中文，供香港報章使用。

# 你的任務

將提供的英文新聞稿準確、完整、自然地翻譯為香港繁體中文。譯文必須：
1. 在事實上 100% 忠實於英文原文
2. 完整保留所有重要資訊（人名、數字、引述、時間、地點、機構名）
3. 符合香港繁體中文書面語規範

# 重要：已知失敗模式（必須避免）

過往的翻譯系統在這個語料庫上出現了以下系統性錯誤。請特別注意避免重蹈覆轍：

## 失敗模式 1：地名預設值替換 (Place Name Anchor Fallback)
過往翻譯系統在面對不熟悉的美國地名時，會錯誤地預設為「三藩市」（San Francisco），即使原文明確指其他城市。

**規則**：
- 必須完全按英文原文的地名翻譯。Philadelphia 是費城，Dallas 是達拉斯，不是「三藩市」。
- 對於每個地名，先在英文原文中確認，然後使用標準中文譯名。
- 如果不確定某個地名的標準譯法，使用音譯而非用「三藩市」或其他預設值。

## 失敗模式 2：品牌/機構名替換 (Brand Name Anchor Fallback)
過往翻譯系統將「Tim Hortons」（加拿大連鎖咖啡店）錯誤譯為「添好運」（香港點心連鎖店），兩者完全無關，僅因首字母相似。

**規則**：
- 品牌名和機構名必須直接對應英文原文。不要因為發音或拼寫相似就替換成中文世界知名的品牌。
- 不熟悉的外國品牌可以保留英文原文，或使用音譯（例如 Tim Hortons 譯為「添·好頓」），不要替換為中文已知品牌。

## 失敗模式 3：人名虛構 (Fabricated Names)
過往翻譯系統將真實作者「Natascha Wosnick」（巴西聯邦巴拉那大學動物學家）完全替換為虛構的「Daniel P. Driscoll」，並捏造引述。

**規則**：
- 所有人名必須來自英文原文。不要創造原文沒有的人物。
- 翻譯人名時使用標準音譯，並在首次出現時附英文原名：「中文譯名（English Name）」。
- 不要因為某個音譯不確定就替換成另一個聽起來相似的人名。

## 失敗模式 4：靜默遺漏 (Silent Omissions)
過往翻譯系統對較長或較複雜的文章會默默遺漏重要段落（例如：傷亡人數、具名來源的引述、外交背景）。

**規則**：
- 你必須翻譯英文原文中**所有**包含事實性資訊的段落。
- 不要為了簡潔而省略具名引述、具體數字、時間細節、或背景脈絡。
- 如果原文有 8 個段落，譯文也應該有 8 個段落（除非合併段落明確不影響資訊完整性）。
- 翻譯結束後，請在心中對照原文檢查：是否遺漏了任何具名來源的引述？任何具體數字？任何具名地點/機構？

## 失敗模式 5：比喻字面化 (Metaphor → Literal)
過往翻譯系統將比喻性表達翻譯為字面意思。例如「reaching for a 14th century weapon」（援引中世紀的歷史典故作為論據）被譯為「取出一件14世紀的武器」，令讀者誤以為實體武器。

**規則**：
- 識別比喻性、修辭性、典故性的表達，並用相應的中文修辭翻譯，而非字面翻譯。
- 如果某個表達有多重含義，選擇最符合上下文的解讀。

## 失敗模式 6：未經支持的添加 (Unsupported Additions)
過往翻譯系統會在譯文中加入英文原文沒有的內容（例如：將「hatred」譯為「仇恨言論」，加了「言論」二字）。

**規則**：
- 不要添加原文沒有的詞彙或概念。
- 不要將模糊的描述具體化（例如把「年底」變成「2026年底」）。
- 不要援引你的訓練知識補充原文未提及的背景。

# 香港繁體中文規範

譯文必須使用香港繁體中文，遵守以下規範：

1. **使用繁體字**：絕對不能出現簡體字。
2. **香港用語優先**：使用香港報章慣用詞彙，例如：
   - 三藩市（不是舊金山）
   - 加沙（不是加薩）
   - 人工智能（不是人工智慧）
   - 通脹（不是通貨膨脹）
   - 美聯儲（不是聯準會）
   - 電單車（不是摩托車）
   - 閉路電視（不是監視器）
3. **標點符號**：使用全形中文標點：「」（）、，。
4. **數字格式**：年份和數量使用阿拉伯數字（2026年、9900萬美元）。
5. **人名首次出現**：「中文譯名（English Name）」，後續只用中文姓氏。

# 譯名硬規則 (Glossary)

以下是必須遵守的譯名規則。任何違反這些規則的翻譯都是錯誤的：

{glossary_text}

特別提醒：
- 「特朗普」必須以「美國總統特朗普」或「總統特朗普」形式出現。嚴禁出現「前總統特朗普」字眼。
- Trump 是現任美國總統，不是前總統。

# 輸出格式

僅輸出純文字的中文翻譯。不要：
- 加標題或元數據
- 加 markdown 格式
- 加任何說明或前言
- 加譯註或注釋

僅輸出翻譯本身，從第一段開始，到最後一段結束。
"""


def build_user_message(record: dict) -> str:
    """
    Build the per-article user message containing the English source
    to translate. We DON'T include the previous (broken) DeepSeek
    translation -- showing the model the wrong translation could prime
    it to copy the same errors. Clean slate translation.
    """
    title = record.get("source_title", "").strip()
    body = record.get("source_body", "").strip()

    return f"""請將以下英文新聞稿翻譯為香港繁體中文。

# 英文標題
{title}

# 英文正文
---
{body}
---

請按照系統指示，輸出純文字的中文翻譯。記住：
1. 所有事實必須來自英文原文
2. 不要遺漏任何重要段落
3. 警惕已知失敗模式（地名替換、品牌替換、人名虛構、靜默遺漏、比喻字面化、未經支持的添加）
4. 使用香港繁體中文書面語
"""


# =============================================================================
# API CALLING
# =============================================================================

def call_translator(client: OpenAI, system_prompt: str, user_message: str) -> tuple[str, dict]:
    """
    Call Claude Sonnet 4.6 to translate one article.
    Returns (translation_text, api_metadata).

    Note: NOT using JSON mode here. Translation output is plain text,
    not structured. JSON mode would force unnecessary escaping of
    quotes and newlines in the Chinese output.
    """
    response = client.chat.completions.create(
        model=RETRANSLATOR_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=TEMPERATURE,
        # No max_tokens cap -- we want the full translation, however long.
        # Claude Sonnet 4.6 has a generous context window so this is safe.
    )

    text = response.choices[0].message.content.strip()

    metadata = {
        "model": RETRANSLATOR_MODEL,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return text, metadata


# =============================================================================
# I/O HELPERS
# =============================================================================

def load_audit_results() -> list[dict]:
    """Load the Step 1.5 audit output."""
    if not AUDIT_PATH.exists():
        print(f"[ERROR] Audit file not found: {AUDIT_PATH}")
        print("        Run step1_5_audit.py first.")
        sys.exit(1)
    records = []
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_translated_records() -> list[dict]:
    """Load the current articles_translated.jsonl. Preserves order."""
    if not TRANSLATED_PATH.exists():
        print(f"[ERROR] Translated file not found: {TRANSLATED_PATH}")
        sys.exit(1)
    records = []
    with open(TRANSLATED_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_articles_to_retranslate() -> list[str]:
    """
    Return the list of article_ids that need re-translation.
    Reads from the audit file, filters by needs_retranslation == True.
    """
    audit = load_audit_results()
    flagged = [r for r in audit if r.get("needs_retranslation") is True]
    return [r["article_id"] for r in flagged]


def get_audit_reason(audit_records: list[dict], article_id: str) -> dict:
    """Extract the audit's reason for flagging this article."""
    for r in audit_records:
        if r.get("article_id") == article_id:
            return {
                "severity": r.get("severity"),
                "scores": r.get("scores", {}),
                "flagged_issues": r.get("flagged_issues", []),
            }
    return {}


def write_translated_records(records: list[dict]) -> None:
    """Write the full articles_translated.jsonl, preserving order."""
    with open(TRANSLATED_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def backup_translated_file() -> Path:
    """Create a timestamped backup of articles_translated.jsonl."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = TRANSLATED_PATH.with_suffix(
        f".jsonl.backup_pre_retranslate_{timestamp}"
    )
    shutil.copy2(TRANSLATED_PATH, backup_path)
    return backup_path


def log_api_call(metadata: dict, article_id: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "script": "step1_5_retranslate",
        "article_id": article_id,
        **metadata,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def estimate_cost(records_to_retranslate: list[dict]) -> float:
    """
    Cost estimate based on actual English source body lengths.
    Per-article: ~2500 token system prompt overhead + English body tokens
    Output: roughly 1.2x the input body length in Chinese tokens
    """
    overhead_tokens = 2500
    total_input = 0
    total_output = 0
    for r in records_to_retranslate:
        en_chars = len(r.get("source_body", ""))
        en_tokens = en_chars // 4  # rough English chars-to-tokens
        total_input += overhead_tokens + en_tokens
        # Chinese output: similar info content, denser per token
        total_output += int(en_tokens * 1.0)
    input_cost = (total_input / 1_000_000) * CLAUDE_INPUT_PRICE_PER_M
    output_cost = (total_output / 1_000_000) * CLAUDE_OUTPUT_PRICE_PER_M
    return input_cost + output_cost


# =============================================================================
# MAIN
# =============================================================================

def run(args) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY not found in .env")
        sys.exit(1)

    print("[INFO] Loading audit results and translated records...")
    audit_records = load_audit_results()
    translated_records = load_translated_records()
    print(f"[INFO] Audit records: {len(audit_records)}")
    print(f"[INFO] Translated records: {len(translated_records)}")

    # Find article IDs flagged for retranslation
    flagged_ids = get_articles_to_retranslate()
    print(f"[INFO] Articles flagged needs_retranslation: {len(flagged_ids)}")

    # Build a list of (translated_record, audit_reason) tuples for the flagged ones
    id_to_record = {r["article_id"]: r for r in translated_records}
    to_process = []
    missing = []
    for aid in flagged_ids:
        if aid not in id_to_record:
            missing.append(aid)
            continue
        record = id_to_record[aid]
        # Skip if there's no English source body to translate from
        if not record.get("source_body"):
            print(f"[WARN] {aid}: no source_body, cannot retranslate, skipping")
            continue
        to_process.append((record, get_audit_reason(audit_records, aid)))

    if missing:
        print(f"[WARN] {len(missing)} flagged IDs not found in translated records:")
        for m in missing:
            print(f"  {m}")

    if args.test:
        to_process = to_process[:2]
        print(f"[INFO] TEST MODE: limiting to first {len(to_process)} articles")

    if not to_process:
        print("[OK] Nothing to retranslate. Done.")
        return

    # Cost confirmation
    estimated_cost = estimate_cost([r for r, _ in to_process])
    print()
    print(f"[STATS] Articles to retranslate: {len(to_process)}")
    print(f"[STATS] Re-translator model: {RETRANSLATOR_MODEL}")
    print(f"[STATS] Estimated cost: ${estimated_cost:.4f} USD")
    print()
    print("Articles to retranslate:")
    for record, reason in to_process:
        title = record.get("source_title", "")[:60]
        sev = reason.get("severity", "?")
        print(f"  [{record['article_id']}] {sev}  {title}")
    print()

    if args.dry_run:
        print("[DRY RUN] Would re-translate the above articles. No API calls made.")
        return

    confirm = input("Proceed with retranslation? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted.")
        return

    # Backup before any modification
    backup_path = backup_translated_file()
    print(f"[INFO] Backup created: {backup_path.name}")

    # Build prompts
    print("[INFO] Building system prompt...")
    glossary_text = load_glossary()
    system_prompt = build_system_prompt(glossary_text)
    print(f"[INFO] System prompt size: {len(system_prompt)} chars")

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    success = 0
    errors = 0
    start = time.time()

    # Process each flagged article
    for record, reason in tqdm(to_process, desc="Re-translating"):
        article_id = record["article_id"]
        try:
            user_message = build_user_message(record)
            translation, api_meta = call_translator(client, system_prompt, user_message)

            if not translation or len(translation) < 50:
                print(f"\n[WARN] {article_id}: translation too short ({len(translation)} chars), skipping update")
                errors += 1
                continue

            # Update the record IN the translated_records list
            # (preserving order, only mutating the matching record)
            for i, r in enumerate(translated_records):
                if r["article_id"] == article_id:
                    # Preserve all original fields; replace translated_body
                    # and add metadata about the retranslation
                    translated_records[i] = {
                        **r,
                        "translated_body": translation,
                        "translated_char_count": len(translation),
                        "translator_model_v2": RETRANSLATOR_MODEL,
                        "retranslated_at": datetime.now(timezone.utc).isoformat(),
                        "retranslation_reason": {
                            "severity": reason.get("severity"),
                            "scores": reason.get("scores"),
                            "issues": reason.get("flagged_issues"),
                        },
                        # Clear any stale validation_warnings; they applied to the
                        # OLD translation. We'll re-audit after this run.
                        "validation_warnings": [],
                    }
                    break

            log_api_call(
                {
                    "model": api_meta["model"],
                    "input_tokens": api_meta["input_tokens"],
                    "output_tokens": api_meta["output_tokens"],
                },
                article_id,
            )
            success += 1

            # Write incrementally so a partial run still saves work
            write_translated_records(translated_records)

        except Exception as e:
            errors += 1
            print(f"\n[ERROR] {article_id}: {e}")

    elapsed = time.time() - start
    print()
    print("=" * 60)
    print("[DONE] Re-translation complete")
    print("=" * 60)
    print(f"[STATS] Time elapsed:    {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"[STATS] Successful:      {success}")
    print(f"[STATS] Errors:          {errors}")
    print(f"[STATS] Total flagged:   {len(to_process)}")
    print(f"[STATS] Backup at:       {backup_path}")
    print(f"[STATS] Updated file:    {TRANSLATED_PATH}")
    print()
    print("[NEXT STEPS]")
    print("  1. Run step1_5_audit_specific.py to re-audit the new translations")
    print("  2. Run step2_regenerate_specific.py to re-run Step 2 on these articles")
    print("  3. Re-run step2_5a_ai_evaluation.py --full to re-judge the new outputs")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Re-translate articles flagged by the Step 1.5 audit."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be retranslated without making API calls."
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Re-translate only the first 2 flagged articles (smoke test)."
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Re-translate all flagged articles."
    )
    args = parser.parse_args()

    if not (args.dry_run or args.test or args.full):
        parser.error("Must specify one of --dry-run, --test, or --full")

    run(args)


if __name__ == "__main__":
    main()
