#!/usr/bin/env python3
"""
=============================================================
step1_tone_extraction.py -- Parse Articles + Extract Tone
=============================================================

USAGE (run in order):
  python step1_tone_extraction.py --parse-only   Test parser (free)
  python step1_tone_extraction.py --test          API with 3 articles (~$0.30)
  python step1_tone_extraction.py --full          API with all articles (~$3)

ARTICLE FORMAT (.txt files):
  .h        --> headline marker
  (lines)   --> headline text
  .t        --> body marker
  (lines)   --> body paragraphs (one per line)
  .c1       --> caption marker (optional, we skip these)
  (lines)   --> caption text

NOTE: Byline like "本報訊" can appear at START or END of body.
We detect and separate it automatically.
=============================================================
"""

import os
import sys
import json
import glob
import re
import argparse
from pathlib import Path
from datetime import datetime


# ============================================================
# ARTICLE PARSER
# ============================================================

def parse_single_article(filepath: str) -> dict:
    """
    Parse one .txt article with .h/.t/.c markup.

    USES A STATE MACHINE:
    We read line by line, tracking which section we're in
    (headline / body / caption). When we hit a marker (.h, .t, .c1),
    we switch sections. Lines accumulate into the current section.

    ENCODING HANDLING:
    Tries utf-8-sig first (handles BOM), then utf-8, then cp950/big5
    (common for Traditional Chinese files on Windows).

    BYLINE DETECTION:
    "本報訊" or similar bylines can appear at the START or END
    of the body section. We detect both cases and separate them.
    """

    # Read file with encoding fallback
    # WHY: Your existing WP code uses robust_decode() for the same
    # reason -- .txt files from different sources may use different
    # encodings. utf-8-sig handles BOM markers that some editors add.
    content_bytes = Path(filepath).read_bytes()
    content_str = None
    for enc in ["utf-8-sig", "utf-8", "cp950", "big5", "gb18030"]:
        try:
            content_str = content_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if content_str is None:
        content_str = content_bytes.decode("utf-8", errors="replace")

    lines = content_str.splitlines()

    # State machine
    current_section = None
    headline_lines = []
    body_lines = []
    captions = {}
    current_cap_key = None

    for line in lines:
        original = line.strip()
        # Match markers -- case-insensitive, strip BOM/hidden chars
        # This matches your WP code's clean_line approach
        clean = original.lower().replace("\ufeff", "")

        if clean == ".h":
            current_section = "headline"
            continue
        elif clean == ".t":
            current_section = "body"
            continue
        elif clean.startswith(".c") and clean[2:].isdigit():
            current_cap_key = int(clean[2:])
            current_section = "caption"
            captions[current_cap_key] = []
            continue

        if current_section == "headline" and original:
            headline_lines.append(original)
        elif current_section == "body" and original:
            body_lines.append(original)
        elif current_section == "caption" and original:
            captions[current_cap_key].append(original)

    # Join headline (some headlines span multiple lines)
    headline = " ".join(headline_lines).strip()

    # Join captions (parsed for completeness but not used in training)
    captions_joined = {k: " ".join(v) for k, v in captions.items()}

    # Clean body: remove "本報訊" and similar byline markers
    # These appear in 3 places: start of body, end of body, or
    # appended to the last paragraph. We just strip them out.
    byline_markers = ["本報訊", "本報記者", "本報綜合報道", "綜合報道", "本報特約記者"]

    content_paragraphs = []
    for p in body_lines:
        cleaned = p
        # Remove if it's a standalone byline line
        is_standalone_byline = any(
            cleaned.startswith(bm) and len(cleaned) <= len(bm) + 10
            for bm in byline_markers
        )
        if is_standalone_byline:
            continue

        # Remove if appended at end of paragraph (e.g. "...之計。本報訊")
        for bm in byline_markers:
            if cleaned.endswith(bm):
                cleaned = cleaned[:-len(bm)].rstrip("。，、；")
                break

        if cleaned:
            content_paragraphs.append(cleaned)

    # Full body text
    full_body = "\n".join(content_paragraphs)

    # Lead paragraph = first content paragraph (after byline removal)
    lead = content_paragraphs[0] if content_paragraphs else ""

    filename = os.path.basename(filepath)
    if not headline:
        print(f"  [WARNING]  No headline in {filename}")
    if not content_paragraphs:
        print(f"  [WARNING]  No body text in {filename}")

    return {
        "filename": filename,
        "headline": headline,
        "body": full_body,
        "lead_paragraph": lead,
        "paragraph_count": len(content_paragraphs),
        "char_count": len(full_body),
        "headline_char_count": len(headline),
        "captions": captions_joined,
    }


def parse_all_articles(input_dir="data/raw_articles",
                       output_path="data/parsed/articles.jsonl") -> list:
    """
    Parse all .txt files and save as JSONL.

    WHAT IS JSONL:
    JSON Lines -- one JSON object per line. It's the standard
    format for ML training data because it's easy to stream
    (read one line at a time) and works with HuggingFace.
    """

    txt_files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))

    if not txt_files:
        print(f"[ERROR] No .txt files found in {input_dir}/")
        print(f"   Place your article files there and run again.")
        return []

    print(f"Found {len(txt_files)} article files\n")

    articles = []
    for filepath in txt_files:
        art = parse_single_article(filepath)
        art["id"] = f"art_{len(articles)+1:04d}"
        articles.append(art)

        # Show parsing result for each file
        hl_preview = art["headline"][:30] + "..." if len(art["headline"]) > 30 else art["headline"]
        print(f"  [OK] {art['filename']:35s}  "
              f"「{hl_preview}」  "
              f"{art['paragraph_count']}段  "
              f"{art['char_count']}字")

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    # Summary stats
    total_chars = sum(a["char_count"] for a in articles)
    avg_chars = total_chars / len(articles) if articles else 0
    avg_hl = sum(a["headline_char_count"] for a in articles) / len(articles) if articles else 0
    avg_para = sum(a["paragraph_count"] for a in articles) / len(articles) if articles else 0

    print(f"\n[STATS] Summary")
    print(f"   Articles:          {len(articles)}")
    print(f"   Avg headline:      {avg_hl:.0f} chars")
    print(f"   Avg body:          {avg_chars:,.0f} chars")
    print(f"   Avg paragraphs:    {avg_para:.1f}")
    print(f"   Saved to:          {output_path}")

    return articles


# ============================================================
# TONE EXTRACTION
# ============================================================

TONE_SYSTEM_PROMPT = """You are a computational linguist specializing in Traditional Chinese (繁體中文) media analysis.

Your task: Analyze a corpus of newspaper articles and extract the publication's WRITING TONE AND VOICE only.

IMPORTANT: Do NOT analyze headline format, headline length, headline structure, or article layout. We will use a completely different format system (GEO-optimized) for headlines and structure. We ONLY need the publication's tone, vocabulary, and writing voice from these articles.

Focus on these dimensions:

1. **Writing Voice & Register**
   - Formality level (1-5 scale with concrete examples from the corpus)
   - Is the voice authoritative, conversational, neutral, or dramatic?
   - Sentence rhythm: does the writing favor short punchy sentences, long compound sentences, or a mix?
   - Emotional register: restrained and factual vs. engaging and vivid

2. **Vocabulary Fingerprint**
   - Characteristic words and phrases unique to this publication
   - Frequency and style of 成語 (four-character idiom) usage
   - Preference for 文言 (classical) vs 白話 (vernacular) constructions
   - Common transitional phrases and connectors between paragraphs
   - Any words or expressions this publication uses that others might not

3. **Attribution & Quotation Style**
   - How sources are introduced (「某某表示」vs「據某某指出」vs「某某說」vs other patterns)
   - How English/foreign names are rendered (parenthetical original? inline? transliteration style?)
   - How direct quotes are woven into the narrative
   - Use of hedging language (似乎、或許、據悉、據了解、據報道)

4. **Chinese Language Preferences**
   - Does this publication lean toward Taiwan/HK Traditional Chinese conventions or Mainland conventions?
   - Specific term preferences (list as many as you can find):
     e.g., does it use 資訊 or 信息? 影片 or 視頻? 軟體 or 軟件? 三藩市 or 舊金山?
   - Place name conventions (how are US cities, states, organizations translated?)
   - Number and date formatting conventions
   - Punctuation preferences (「」vs ""，full-width vs half-width)

5. **Tone Across Topics**
   - Does the tone shift between hard news, community news, and feature stories?
   - How does the publication handle sensitive topics (crime, politics, immigration)?
   - Is there a detectable "house style" that stays consistent across all topics?

Output as a JSON object:

```json
{
  "voice_profile": {
    "formality_level": 4,
    "formality_description": "...",
    "voice_character": "...",
    "sentence_rhythm": "...",
    "emotional_register": "..."
  },
  "vocabulary_fingerprint": {
    "characteristic_phrases": ["...", "...", "..."],
    "idiom_usage": "...",
    "classical_vs_vernacular": "...",
    "transition_phrases": ["...", "..."],
    "unique_expressions": ["...", "..."]
  },
  "attribution_style": {
    "source_introduction_patterns": ["...", "..."],
    "foreign_name_handling": "...",
    "quote_integration": "...",
    "hedging_patterns": ["...", "..."]
  },
  "chinese_preferences": {
    "regional_lean": "...",
    "term_preferences": {"publication_uses": "instead_of"},
    "place_name_conventions": "...",
    "number_date_format": "...",
    "punctuation_style": "..."
  },
  "tone_consistency": {
    "cross_topic_observations": "...",
    "sensitive_topic_handling": "...",
    "house_style_summary": "..."
  },
  "overall_tone_summary": "2-3 sentence summary of this publication's TONE AND VOICE that could be used as a system prompt instruction."
}
```"""


def load_api_key() -> str:
    """
    Load API key securely from .env file.

    HOW IT WORKS:
    python-dotenv reads the .env file and sets its contents
    as environment variables. Your code accesses the key via
    os.environ -- same as a "real" env var, but without you
    having to type `export` in the terminal each time.

    SECURITY:
    - Key lives in .env file, not in terminal history
    - .gitignore prevents .env from going to GitHub
    - You never paste the key in code or command line
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        print("  [WARNING]  python-dotenv not installed. Trying environment only.")

    api_key = os.environ.get("OPENROUTER_API_KEY", "")

    if not api_key or "paste-your-real-key" in api_key or "your-key" in api_key:
        print("[ERROR] API key not configured!")
        print()
        print("   Fix: Open the .env file and paste your real key:")
        print("         OPENROUTER_API_KEY=sk-or-v1-your-actual-key")
        print()
        print("   No key yet? --> https://openrouter.ai/settings/keys")
        return ""

    if not api_key.startswith("sk-or-"):
        print("[WARNING]  Key doesn't look like an OpenRouter key (should start with sk-or-).")
        print("   Double-check your .env file.\n")

    return api_key


def run_tone_extraction(articles: list,
                        max_articles: int = 80,
                        output_path: str = "configs/style_fingerprint.json",
                        model: str = "anthropic/claude-sonnet-4-6") -> dict:
    """
    Send articles to Teacher model and extract style fingerprint.

    WHY temperature=0.3:
    Low temperature = more deterministic, analytical output.
    We want precision here, not creativity. Creativity comes
    in Step 2 when generating headline variations.

    WHY we send headline + first 500 chars only:
    - Full articles would blow up token count (and cost)
    - Style patterns are most visible in headlines and leads
    - 500 chars ~ 1-2 paragraphs, enough for pattern detection
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("[ERROR] Run: pip install openai")
        return {}

    api_key = load_api_key()
    if not api_key:
        return {}

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    # Random sampling instead of first-N to ensure coverage
    # across all branches (ny, sf, la, ca, hl, us, fa, sp, etc.)
    import random
    if len(articles) > max_articles:
        random.seed(42)  # Fixed seed for reproducibility
        selected = random.sample(articles, max_articles)
        # Sort by filename for readable output
        selected.sort(key=lambda a: a["filename"])
    else:
        selected = articles

    # Show prefix coverage so you can verify branch diversity
    prefixes = {}
    for art in selected:
        prefix = art["filename"][:2].lower()
        prefixes[prefix] = prefixes.get(prefix, 0) + 1

    is_test = len(selected) <= 5
    est_cost = "~$0.10-0.30" if is_test else "~$2-4"

    print(f"   Model:    {model}")
    print(f"   Articles: {len(selected)} of {len(articles)} available")
    if not is_test:
        coverage = ", ".join(f"{k}={v}" for k, v in sorted(prefixes.items()))
        print(f"   Coverage: {coverage}")
    print(f"   Mode:     {'TEST' if is_test else 'FULL'}")
    print(f"   Est cost: {est_cost}")
    print()

    # Send BODY TEXT ONLY -- no headlines.
    # We want the Teacher to analyze writing tone and voice,
    # not headline format (which we'll replace with GEO format).
    # Using 800 chars per article gives more text for tone detection.
    parts = []
    for i, art in enumerate(selected):
        body_excerpt = art["body"][:800]
        parts.append(
            f"--- Article {i+1} ({art['filename']}) ---\n"
            f"{body_excerpt}\n"
        )

    # Load glossary if it exists -- include as context so the Teacher
    # can verify whether these terms appear consistently in the articles
    glossary_section = ""
    glossary_path = "configs/glossary.json"
    if Path(glossary_path).exists():
        with open(glossary_path, "r", encoding="utf-8") as f:
            glossary = json.load(f)
        glossary_section = (
            "\n\nADDITIONAL CONTEXT - PUBLICATION GLOSSARY:\n"
            "This publication has a fixed glossary of translation rules. "
            "These are provided for reference so you can verify whether "
            "the articles follow these conventions and note any patterns "
            "in how the publication handles translations beyond this list.\n"
            f"{json.dumps(glossary, ensure_ascii=False, indent=2)}\n"
        )

    user_msg = (
        f"Here are {len(selected)} article body texts from our publication. "
        f"Analyze the WRITING TONE AND VOICE only. "
        f"Do NOT analyze headline format or article structure."
        f"{glossary_section}\n\n"
        + "\n".join(parts)
    )

    # Ask for confirmation before spending money
    confirm = input("   Proceed with API call? (y/n): ").strip().lower()
    if confirm != "y":
        print("   Cancelled. No cost incurred.")
        return {}

    print("\n   Calling OpenRouter... (may take 30-60 seconds)\n")

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": TONE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            max_tokens=4000,
            extra_headers={
                "HTTP-Referer": "https://github.com/tc-headline-distillation",
                "X-Title": "TC-Headline-Step1",
            },
        )

        raw = resp.choices[0].message.content

        # Always save the raw response first, so nothing is lost
        raw_path = output_path.replace(".json", "_raw_response.txt")
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(raw)

        # Extract JSON from response
        # Model may wrap in ```json ... ``` blocks
        m = re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL)
        if m:
            json_str = m.group(1)
        else:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                json_str = m.group(0)
            else:
                print(f"  [WARNING] Couldn't find JSON in response.")
                print(f"      Raw response saved to: {raw_path}")
                print(f"      You can extract the JSON manually.")
                return {}

        # Try parsing JSON, with repair attempts if it fails
        fingerprint = None
        try:
            fingerprint = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"  [WARNING] JSON parse error: {e}")
            print(f"  Attempting to repair...")

            # Common fixes for malformed JSON from LLMs:
            repaired = json_str

            # Fix 1: Remove trailing commas before } or ]
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)

            # Fix 2: Fix unescaped newlines inside strings
            # (replace literal newlines between quotes with \\n)
            repaired = repaired.replace("\n", "\\n")
            # But preserve structural newlines by restoring them
            # between } and { or after [ and before ]
            repaired = repaired.replace("\\n", "\n")
            # Actually, simpler: just try without newline fix first

            # Try the trailing comma fix
            try:
                repaired = re.sub(r",\s*([}\]])", r"\1", json_str)
                fingerprint = json.loads(repaired)
                print("  [OK] Repaired by removing trailing commas.")
            except json.JSONDecodeError:
                pass

            # Fix 3: Try removing any control characters
            if fingerprint is None:
                try:
                    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", json_str)
                    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
                    fingerprint = json.loads(cleaned)
                    print("  [OK] Repaired by cleaning control characters.")
                except json.JSONDecodeError:
                    pass

            if fingerprint is None:
                print(f"  [ERROR] Could not repair JSON automatically.")
                print(f"  Raw response saved to: {raw_path}")
                print()
                print(f"  HOW TO FIX MANUALLY:")
                print(f"  1. Open {raw_path} in a text editor")
                print(f"  2. Find the JSON object (starts with {{ ends with }})")
                print(f"  3. Paste it into a JSON validator like jsonlint.com")
                print(f"  4. Fix the error and save as {output_path}")
                print()
                print(f"  OR: Just run this script again -- the model may")
                print(f"  produce valid JSON on the next attempt.")
                return {}

        # Add metadata so we remember how this was generated
        fingerprint["_metadata"] = {
            "generated_at": datetime.now().isoformat(),
            "model": model,
            "articles_analyzed": len(selected),
            "mode": "test" if is_test else "full",
            "filenames": [a["filename"] for a in selected],
        }

        # Save fingerprint
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(fingerprint, f, ensure_ascii=False, indent=2)

        # Log API usage (for cost tracking)
        log = {
            "time": datetime.now().isoformat(),
            "step": "tone_extraction",
            "model": model,
            "articles": len(selected),
            "input_tokens": getattr(resp.usage, "prompt_tokens", "?"),
            "output_tokens": getattr(resp.usage, "completion_tokens", "?"),
        }
        Path("logs").mkdir(exist_ok=True)
        with open("logs/api_calls.jsonl", "a") as f:
            f.write(json.dumps(log) + "\n")

        print(f"[DONE] Style fingerprint saved to: {output_path}")
        print(f"   Tokens used: {log['input_tokens']} in / {log['output_tokens']} out")

        if "overall_summary" in fingerprint:
            print(f"\n[NOTE] Publication voice summary:")
            print(f"   {fingerprint['overall_summary']}")

        return fingerprint

    except Exception as e:
        print(f"[ERROR] API error: {e}")
        print()
        print("   Common fixes:")
        print("   - Check API key in .env")
        print("   - Make sure you have credits on OpenRouter")
        print("   - Check internet connection")
        return {}


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Step 1: Parse articles & extract tone fingerprint",
        epilog="""
RUN IN ORDER:
  python step1_tone_extraction.py --parse-only   Test parser (free)
  python step1_tone_extraction.py --test          API test, 3 articles (~$0.30)
  python step1_tone_extraction.py --full          Full run, all articles (~$3)
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--parse-only", action="store_true",
                        help="Parse articles only, no API call, no cost")
    parser.add_argument("--test", action="store_true",
                        help="Test: tone extraction with 3 articles (~$0.30)")
    parser.add_argument("--full", action="store_true",
                        help="Full: tone extraction with all articles (~$3)")
    args = parser.parse_args()

    if not args.parse_only and not args.test and not args.full:
        parser.print_help()
        return

    print("=" * 60)
    print("  Step 1: Article Parsing & Tone Extraction")
    print("=" * 60)
    print()

    # --- Parse ---
    print("[INFO] Parsing articles...\n")
    articles = parse_all_articles()

    if not articles:
        return

    if args.parse_only:
        print()
        print("=" * 60)
        print("  [DONE] Parsing complete!")
        print("  Check output: data/parsed/articles.jsonl")
        print()
        print("  If parsing looks correct, run:")
        print("  python step1_tone_extraction.py --test")
        print("=" * 60)
        return

    # --- Tone extraction ---
    if args.test:
        n = min(3, len(articles))
        out_path = "configs/style_fingerprint_TEST.json"
        print(f"\n[TEST] TEST MODE: Using {n} articles --> {out_path}\n")
    else:  # --full
        n = min(80, len(articles))
        out_path = "configs/style_fingerprint.json"
        print(f"\n[SEARCH] FULL MODE: Using {n} articles --> {out_path}\n")

        if len(articles) < 20:
            print(f"  [WARNING]  Only {len(articles)} articles found.")
            print(f"     50-100 recommended for reliable results.\n")

        if Path(out_path).exists():
            ow = input("  Overwrite existing fingerprint? (y/n): ").strip().lower()
            if ow != "y":
                print("  Cancelled. Existing file unchanged.")
                return

    result = run_tone_extraction(articles, max_articles=n, output_path=out_path)

    if result:
        print()
        print("=" * 60)
        if args.test:
            print(f"  [DONE] TEST COMPLETE!")
            print(f"  Review the output: {out_path}")
            print()
            print("  Things to check:")
            print("  - Does the style analysis match your publication?")
            print("  - Are the headline pattern examples accurate?")
            print("  - Are the vocabulary preferences correct?")
            print()
            print("  If it looks good:")
            print("  python step1_tone_extraction.py --full")
        else:
            print(f"  [DONE] STEP 1 COMPLETE!")
            print(f"  Style fingerprint: {out_path}")
            print()
            print("  NEXT: Step 2 -- Generate synthetic training data")
            print("  Script: step2_generate_data.py (coming next)")
        print("=" * 60)


if __name__ == "__main__":
    main()
