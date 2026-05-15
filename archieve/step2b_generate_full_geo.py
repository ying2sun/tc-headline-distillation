#!/usr/bin/env python3
"""
=============================================================
step2b_generate_full_geo.py -- Generate Full GEO Articles
=============================================================

Takes Step 2 output (headline + lead variations) and expands
each into a full GEO-formatted article body with HTML structure.

WHAT IT PRODUCES:
For each source article, generates a complete article with:
  - The chosen headline (from Step 2)
  - The chosen lead paragraph (from Step 2)
  - A "本文核心內容" TL;DR bullet list (3 key facts)
  - 2-4 H2 sections with semantic headings
  - An FAQ block with question-answer pairs
  - All in HTML format ready for publishing

THIS IS THE FINAL TRAINING DATA:
The output of this step is what we'll use to fine-tune the
Student model in Step 4. Each example pairs an old-format
article body with its new GEO-format version.

USAGE:
  python step2b_generate_full_geo.py --test                Test 3 articles (free)
  python step2b_generate_full_geo.py --full --variation 1  All 108, var 1
  python step2b_generate_full_geo.py --full --variation 2  Run 2: var 2
  python step2b_generate_full_geo.py --full --variation 3  Run 3: var 3

ITERATIVE APPROACH:
Run 1 (variation 1) gives you 108 examples to start fine-tuning.
If results are weak, run again with variation 2 to double the data.
This is the 2025-2026 research-recommended "active synthetic data"
approach -- start small, scale only if needed.
=============================================================
"""

import os
import sys
import json
import re
import time
import argparse
from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

# Model priority chain for Step 2b.
#
# PRIMARY: DeepSeek V3.2 ($0.26/$0.38 per M tokens)
#   - Reliable, cheap, strong Chinese capabilities
#   - Estimated ~$0.23 for all 108 articles
#
# FALLBACK: MiniMax M2.5 ($0.30/$1.10 per M tokens)
#   - Different provider than DeepSeek (independent failure modes)
#   - Topped OpenRouter Chinese-language rankings in Feb 2026
#   - Slightly higher output cost but still cheap
#   - Only used if DeepSeek has an outage
#
# WHY NOT QWEN FREE:
# Qwen 3.6 Plus free returned consistent 404 errors during Step 2b testing
# ("The free model has been deprecated"). Even though the model still
# appears in OpenRouter's listings, the endpoint is unreliable. Removed
# from the chain to avoid wasting retry time on a broken endpoint.
#
# COST ESTIMATE for 108 articles:
#   Best case (all DeepSeek):  ~$0.23
#   Worst case (all MiniMax):  ~$0.31
#   Realistic (95% DeepSeek):  ~$0.24
MODELS = [
    {
        "id": "deepseek/deepseek-v3.2",
        "name": "DeepSeek V3.2 (primary)",
        "cost_in_per_1m": 0.26,
        "cost_out_per_1m": 0.38,
    },
    {
        "id": "minimax/minimax-m2.5",
        "name": "MiniMax M2.5 (fallback)",
        "cost_in_per_1m": 0.30,
        "cost_out_per_1m": 1.10,
    },
]

# Delay between calls
# DeepSeek V3.2 has generous rate limits (paid tier), so shorter delay
# Free Qwen fallback has strict limits (20/min), but we only use it as fallback
DELAY_BETWEEN_CALLS = 2.0

MAX_RETRIES = 3
RETRY_DELAY = 10


# ============================================================
# THE GEO FORMAT SPECIFICATION
# ============================================================

GEO_FORMAT_SPEC = """== GEO-OPTIMIZED ARTICLE FORMAT (mandatory structure) ==

Generate the article as an HTML structure with these EXACT components in order:

1. **Lead paragraph** (Layer 1: Quick Answer for AI extraction)
   - Wrapped in <p>...</p>
   - Definition-first or fact-first opening sentence
   - 2-3 sentences total
   - Self-contained: an AI engine should be able to extract it as a complete answer
   - Includes at least one specific number, statistic, or named entity from the article
   - Use the lead paragraph from the provided variation as your starting point

2. **TL;DR bullet list** (Layer 1 continued)
   - Wrapped in <p><strong>本文核心內容：</strong></p>
   - Followed by <ul> with exactly 3 <li> items
   - Each bullet point: ONE concrete fact with a specific number, name, or data point from the article
   - Bullet points should NOT repeat the lead paragraph -- they should add new information
   - Each bullet should be a complete, standalone fact (10-25 characters typically)

3. **Main body sections** (Layer 2: Deep Dive)
   - 2-4 <h2>...</h2> sections, depending on article length
   - H2 headings should be SEMANTIC and natural -- they can be:
     * Question form: "為何加州積雪量創歷史新低？"
     * Declarative: "聯邦撥款大幅削減衝擊地方政府"
     * Topic-based: "受影響的主要產業"
   - Choose heading style based on what fits the content best -- don't force one style
   - Each <h2> followed by 1-2 <p> paragraphs of content
   - Content should expand on facts from the article with proper attribution
   - Maintain the publication's tone throughout

4. **FAQ section** (Layer 3: Citation booster)
   - Start with <h2>常見問題</h2>
   - 2-3 question-answer pairs
   - Format each as:
     <p><strong>Q: [question]</strong></p>
     <p>A: [concise answer]</p>
   - Questions should mirror likely AI search queries about this topic
   - Answers should be 1-2 sentences, factual, extractable

CRITICAL RULES:
- Use ONLY facts from the source article -- do NOT invent statistics, dates, or quotes
- Maintain Hong Kong Traditional Chinese throughout
- Follow ALL glossary translation rules strictly
- The article body should be 600-1000 characters total (excluding HTML tags)
- All Chinese punctuation should be full-width 「」，。、
"""


# ============================================================
# SYSTEM PROMPT BUILDER
# ============================================================

def build_system_prompt(fingerprint: dict, glossary: dict) -> str:
    """
    Build the comprehensive system prompt for full GEO article generation.

    Combines: tone fingerprint + glossary + factual rules + GEO format spec
    """

    tone_summary = fingerprint.get("overall_tone_summary", "")
    voice = fingerprint.get("voice_profile", {})
    vocab = fingerprint.get("vocabulary_fingerprint", {})
    attribution = fingerprint.get("attribution_style", {})
    chinese_prefs = fingerprint.get("chinese_preferences", {})

    # Build glossary string
    glossary_lines = []
    for section in ["person_names", "place_names", "terms"]:
        if section in glossary:
            for eng, chi in glossary[section].items():
                glossary_lines.append(f"  {eng} = {chi}")
    if "title_rules" in glossary:
        for person, rule in glossary["title_rules"].items():
            glossary_lines.append(f"  [{person} rule] {rule}")
    glossary_text = "\n".join(glossary_lines)

    # US state names
    state_lines = []
    if "us_state_names" in glossary:
        for eng, chi in glossary["us_state_names"].items():
            state_lines.append(f"{eng}={chi}")
    state_text = " | ".join(state_lines)

    prompt = f"""You are an editor for a Traditional Chinese newspaper. Your task is to rewrite news articles in a GEO-optimized format that combines the publication's editorial tone with modern AI search engine discoverability.

== TONE RULES (follow strictly) ==
{tone_summary}

Voice character: {voice.get('voice_character', '')}
Formality: {voice.get('formality_description', '')}
Emotional register: {voice.get('emotional_register', '')}

Vocabulary patterns to use:
- Characteristic phrases: {', '.join(vocab.get('characteristic_phrases', [])[:10])}
- Transition words: {', '.join(vocab.get('transition_phrases', [])[:8])}
- Unique expressions: {', '.join(vocab.get('unique_expressions', [])[:8])}

Attribution style:
- Patterns: {', '.join(attribution.get('source_introduction_patterns', [])[:6])}
- Foreign names: {attribution.get('foreign_name_handling', '')}
- Hedging: {', '.join(attribution.get('hedging_patterns', [])[:6])}

Chinese preferences:
- Regional: {chinese_prefs.get('regional_lean', '')}
- Punctuation: {chinese_prefs.get('punctuation_style', '')}

== GLOSSARY (mandatory translations, never deviate) ==
{glossary_text}

US State Names (mandatory):
{state_text}

== FACTUAL ACCURACY RULES (critical) ==
1. ONLY use facts, numbers, names, and quotes that appear in the provided source article
2. NEVER invent statistics, dates, or quotes not present in the source
3. NEVER add information from your training data that is not in the article
4. If the article does not contain a specific number, do not fabricate one -- use a descriptive phrase instead
5. Names must be spelled exactly as they appear in the source (both Chinese and English)
6. Direct quotes must be word-for-word from the source article

{GEO_FORMAT_SPEC}

== OUTPUT FORMAT ==
You must respond with ONLY a valid JSON object containing the headline and full HTML body.
Do not include markdown code blocks, explanations, or any other text.
Just the raw JSON object starting with {{ and ending with }}.
"""
    return prompt


def build_user_prompt(article: dict, variation: dict) -> str:
    """
    Build the user prompt with the source article and chosen variation.
    """
    return f"""Generate a full GEO-formatted article based on the source below.

== SOURCE ARTICLE BODY ==
{article['body']}

== CHOSEN HEADLINE (use this as-is) ==
{variation['headline']}

== CHOSEN LEAD PARAGRAPH (use this as the starting point of your output) ==
{variation['lead_paragraph']}

Now generate the complete GEO-formatted article. Use the headline and lead paragraph above as your starting point, then add the TL;DR bullet list, 2-4 H2 body sections, and FAQ block as specified.

Respond with ONLY this JSON structure:
{{
  "headline": "<the headline (same as chosen)>",
  "html_body": "<the complete HTML body starting with the lead <p>, including TL;DR list, H2 sections, and FAQ block>",
  "section_count": <number of H2 sections excluding FAQ>,
  "faq_count": <number of Q-A pairs in FAQ section>
}}"""


# ============================================================
# API CALLING WITH RETRY
# ============================================================

def call_teacher(client, system_prompt: str, user_prompt: str,
                 model_id: str, temperature: float = 0.7) -> tuple:
    """
    Call the Teacher model and parse JSON response.

    Returns: (result_dict, usage_dict) or (None, None) on parse failure
    """
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=3000,  # Full GEO articles need more tokens than headlines
        extra_headers={
            "HTTP-Referer": "https://github.com/tc-headline-distillation",
            "X-Title": "TC-Headline-Step2b-FullGEO",
        },
    )

    raw = resp.choices[0].message.content
    usage = {
        "input_tokens": getattr(resp.usage, "prompt_tokens", 0),
        "output_tokens": getattr(resp.usage, "completion_tokens", 0),
    }

    # Try direct parse
    try:
        result = json.loads(raw)
        return result, usage
    except json.JSONDecodeError:
        pass

    # Try extracting from code blocks
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1)), usage
        except json.JSONDecodeError:
            pass

    # Try finding JSON object with repair
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            cleaned = re.sub(r",\s*([}\]])", r"\1", m.group(0))
            return json.loads(cleaned), usage
        except json.JSONDecodeError:
            pass

    return None, usage


def generate_full_geo(client, system_prompt: str, article: dict,
                      variation: dict, models: list) -> dict:
    """
    Generate a full GEO article with retry and model fallback.
    """
    user_prompt = build_user_prompt(article, variation)

    for model_info in models:
        model_id = model_info["id"]

        for attempt in range(MAX_RETRIES):
            try:
                result, usage = call_teacher(
                    client, system_prompt, user_prompt, model_id
                )

                if result and "html_body" in result:
                    return {
                        "article_id": article["id"],
                        "article_filename": article["filename"],
                        "original_headline": article["headline"],
                        "original_body": article["body"],
                        "model_used": model_id,
                        "headline": result.get("headline", variation["headline"]),
                        "html_body": result["html_body"],
                        "section_count": result.get("section_count", 0),
                        "faq_count": result.get("faq_count", 0),
                        "source_variation": variation,
                        "usage": usage,
                        "generated_at": datetime.now().isoformat(),
                    }
                else:
                    print(f"      [WARNING] Invalid response (attempt {attempt+1})")

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "rate" in error_str.lower():
                    wait = RETRY_DELAY * (attempt + 1)
                    print(f"      [WARNING] Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                elif "402" in error_str:
                    print(f"      [WARNING] No credits for {model_info['name']}, trying next model...")
                    break
                else:
                    print(f"      [WARNING] Error: {error_str[:80]} (attempt {attempt+1})")

            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)

    return None


# ============================================================
# MAIN PIPELINE
# ============================================================

def load_api_key() -> str:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or "paste-your-real-key" in key:
        print("[ERROR] API key not configured in .env")
        return ""
    return key


def run_generation(variation_index: int = 0,
                   max_articles: int = None,
                   output_path: str = None):
    """
    Main generation loop.

    Args:
        variation_index: Which Step 2 variation to use (0, 1, or 2)
        max_articles: Limit for testing
        output_path: Where to save (auto-generated if None)
    """

    if output_path is None:
        if max_articles and max_articles <= 5:
            output_path = f"data/synthetic/full_geo_TEST_var{variation_index+1}.jsonl"
        else:
            output_path = f"data/synthetic/full_geo_run{variation_index+1}.jsonl"

    # Load Step 2 generations
    step2_path = "data/synthetic/raw_generations.jsonl"
    if not Path(step2_path).exists():
        print(f"[ERROR] {step2_path} not found. Run step2 first.")
        return

    step2_data = []
    with open(step2_path, "r", encoding="utf-8") as f:
        for line in f:
            step2_data.append(json.loads(line))

    if max_articles:
        step2_data = step2_data[:max_articles]

    # Load parsed articles (for full body text)
    articles_map = {}
    with open("data/parsed/articles.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            art = json.loads(line)
            articles_map[art["id"]] = art

    # Load tone fingerprint
    fp_path = "configs/style_fingerprint.json"
    if not Path(fp_path).exists():
        print(f"[ERROR] {fp_path} not found. Run step1 first.")
        return
    with open(fp_path, "r", encoding="utf-8") as f:
        fingerprint = json.load(f)

    # Load glossary
    glossary = {}
    if Path("configs/glossary.json").exists():
        with open("configs/glossary.json", "r", encoding="utf-8") as f:
            glossary = json.load(f)

    # Build system prompt
    system_prompt = build_system_prompt(fingerprint, glossary)

    # Resume support
    completed_ids = set()
    if Path(output_path).exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    completed_ids.add(entry["article_id"])
                except:
                    pass
        if completed_ids:
            print(f"  Found {len(completed_ids)} already completed. Resuming...\n")

    remaining = [g for g in step2_data if g["article_id"] not in completed_ids]

    # Pre-flight check: make sure all articles have the requested variation
    valid_remaining = []
    skipped_no_variation = 0
    for gen in remaining:
        if len(gen.get("variations", [])) > variation_index:
            valid_remaining.append(gen)
        else:
            skipped_no_variation += 1

    is_test = max_articles is not None and max_articles <= 5

    print(f"  Variation index:    {variation_index} (variation #{variation_index+1})")
    print(f"  Articles to process: {len(valid_remaining)} (of {len(step2_data)} total)")
    if skipped_no_variation:
        print(f"  Skipped (missing variation): {skipped_no_variation}")
    print(f"  Primary model:      {MODELS[0]['name']}")
    print(f"  Fallback model:     {MODELS[1]['name']}")
    print(f"  Delay between calls: {DELAY_BETWEEN_CALLS}s")
    print(f"  Output path:        {output_path}")
    if is_test:
        print(f"  Mode: TEST")
        # 3 articles * ~5500 tokens * DeepSeek V3.2 pricing
        print(f"  Est cost: ~$0.01 (DeepSeek V3.2)")
    else:
        est_min = len(valid_remaining) * (DELAY_BETWEEN_CALLS + 15) / 60
        # Rough estimate: ~4000 in + ~1500 out per article
        # DeepSeek V3.2: $0.26/M in + $0.38/M out
        est_cost = len(valid_remaining) * (4000 * 0.00000026 + 1500 * 0.00000038)
        print(f"  Mode: FULL")
        print(f"  Est time: ~{est_min:.0f} minutes")
        print(f"  Est cost: ~${est_cost:.2f} (DeepSeek V3.2)")
    print()

    confirm = input("  Proceed? (y/n): ").strip().lower()
    if confirm != "y":
        print("  Cancelled.")
        return

    # Setup client
    api_key = load_api_key()
    if not api_key:
        return

    try:
        from openai import OpenAI
    except ImportError:
        print("[ERROR] Run: pip install openai")
        return

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    # Generate
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    success = 0
    failed = 0
    total_in = 0
    total_out = 0
    model_usage = {}

    print()
    for i, gen in enumerate(valid_remaining):
        article_id = gen["article_id"]
        filename = gen["article_filename"]

        if article_id not in articles_map:
            print(f"  [{i+1}/{len(valid_remaining)}] {filename:20s} -- article not found, skipping")
            continue

        article = articles_map[article_id]
        variation = gen["variations"][variation_index]

        progress = f"[{i+1}/{len(valid_remaining)}]"
        hl_preview = variation["headline"][:30]
        print(f"  {progress} {filename:20s} {hl_preview}...")

        result = generate_full_geo(client, system_prompt, article, variation, MODELS)

        if result:
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

            model_used = result["model_used"]
            model_usage[model_used] = model_usage.get(model_used, 0) + 1
            total_in += result["usage"].get("input_tokens", 0)
            total_out += result["usage"].get("output_tokens", 0)
            success += 1

            sec_count = result.get("section_count", "?")
            faq_count = result.get("faq_count", "?")
            body_len = len(result.get("html_body", ""))
            print(f"           --> [OK] {sec_count} sections, {faq_count} FAQ, {body_len} chars")
        else:
            failed += 1
            print(f"           --> [FAILED] Skipping")

        if i < len(valid_remaining) - 1:
            time.sleep(DELAY_BETWEEN_CALLS)

    # Log
    log = {
        "time": datetime.now().isoformat(),
        "step": "step2b_full_geo",
        "variation_used": variation_index,
        "succeeded": success,
        "failed": failed,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "model_usage": model_usage,
    }
    Path("logs").mkdir(exist_ok=True)
    with open("logs/api_calls.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")

    # Summary
    print()
    print("=" * 60)
    print(f"  Step 2b Generation Complete!")
    print(f"  Variation used: #{variation_index+1}")
    print(f"  Succeeded:      {success}")
    if failed:
        print(f"  Failed:         {failed}")
    print(f"  Tokens:         {total_in:,} in / {total_out:,} out")
    print(f"  Model usage:    {model_usage}")
    print(f"  Output:         {output_path}")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Step 2b: Generate full GEO-formatted article bodies",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
USAGE:
  python step2b_generate_full_geo.py --test
      Test with 3 articles using variation 1

  python step2b_generate_full_geo.py --full --variation 1
      Run 1: Generate 108 articles using variation 1 of each Step 2 output

  python step2b_generate_full_geo.py --full --variation 2
      Run 2 (optional): Generate 108 more using variation 2

  python step2b_generate_full_geo.py --full --variation 3
      Run 3 (optional): Generate 108 more using variation 3

NOTE: Each run is independent and uses a different output file:
  - Run 1: data/synthetic/full_geo_run1.jsonl
  - Run 2: data/synthetic/full_geo_run2.jsonl
  - Run 3: data/synthetic/full_geo_run3.jsonl
        """
    )
    parser.add_argument("--test", action="store_true",
                        help="Test mode: 3 articles only")
    parser.add_argument("--full", action="store_true",
                        help="Full mode: all 108 articles")
    parser.add_argument("--variation", type=int, default=1,
                        choices=[1, 2, 3],
                        help="Which Step 2 variation to use (1, 2, or 3, default: 1)")
    args = parser.parse_args()

    if not args.test and not args.full:
        parser.print_help()
        return

    print("=" * 60)
    print("  Step 2b: Generate Full GEO Articles")
    print("=" * 60)
    print()

    # Convert 1-indexed to 0-indexed
    variation_index = args.variation - 1

    if args.test:
        print(f"  [TEST MODE] 3 articles using variation #{args.variation}\n")
        run_generation(
            variation_index=variation_index,
            max_articles=3,
        )
        print()
        print(f"  Review the output to verify:")
        print(f"  - Lead paragraph is properly formed")
        print(f"  - TL;DR bullet list has 3 specific facts")
        print(f"  - 2-4 H2 sections with semantic headings")
        print(f"  - FAQ block at the end")
        print(f"  - Glossary terms are correct (三藩市 not 舊金山, etc.)")
        print(f"  - No hallucinated facts")
        print()
        print(f"  If quality is good: python step2b_generate_full_geo.py --full --variation {args.variation}")
    else:
        print(f"  [FULL MODE] All articles using variation #{args.variation}\n")
        run_generation(variation_index=variation_index)


if __name__ == "__main__":
    main()
