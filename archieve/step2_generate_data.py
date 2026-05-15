#!/usr/bin/env python3
"""
=============================================================
step2_generate_data.py -- Generate Synthetic Training Data
=============================================================

Uses a Teacher model to generate GEO-optimized headlines and
lead paragraphs for each article, following:
  - Your publication's tone (from style_fingerprint.json)
  - Your glossary rules (from glossary.json)
  - GEO format best practices for 2026

USAGE (run in order):
  python step2_generate_data.py --test    Test with 3 articles (free/cheap)
  python step2_generate_data.py --full    All 108 articles

MODEL STRATEGY:
  Primary:  qwen/qwen3.6-plus:free  (FREE on OpenRouter, strong Chinese)
  Fallback: deepseek/deepseek-v3.2  ($0.26/$0.38 per M tokens)

  Free model has rate limits (20 req/min, 200 req/day for free users,
  1000 req/day if you have $10+ credits). The script handles this
  with automatic retries and delays.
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

# Model priority: try free first, fall back to paid
MODELS = [
    {
        "id": "qwen/qwen3.6-plus:free",
        "name": "Qwen 3.6 Plus (FREE)",
        "cost_per_1k_in": 0.0,
        "cost_per_1k_out": 0.0,
    },
    {
        "id": "deepseek/deepseek-v3.2",
        "name": "DeepSeek V3.2",
        "cost_per_1k_in": 0.00026,
        "cost_per_1k_out": 0.00038,
    },
]

# How many headline+lead variations to generate per article
VARIATIONS_PER_ARTICLE = 3

# Delay between API calls (seconds) to respect rate limits
# With $10+ credits: 1000 req/day limit, 20 req/min limit
# 5 seconds = 12 req/min, well under the 20/min limit
DELAY_BETWEEN_CALLS = 5.0

# Retry settings
MAX_RETRIES = 3
RETRY_DELAY = 10  # seconds to wait before retry


# ============================================================
# SYSTEM PROMPT BUILDER
# ============================================================

def build_system_prompt(fingerprint: dict, glossary: dict) -> str:
    """
    Build the system prompt that combines:
    1. Tone fingerprint (from Step 1)
    2. Glossary (fixed translation rules)
    3. GEO format requirements

    WHY THREE SECTIONS:
    - Tone = how to WRITE (voice, vocabulary, attribution style)
    - Glossary = what terms to USE (hard rules, non-negotiable)
    - GEO = how to STRUCTURE (for AI search engine discoverability)

    The Teacher model must satisfy all three simultaneously.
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

    prompt = f"""You are a headline and lead paragraph writer for a Traditional Chinese newspaper.

== TONE RULES (follow strictly) ==
{tone_summary}

Voice: {voice.get('voice_character', '')}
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
1. ONLY use facts, numbers, names, and quotes that appear in the provided article text
2. NEVER invent statistics, dates, or quotes not present in the source article
3. NEVER add information from your training data that is not in the article
4. If the article does not contain a specific number or statistic, do not fabricate one -- use a descriptive phrase instead
5. Names must be spelled exactly as they appear in the article (both Chinese and English)
6. If you are unsure about a translation or term, use the original English in parentheses

== GEO FORMAT RULES (for AI search engine discoverability) ==

HEADLINE requirements:
1. Must directly match or answer a likely user query to an AI search engine
2. Front-load the most important entity or concept within the first 10 characters
3. Include at least one specific number, statistic, or named entity FROM THE ARTICLE
4. Keep between 18-35 characters (including punctuation)
5. Use question-format when the article answers a common question
6. DO NOT use the old newspaper two-clause style (e.g. "X事件Y Y結果Z")
7. Make headlines self-explanatory -- a reader should understand the core news from the headline alone

LEAD PARAGRAPH requirements:
1. First sentence must be a fact-first or definition-first statement
2. Must be self-contained -- an AI engine should be able to extract it as a standalone answer
3. Include at least one verifiable statistic or data point FROM THE ARTICLE (do not invent)
4. Keep to 2-3 sentences maximum (60-120 characters total)
5. Attribution must be specific (name + title + organization when available) and FROM THE ARTICLE
6. No ambiguous pronouns in the first sentence
7. Follow the publication's attribution style from the tone rules above

== OUTPUT FORMAT ==
You must respond with ONLY a valid JSON object, no other text.
Do not include markdown formatting, code blocks, or explanations.
Just the raw JSON object starting with {{ and ending with }}.
"""
    return prompt


def build_user_prompt(article: dict, n_variations: int = 3) -> str:
    """
    Build the user prompt for a single article.
    Sends the full body text so the Teacher has complete context.
    """
    return f"""Generate {n_variations} GEO-optimized headline + lead paragraph variations for this article.

Article body:
{article['body']}

Respond with ONLY this JSON structure (no markdown, no code blocks):
{{
  "variations": [
    {{
      "headline": "GEO-optimized headline in Traditional Chinese",
      "lead_paragraph": "Self-contained lead paragraph, 2-3 sentences",
      "geo_notes": "Brief note on which GEO rule this headline targets"
    }},
    {{
      "headline": "...",
      "lead_paragraph": "...",
      "geo_notes": "..."
    }},
    {{
      "headline": "...",
      "lead_paragraph": "...",
      "geo_notes": "..."
    }}
  ]
}}"""


# ============================================================
# API CALLING WITH RETRY AND FALLBACK
# ============================================================

def call_teacher_model(client, system_prompt: str, user_prompt: str,
                       model_id: str, temperature: float = 0.8) -> dict:
    """
    Call the Teacher model and parse JSON response.

    WHY temperature=0.8:
    We want some creativity in headline variations (unlike Step 1
    which used 0.3 for analytical precision). 0.8 gives diverse
    headlines while staying coherent.

    Returns:
        dict with "variations" key, or None on failure
    """
    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=1500,
        extra_headers={
            "HTTP-Referer": "https://github.com/tc-headline-distillation",
            "X-Title": "TC-Headline-Step2",
        },
    )

    raw = resp.choices[0].message.content
    usage = {
        "input_tokens": getattr(resp.usage, "prompt_tokens", 0),
        "output_tokens": getattr(resp.usage, "completion_tokens", 0),
    }

    # Parse JSON from response
    # Try direct parse first
    try:
        result = json.loads(raw)
        return result, usage
    except json.JSONDecodeError:
        pass

    # Try extracting from code blocks
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if m:
        try:
            result = json.loads(m.group(1))
            return result, usage
        except json.JSONDecodeError:
            pass

    # Try finding JSON object
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            # Try with trailing comma fix
            cleaned = re.sub(r",\s*([}\]])", r"\1", m.group(0))
            result = json.loads(cleaned)
            return result, usage
        except json.JSONDecodeError:
            pass

    return None, usage


def generate_for_article(client, system_prompt: str, article: dict,
                         models: list, n_variations: int = 3) -> dict:
    """
    Generate headline variations for one article with retry and model fallback.

    HOW FALLBACK WORKS:
    1. Try primary model (free Qwen 3.6 Plus)
    2. If it fails after MAX_RETRIES, try fallback model (DeepSeek V3.2)
    3. If both fail, return None and move on

    This way we get free generation most of the time, and only
    pay for the occasional article where the free model fails.
    """
    user_prompt = build_user_prompt(article, n_variations)

    for model_info in models:
        model_id = model_info["id"]

        for attempt in range(MAX_RETRIES):
            try:
                result, usage = call_teacher_model(
                    client, system_prompt, user_prompt, model_id
                )

                if result and "variations" in result:
                    return {
                        "article_id": article["id"],
                        "article_filename": article["filename"],
                        "original_headline": article["headline"],
                        "model_used": model_id,
                        "variations": result["variations"],
                        "usage": usage,
                        "generated_at": datetime.now().isoformat(),
                    }
                else:
                    print(f"    [WARNING] No valid variations in response (attempt {attempt+1})")

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "rate" in error_str.lower():
                    wait = RETRY_DELAY * (attempt + 1)
                    print(f"    [WARNING] Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                elif "402" in error_str:
                    print(f"    [WARNING] No credits for {model_info['name']}, trying next model...")
                    break  # Skip to next model
                else:
                    print(f"    [WARNING] Error: {error_str[:80]} (attempt {attempt+1})")

            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)

    return None


# ============================================================
# MAIN PIPELINE
# ============================================================

def load_api_key() -> str:
    """Load API key from .env file."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key or "paste-your-real-key" in api_key:
        print("[ERROR] API key not configured. Edit .env file.")
        return ""
    return api_key


def run_generation(max_articles: int = None,
                   output_path: str = "data/synthetic/raw_generations.jsonl"):
    """
    Main generation loop.

    HOW IT WORKS:
    1. Load parsed articles from Step 1 output
    2. Load tone fingerprint and glossary
    3. Build system prompt combining tone + glossary + GEO rules
    4. For each article, call Teacher model to generate variations
    5. Save results incrementally (so nothing is lost on crash)
    6. Print progress and cost summary
    """

    # Load articles
    articles_path = "data/parsed/articles.jsonl"
    if not Path(articles_path).exists():
        print(f"[ERROR] {articles_path} not found. Run step1 first.")
        return

    articles = []
    with open(articles_path, "r", encoding="utf-8") as f:
        for line in f:
            articles.append(json.loads(line))

    if max_articles:
        articles = articles[:max_articles]

    # Load fingerprint
    fp_path = "configs/style_fingerprint.json"
    if not Path(fp_path).exists():
        print(f"[ERROR] {fp_path} not found. Run step1 --full first.")
        return

    with open(fp_path, "r", encoding="utf-8") as f:
        fingerprint = json.load(f)

    # Load glossary
    glossary = {}
    gl_path = "configs/glossary.json"
    if Path(gl_path).exists():
        with open(gl_path, "r", encoding="utf-8") as f:
            glossary = json.load(f)

    # Build system prompt
    system_prompt = build_system_prompt(fingerprint, glossary)

    # Setup API client
    api_key = load_api_key()
    if not api_key:
        return

    try:
        from openai import OpenAI
    except ImportError:
        print("[ERROR] Run: pip install openai")
        return

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    # Check for existing progress (resume support)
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

    remaining = [a for a in articles if a["id"] not in completed_ids]

    # Summary before starting
    is_test = max_articles is not None and max_articles <= 5
    print(f"  Articles to process: {len(remaining)} (of {len(articles)} total)")
    print(f"  Variations per article: {VARIATIONS_PER_ARTICLE}")
    print(f"  Primary model: {MODELS[0]['name']}")
    print(f"  Fallback model: {MODELS[1]['name']}")
    print(f"  Delay between calls: {DELAY_BETWEEN_CALLS}s")
    if is_test:
        print(f"  Mode: TEST")
    else:
        print(f"  Mode: FULL")
        est_time_min = len(remaining) * DELAY_BETWEEN_CALLS / 60
        print(f"  Est time: ~{est_time_min:.0f} minutes")
    print()

    confirm = input("  Proceed? (y/n): ").strip().lower()
    if confirm != "y":
        print("  Cancelled.")
        return

    # Generate
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    total_input_tokens = 0
    total_output_tokens = 0
    success_count = 0
    fail_count = 0
    model_usage = {}  # Track which models were used

    print()
    for i, article in enumerate(remaining):
        progress = f"[{i+1}/{len(remaining)}]"
        hl_preview = article["headline"][:25]
        print(f"  {progress} {article['filename']:20s} ({hl_preview}...)")

        result = generate_for_article(
            client, system_prompt, article, MODELS, VARIATIONS_PER_ARTICLE
        )

        if result:
            # Save incrementally (append mode)
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

            n_vars = len(result["variations"])
            model_name = result["model_used"]
            model_usage[model_name] = model_usage.get(model_name, 0) + 1
            total_input_tokens += result["usage"].get("input_tokens", 0)
            total_output_tokens += result["usage"].get("output_tokens", 0)
            success_count += 1

            # Show first headline as preview
            if result["variations"]:
                first_hl = result["variations"][0]["headline"]
                print(f"           --> {first_hl}")
        else:
            fail_count += 1
            print(f"           --> [FAILED] Skipping this article")

        # Rate limiting delay
        if i < len(remaining) - 1:
            time.sleep(DELAY_BETWEEN_CALLS)

    # Log
    log = {
        "time": datetime.now().isoformat(),
        "step": "data_generation",
        "articles_processed": success_count,
        "articles_failed": fail_count,
        "total_variations": success_count * VARIATIONS_PER_ARTICLE,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "model_usage": model_usage,
    }
    Path("logs").mkdir(exist_ok=True)
    with open("logs/api_calls.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")

    # Summary
    print()
    print("=" * 60)
    print(f"  Generation complete!")
    print(f"  Succeeded: {success_count} articles")
    if fail_count:
        print(f"  Failed:    {fail_count} articles")
    print(f"  Total variations: ~{success_count * VARIATIONS_PER_ARTICLE}")
    print(f"  Tokens: {total_input_tokens:,} in / {total_output_tokens:,} out")
    print(f"  Model usage: {model_usage}")
    print(f"  Output: {output_path}")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Step 2: Generate synthetic training data",
        epilog="""
RUN IN ORDER:
  python step2_generate_data.py --test    Test with 3 articles (free/cheap)
  python step2_generate_data.py --full    All articles
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--test", action="store_true",
                        help="Test with 3 articles")
    parser.add_argument("--full", action="store_true",
                        help="Process all articles")
    parser.add_argument("--model", type=str, default=None,
                        help="Override model (e.g. deepseek/deepseek-v3.2)")
    args = parser.parse_args()

    if not args.test and not args.full:
        parser.print_help()
        return

    print("=" * 60)
    print("  Step 2: Generate Synthetic Training Data")
    print("=" * 60)
    print()

    # Allow model override
    if args.model:
        MODELS.insert(0, {
            "id": args.model,
            "name": f"Custom: {args.model}",
            "cost_per_1k_in": 0,
            "cost_per_1k_out": 0,
        })

    if args.test:
        out_path = "data/synthetic/raw_generations_TEST.jsonl"
        print(f"  [TEST MODE] 3 articles --> {out_path}\n")
        run_generation(max_articles=3, output_path=out_path)
    else:
        out_path = "data/synthetic/raw_generations.jsonl"
        print(f"  [FULL MODE] All articles --> {out_path}\n")
        run_generation(output_path=out_path)

    if args.test:
        print()
        print(f"  Review the output: {out_path}")
        print(f"  Check: Are headlines GEO-optimized?")
        print(f"  Check: Does the tone match your publication?")
        print(f"  Check: Are glossary terms used correctly?")
        print()
        print(f"  If good: python step2_generate_data.py --full")


if __name__ == "__main__":
    main()
