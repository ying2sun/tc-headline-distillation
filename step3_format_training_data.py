"""
Step 3: Format Training Data for QLoRA Fine-Tuning
====================================================

WHAT THIS SCRIPT DOES
---------------------
Takes the 106 GEO articles from Step 2 and packages them as training examples
in the format HuggingFace's TRL/Unsloth/Axolotl libraries expect for fine-tuning
Llama 3.1 8B Instruct.

Each training example is a three-turn conversation:
    system:    the Student's behavioral contract (loaded from configs/system_prompt.txt)
    user:      the Chinese translation (from Step 1.5)
    assistant: the GEO article (from Step 2), as a JSON string

The script also splits the 106 examples into three sets:
    - train  (76 articles, used for weight updates)
    - val    (15 articles, used for early stopping & checkpoint selection in Step 4)
    - test   (15 articles, held out for Step 5a final evaluation, never seen by trainer)

All three files are deterministic given seed=42.

ZERO API COST
-------------
Pure Python. No LLM calls.

USAGE
-----
    python step3_format_training_data.py --test    # preview 3 examples, no files written
    python step3_format_training_data.py           # write train.jsonl / val.jsonl / test.jsonl

SCHEMA ASSUMPTIONS
------------------
articles_translated.jsonl records have:
    article_id, translated_body, ...
full_geo_articles.jsonl records have:
    article_id, generated_headline, generated_body, ...
If schemas change, update the FIELD_NAMES_* constants below.
"""

import argparse
import json
import random
from pathlib import Path

# --- Project paths ---
PROJECT_ROOT = Path(__file__).parent
TRANSLATED_PATH = PROJECT_ROOT / "data" / "parsed" / "articles_translated.jsonl"
GEO_PATH = PROJECT_ROOT / "data" / "synthetic" / "full_geo_articles.jsonl"
SYSTEM_PROMPT_PATH = PROJECT_ROOT / "configs" / "system_prompt.txt"
OUTPUT_DIR = PROJECT_ROOT / "data" / "final"

# --- Field name candidates (primary first, fallbacks after) ---
# Primary names match the actual Step 1.5 / Step 2 output schemas (verified
# by direct inspection). Fallbacks remain in case schemas evolve.
FIELD_NAMES_TRANSLATED = ["translated_body", "translated_chinese", "chinese_text", "text"]
FIELD_NAMES_HEADLINE   = ["generated_headline", "headline", "title"]
FIELD_NAMES_BODY       = ["generated_body", "body_html", "body", "html"]

# --- Split configuration ---
SEED = 42
TEST_COUNT = 15
VAL_COUNT = 15


def load_jsonl(path):
    """Load a JSONL file as a list of dicts. One dict per line."""
    if not path.exists():
        raise FileNotFoundError(f"[ERROR] Input file not found: {path}")
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"[ERROR] Invalid JSON at {path.name} line {line_num}: {e}")
    return records


def load_system_prompt():
    """Load the system prompt from configs/system_prompt.txt."""
    if not SYSTEM_PROMPT_PATH.exists():
        raise FileNotFoundError(
            f"[ERROR] System prompt not found at {SYSTEM_PROMPT_PATH}.\n"
            "        Create this file before running Step 3."
        )
    with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
        prompt = f.read().strip()
    if not prompt:
        raise ValueError(f"[ERROR] System prompt file is empty: {SYSTEM_PROMPT_PATH}")
    return prompt


def get_field(record, candidate_names):
    """Try each candidate field name in order; return the first non-empty value."""
    for name in candidate_names:
        value = record.get(name)
        if value:
            return value
    return ""


def build_example(article_id, translated_text, headline, body_html, system_prompt):
    """
    Build a single training example in the `messages` format.

    The assistant message is a JSON STRING (not a dict) because at inference
    time, the model produces text tokens -- and when we decode those tokens,
    we json.loads() the result to get headline and body_html. Training I/O
    must match inference I/O exactly.
    """
    # ensure_ascii=False keeps Chinese characters readable in the file.
    assistant_content = json.dumps(
        {"headline": headline, "body_html": body_html},
        ensure_ascii=False,
    )

    return {
        "messages": [
            {"role": "system",    "content": system_prompt},
            {"role": "user",      "content": translated_text},
            {"role": "assistant", "content": assistant_content},
        ],
        # Metadata fields for debugging. Trainers ignore unknown top-level keys.
        "article_id": article_id,
        "metadata": {
            "translated_len": len(translated_text),
            "headline_len": len(headline),
            "body_html_len": len(body_html),
            "system_prompt_len": len(system_prompt),
        },
    }


def print_example(ex, truncate_to=None, label=""):
    """Pretty-print a single training example for human inspection."""
    sys_msg = ex["messages"][0]["content"]
    user_msg = ex["messages"][1]["content"]
    asst_msg = ex["messages"][2]["content"]

    print(f"\n{'#' * 72}")
    print(f"# {label} -- article_id: {ex['article_id']}")
    print(f"{'#' * 72}")

    if truncate_to is None:
        print(f"\n--- SYSTEM MESSAGE ({len(sys_msg)} chars) ---")
        print(sys_msg)
        print(f"\n--- USER MESSAGE ({len(user_msg)} chars) ---")
        print(user_msg)
        print(f"\n--- ASSISTANT MESSAGE ({len(asst_msg)} chars) ---")
        print(asst_msg)
    else:
        print(f"\n--- SYSTEM (identical across all examples, shown above) ---  [{len(sys_msg)} chars]")
        print(f"\n--- USER (first {truncate_to} chars of {len(user_msg)} total) ---")
        print(user_msg[:truncate_to] + ("..." if len(user_msg) > truncate_to else ""))
        print(f"\n--- ASSISTANT (first {truncate_to} chars of {len(asst_msg)} total) ---")
        print(asst_msg[:truncate_to] + ("..." if len(asst_msg) > truncate_to else ""))

    print(f"\n--- METADATA ---")
    print(json.dumps(ex["metadata"], indent=2, ensure_ascii=False))


def print_summary(splits):
    """Print summary statistics for each split."""
    print("\n" + "=" * 72)
    print("SUMMARY STATISTICS")
    print("=" * 72)

    for name, records in splits.items():
        if not records:
            continue
        body_lens = [r["metadata"]["body_html_len"] for r in records]
        headline_lens = [r["metadata"]["headline_len"] for r in records]
        translated_lens = [r["metadata"]["translated_len"] for r in records]

        print(f"\n{name}:")
        print(f"  Examples:         {len(records)}")
        print(f"  Translated input: mean={sum(translated_lens) // len(translated_lens):>5} chars, "
              f"min={min(translated_lens):>5}, max={max(translated_lens):>5}")
        print(f"  Headline:         mean={sum(headline_lens) // len(headline_lens):>5} chars, "
              f"min={min(headline_lens):>5}, max={max(headline_lens):>5}")
        print(f"  Body HTML:        mean={sum(body_lens) // len(body_lens):>5} chars, "
              f"min={min(body_lens):>5}, max={max(body_lens):>5}")

    print(f"\nArticle IDs per split (for reproducibility check):")
    for name, records in splits.items():
        ids = [r["article_id"] for r in records]
        if len(ids) > 10:
            preview = ids[:5] + ["..."] + ids[-2:]
        else:
            preview = ids
        print(f"  {name}: {preview}")


def main():
    parser = argparse.ArgumentParser(
        description="Format training data for QLoRA fine-tuning (Step 3)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Preview 3 examples without writing output files",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("STEP 3: FORMAT TRAINING DATA FOR QLORA FINE-TUNING")
    print("=" * 72)

    # ---------- Load inputs ----------
    print(f"\n[INFO] Loading system prompt from {SYSTEM_PROMPT_PATH.name}...")
    system_prompt = load_system_prompt()
    print(f"[OK] System prompt loaded ({len(system_prompt)} characters)")

    print(f"\n[INFO] Loading translated articles from {TRANSLATED_PATH.name}...")
    translated_records = load_jsonl(TRANSLATED_PATH)
    print(f"[OK] Loaded {len(translated_records)} translated articles")

    print(f"\n[INFO] Loading GEO articles from {GEO_PATH.name}...")
    geo_records = load_jsonl(GEO_PATH)
    print(f"[OK] Loaded {len(geo_records)} GEO articles")

    # ---------- Match by article_id ----------
    translated_by_id = {r.get("article_id"): r for r in translated_records if r.get("article_id")}
    geo_by_id = {r.get("article_id"): r for r in geo_records if r.get("article_id")}

    matched_ids = sorted(set(translated_by_id.keys()) & set(geo_by_id.keys()))
    print(f"\n[INFO] Matched {len(matched_ids)} article_ids present in both files")

    missing_in_geo = set(translated_by_id.keys()) - set(geo_by_id.keys())
    missing_in_translated = set(geo_by_id.keys()) - set(translated_by_id.keys())
    if missing_in_geo:
        print(f"[WARNING] {len(missing_in_geo)} translated articles have no GEO version: "
              f"{sorted(missing_in_geo)[:5]}{'...' if len(missing_in_geo) > 5 else ''}")
    if missing_in_translated:
        print(f"[WARNING] {len(missing_in_translated)} GEO articles have no translation: "
              f"{sorted(missing_in_translated)[:5]}{'...' if len(missing_in_translated) > 5 else ''}")

    # ---------- Build training examples ----------
    print(f"\n[INFO] Building training examples...")
    examples = []
    skipped = []
    for article_id in matched_ids:
        t = translated_by_id[article_id]
        g = geo_by_id[article_id]

        translated_text = get_field(t, FIELD_NAMES_TRANSLATED)
        headline = get_field(g, FIELD_NAMES_HEADLINE)
        body_html = get_field(g, FIELD_NAMES_BODY)

        if not translated_text or not headline or not body_html:
            # Give a specific reason for the first few skips -- helps debugging.
            if len(skipped) < 3:
                missing = []
                if not translated_text: missing.append("translated_body")
                if not headline: missing.append("generated_headline")
                if not body_html: missing.append("generated_body")
                print(f"[WARNING] Skipping {article_id}: missing field(s): {missing}")
            skipped.append(article_id)
            continue

        examples.append(build_example(
            article_id=article_id,
            translated_text=translated_text,
            headline=headline,
            body_html=body_html,
            system_prompt=system_prompt,
        ))

    if skipped:
        print(f"[WARNING] Total skipped: {len(skipped)} articles")
    print(f"[OK] Built {len(examples)} training examples")

    # ---------- Validate we have enough examples for the split ----------
    required = TEST_COUNT + VAL_COUNT + 1
    if len(examples) < required:
        raise ValueError(
            f"[ERROR] Only {len(examples)} examples available, but need at least "
            f"{required} ({TEST_COUNT} test + {VAL_COUNT} val + 1 train). "
            "Check that Steps 1.5 and 2 completed successfully."
        )

    # ---------- Deterministic split ----------
    # Shuffle with fixed seed so re-running produces identical splits.
    # Test is sliced first: if articles are added later, the existing test
    # set stays stable (test boundary doesn't move).
    rng = random.Random(SEED)
    shuffled = examples.copy()
    rng.shuffle(shuffled)

    test_set = shuffled[:TEST_COUNT]
    val_set = shuffled[TEST_COUNT:TEST_COUNT + VAL_COUNT]
    train_set = shuffled[TEST_COUNT + VAL_COUNT:]

    print(f"\n[INFO] Deterministic split (seed={SEED}):")
    print(f"       train = {len(train_set)} examples")
    print(f"       val   = {len(val_set)} examples")
    print(f"       test  = {len(test_set)} examples")

    # ---------- Test mode: preview only ----------
    if args.test:
        print("\n" + "=" * 72)
        print("TEST MODE -- SHOWING 3 SAMPLE EXAMPLES (no files written)")
        print("=" * 72)

        print_example(train_set[0], truncate_to=None, label="EXAMPLE 1 (FULL)")
        for i, ex in enumerate(train_set[1:3], start=2):
            print_example(ex, truncate_to=250, label=f"EXAMPLE {i} (ABBREVIATED)")

        print("\n" + "=" * 72)
        print("[INFO] Test mode complete. No files written.")
        print("[INFO] If the examples look correct, run without --test to write the split files.")
        print("=" * 72)
        return

    # ---------- Write output files ----------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {
        "train.jsonl": train_set,
        "val.jsonl": val_set,
        "test.jsonl": test_set,
    }

    for filename, records in splits.items():
        path = OUTPUT_DIR / filename
        with open(path, "w", encoding="utf-8") as f:
            for ex in records:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"[OK] Wrote {len(records)} examples --> {path}")

    # ---------- Summary ----------
    print_summary(splits)

    print(f"\n[DONE] Step 3 complete. Outputs in {OUTPUT_DIR}/")
    print(f"       Next: Step 4 (QLoRA fine-tuning on RunPod)")


if __name__ == "__main__":
    main()
