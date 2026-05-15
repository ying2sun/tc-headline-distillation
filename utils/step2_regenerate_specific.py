"""
step2_regenerate_specific.py
============================

Re-run Step 2 (GEO article generation) on specific articles after
their translations have been replaced.

WHY THIS EXISTS
---------------
After step1_5_retranslate.py replaces broken translations, the
corresponding Step 2 outputs in full_geo_articles.jsonl are now stale --
they were generated from the OLD broken translations. We need to
regenerate them from the NEW clean translations.

The existing step2_generate_full_geo.py has a --regenerate-failed
flag, but that only re-processes articles where needs_regeneration is
True in the existing output. Our re-translated articles already
PASSED Step 2's validator (the broken translations were structurally
valid), so they don't have needs_regeneration set.

This script bridges that gap: it identifies articles that were
re-translated (translator_model_v2 field set in articles_translated.jsonl)
and forces Step 2 to regenerate them.

WHAT THIS SCRIPT DOES
---------------------
1. Reads articles_translated.jsonl, finds records with translator_model_v2
2. Reads full_geo_articles.jsonl
3. Removes the existing Step 2 output records for those article_ids
   (with backup of the file first)
4. Imports Step 2's generation logic and runs it on just those articles

USAGE
-----
    python step2_regenerate_specific.py --dry-run   # show plan
    python step2_regenerate_specific.py             # regenerate

The script asks for cost confirmation before making API calls.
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
GENERATED_PATH = PROJECT_ROOT / "data" / "synthetic" / "full_geo_articles.jsonl"


def import_step2():
    """Import the Step 2 generator module without triggering its CLI."""
    import importlib.util
    script_path = PROJECT_ROOT / "step2_generate_full_geo.py"
    if not script_path.exists():
        print(f"[ERROR] step2_generate_full_geo.py not found at: {script_path}")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("step2_module", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_translated_records() -> list[dict]:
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


def load_generated_records() -> list[dict]:
    if not GENERATED_PATH.exists():
        return []
    records = []
    with open(GENERATED_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_generated_records(records: list[dict]) -> None:
    GENERATED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GENERATED_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_generated_record(record: dict) -> None:
    """Append a single new generated record (used during the run)."""
    with open(GENERATED_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def backup_generated_file() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = GENERATED_PATH.with_suffix(
        f".jsonl.backup_pre_regenerate_{timestamp}"
    )
    shutil.copy2(GENERATED_PATH, backup_path)
    return backup_path


# =============================================================================
# MAIN
# =============================================================================

def run(args) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY not found in .env")
        sys.exit(1)

    step2 = import_step2()

    print("[INFO] Loading translated records and Step 2 outputs...")
    translated = load_translated_records()
    generated = load_generated_records()
    print(f"[INFO] Translated records: {len(translated)}")
    print(f"[INFO] Step 2 output records: {len(generated)}")

    # Find re-translated articles
    retranslated = [r for r in translated if r.get("translator_model_v2")]
    if not retranslated:
        print("[OK] No re-translated articles found (no translator_model_v2 field).")
        print("     Did you run step1_5_retranslate.py first?")
        return

    print(f"[INFO] Re-translated articles to regenerate Step 2 for: {len(retranslated)}")
    retranslated_ids = {r["article_id"] for r in retranslated}

    # Show which articles will be regenerated
    print()
    print("Articles to regenerate Step 2 for:")
    for r in retranslated:
        title = r.get("source_title", "")[:60]
        print(f"  [{r['article_id']}] {title}")

    if args.dry_run:
        print()
        print("[DRY RUN] Would regenerate Step 2 for the above articles. No API calls made.")
        return

    print()
    print(f"[STATS] Articles to regenerate: {len(retranslated)}")
    estimated_cost = step2.estimate_cost(len(retranslated))
    print(f"[STATS] Estimated cost: ${estimated_cost:.4f} USD")
    print()
    confirm = input("Proceed? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted.")
        return

    # Backup the generated file
    if GENERATED_PATH.exists():
        backup_path = backup_generated_file()
        print(f"[INFO] Backup: {backup_path.name}")

    # Remove the old generated records for these IDs
    kept = [r for r in generated if r["article_id"] not in retranslated_ids]
    removed = len(generated) - len(kept)
    write_generated_records(kept)
    print(f"[INFO] Removed {removed} stale Step 2 records, {len(kept)} kept")

    # Build the system prompt once
    print("[INFO] Loading configs and building system prompt...")
    fingerprint_text = step2.load_style_fingerprint()
    glossary_text = step2.load_glossary()
    system_prompt = step2.build_system_prompt(fingerprint_text, glossary_text)
    print(f"[INFO] System prompt size: {len(system_prompt)} chars")

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    success_count = 0
    hard_fail_count = 0
    skipped_count = 0
    error_count = 0
    start_time = time.time()

    for record in tqdm(retranslated, desc="Regenerating Step 2"):
        try:
            output_record = step2.process_article(client, system_prompt, record)

            if output_record["stats"].get("skipped"):
                skipped_count += 1
            elif output_record["needs_regeneration"]:
                hard_fail_count += 1
            else:
                success_count += 1

            append_generated_record(output_record)
            step2.log_api_call(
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
            append_generated_record({
                "article_id": record["article_id"],
                "source_url": record.get("source_url"),
                "error": str(e),
                "needs_regeneration": True,
                "validation_warnings": [f"ERROR: {e}"],
                "generate_date": datetime.now(timezone.utc).isoformat(),
            })

    elapsed = time.time() - start_time
    print()
    print("=" * 60)
    print("[DONE] Step 2 regeneration complete")
    print("=" * 60)
    print(f"[STATS] Time elapsed:    {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"[STATS] Successful:      {success_count}")
    print(f"[STATS] Hard failures:   {hard_fail_count}")
    print(f"[STATS] Skipped (empty): {skipped_count}")
    print(f"[STATS] Errors:          {error_count}")
    print()
    if hard_fail_count > 0:
        print(f"[WARN] {hard_fail_count} regenerated articles failed Step 2 validation.")
        print(f"       Run step2_generate_full_geo.py --regenerate-failed to retry.")
    else:
        print("[OK] All regenerated articles passed Step 2 validation.")
        print("     Next: re-run step2_5a_ai_evaluation.py on the new outputs.")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate Step 2 output for re-translated articles."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show plan without making API calls."
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
