"""
revalidate_step2.py
===================

Re-run the Step 2 validator on an existing full_geo_articles.jsonl file
without regenerating any content. This is useful after patching the
validator (e.g. to fix calibration issues like overly-strict body length
cap, headline cap, or numeric fidelity false positives) so you can
recover the correct validation results without making API calls.

WHAT IT DOES
------------
1. Loads data/synthetic/full_geo_articles.jsonl
2. For each record, runs the CURRENT patched validator from
   step2_generate_full_geo.py against the stored generated_headline
   and generated_body
3. Updates each record's validation_warnings and needs_regeneration
   fields in place
4. Creates a timestamped backup of the original file
5. Writes the updated records back

WHY THIS EXISTS
---------------
When the validator has false positives or overly-strict thresholds,
the naive fix is to re-generate everything. That costs API calls and
time. But the generated CONTENT is fine -- only the VALIDATION of that
content was wrong. This script updates the validation without touching
the content.

USAGE
-----
    python revalidate_step2.py              # Revalidate the default file
    python revalidate_step2.py --dry-run    # Show diff without writing
    python revalidate_step2.py --file PATH  # Revalidate a different file
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_INPUT = SCRIPT_DIR / "data" / "synthetic" / "full_geo_articles.jsonl"


def import_validator():
    """
    Import the validate() function from step2_generate_full_geo.py
    without triggering its CLI or the OpenAI client setup. We do this
    by importing as a module from the same directory.
    """
    import importlib.util
    script_path = SCRIPT_DIR / "step2_generate_full_geo.py"
    if not script_path.exists():
        print(f"[ERROR] Cannot find step2_generate_full_geo.py next to this script.")
        print(f"        Expected at: {script_path}")
        sys.exit(1)

    spec = importlib.util.spec_from_file_location("step2_module", script_path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as e:
        print(f"[ERROR] Failed to import step2_generate_full_geo.py: {e}")
        print("        Make sure openai, python-dotenv, tqdm are installed.")
        sys.exit(1)

    return module.validate


def process(input_path: Path, dry_run: bool) -> None:
    if not input_path.exists():
        print(f"[ERROR] File not found: {input_path}")
        sys.exit(1)

    validate = import_validator()

    print(f"[INFO] Loading: {input_path}")
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"[INFO] Loaded {len(records)} records")

    # Track state transitions for the summary
    became_clean = 0          # was hard fail or had warnings, now clean
    became_hard = 0           # was clean/warn, now hard fail
    stayed_hard = 0           # was hard fail, still hard fail
    still_dirty = 0           # had warnings, still has warnings
    still_clean = 0           # was clean, still clean
    warnings_changed = 0      # warning list changed in content

    updated = []
    for r in records:
        old_warnings = r.get("validation_warnings", [])
        old_hard = r.get("needs_regeneration", False)

        # Some records may be error stubs from the original run
        # (no generated content). Skip those -- leave untouched.
        if not r.get("generated_headline") or not r.get("generated_body"):
            updated.append(r)
            still_dirty += 1
            continue

        new_warnings, new_hard, new_stats = validate(
            r["generated_headline"],
            r["generated_body"],
            r["source_chinese"],
        )

        # Classify the transition
        if old_hard and not new_hard:
            became_clean += 1
        elif not old_hard and new_hard:
            became_hard += 1
        elif old_hard and new_hard:
            stayed_hard += 1
        elif old_warnings and new_warnings:
            still_dirty += 1
        elif not old_warnings and not new_warnings:
            still_clean += 1

        if set(old_warnings) != set(new_warnings):
            warnings_changed += 1

        # Update in place (preserve all other fields untouched)
        new_record = dict(r)
        new_record["validation_warnings"] = new_warnings
        new_record["needs_regeneration"] = new_hard
        # Refresh stats too, since the validator also computes those
        if new_stats:
            new_record["stats"] = new_stats
        new_record["revalidated_at"] = datetime.now(timezone.utc).isoformat()
        updated.append(new_record)

    # Summary
    print()
    print("=" * 60)
    print("[STATS] Revalidation summary")
    print("=" * 60)
    print(f"  Records processed:           {len(records)}")
    print(f"  Warnings list changed:       {warnings_changed}")
    print(f"  Became clean (was failing):  {became_clean}")
    print(f"  Became hard fail (was OK):   {became_hard}")
    print(f"  Still hard failing:          {stayed_hard}")
    print(f"  Still has warnings:          {still_dirty}")
    print(f"  Still clean:                 {still_clean}")

    # Show current hard failures
    hard_records = [r for r in updated if r.get("needs_regeneration")]
    if hard_records:
        print(f"\n  Hard failures remaining ({len(hard_records)}):")
        for r in hard_records:
            print(f"    {r['article_id']}: {r.get('validation_warnings', [])}")

    # Show current warnings
    warn_records = [
        r for r in updated
        if r.get("validation_warnings") and not r.get("needs_regeneration")
    ]
    if warn_records:
        print(f"\n  Warn-only records ({len(warn_records)}):")
        for r in warn_records:
            print(f"    {r['article_id']}: {r['validation_warnings']}")

    if dry_run:
        print("\n[DRY RUN] No changes written. Run without --dry-run to apply.")
        return

    # Backup
    backup_path = input_path.with_suffix(
        f".jsonl.backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    shutil.copy2(input_path, backup_path)
    print(f"\n[INFO] Backup saved: {backup_path.name}")

    # Write updated
    with open(input_path, "w", encoding="utf-8") as f:
        for rec in updated:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[DONE] Wrote {len(updated)} records to {input_path.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Re-run the Step 2 validator on an existing output file."
    )
    parser.add_argument(
        "--file", type=str, default=str(DEFAULT_INPUT),
        help=f"Path to JSONL file (default: {DEFAULT_INPUT})"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would change without writing."
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Step 2 Revalidator")
    print("=" * 60)
    process(Path(args.file), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
