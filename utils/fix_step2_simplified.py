"""
fix_step2_simplified.py
=======================

Step 2 version of fix_simplified_chars.py.

Auto-fixes Simplified Chinese character leaks in the GEO-generated
articles produced by step2_generate_full_geo.py.

WHAT IT DOES (AND HOW IT DIFFERS FROM fix_simplified_chars.py)
--------------------------------------------------------------
fix_simplified_chars.py:
    - Reads  data/parsed/articles_translated.jsonl
    - Fixes  the 'translated_body' field

fix_step2_simplified.py (this script):
    - Reads  data/synthetic/full_geo_articles.jsonl
    - Fixes  BOTH the 'generated_body' field AND the 'generated_headline'
             field (since the Student model will learn from both)

The character substitution dictionary is shared with fix_simplified_chars.py
(same 86 unambiguous Simp -> Trad mappings). We import it rather than
duplicate, so the two fixers never drift out of sync.

USAGE
-----
    python fix_step2_simplified.py              # Fix the main file
    python fix_step2_simplified.py --dry-run    # Report only
    python fix_step2_simplified.py --file PATH  # Different file

SAFETY
------
    - Only substitutes UNAMBIGUOUS character mappings
    - Creates a timestamped backup before writing
    - Re-reports what was changed
    - Does NOT re-run the full validator -- that's revalidate_step2.py's
      job. This script only fixes characters.
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_INPUT = SCRIPT_DIR / "data" / "synthetic" / "full_geo_articles.jsonl"


def import_trad_dict():
    """
    Import SIMP_TO_TRAD from fix_simplified_chars.py so the two fixers
    share a single source of truth. If that script isn't next to this
    one, fall back to a sensible error message.
    """
    import importlib.util
    script_path = SCRIPT_DIR / "fix_simplified_chars.py"
    if not script_path.exists():
        print(f"[ERROR] Cannot find fix_simplified_chars.py next to this script.")
        print(f"        Expected at: {script_path}")
        print(f"        This script imports its character dictionary to stay in sync.")
        sys.exit(1)

    spec = importlib.util.spec_from_file_location("fix_simp_module", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SIMP_TO_TRAD


def fix_text(text: str, mapping: dict) -> tuple[str, list]:
    """
    Apply all character substitutions to a single string.
    Returns (fixed_text, list of (simp, trad, count) tuples).
    """
    if not text:
        return text, []

    fixed = text
    substitutions = []

    for simp, trad in mapping.items():
        if simp in fixed:
            count = fixed.count(simp)
            fixed = fixed.replace(simp, trad)
            substitutions.append((simp, trad, count))

    return fixed, substitutions


def process_file(input_path: Path, dry_run: bool) -> None:
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        sys.exit(1)

    mapping = import_trad_dict()
    print(f"[INFO] Loaded {len(mapping)} character mappings from fix_simplified_chars.py")

    print(f"[INFO] Reading: {input_path}")
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"[INFO] Loaded {len(records)} records")

    total_body_subs = 0
    total_headline_subs = 0
    affected_articles = 0
    char_counts = {}

    fixed_records = []
    for record in records:
        # Some records may be error stubs without generated content
        body = record.get("generated_body", "")
        headline = record.get("generated_headline", "")

        new_body, body_subs = fix_text(body, mapping)
        new_headline, hl_subs = fix_text(headline, mapping)

        record_changed = bool(body_subs or hl_subs)
        if record_changed:
            affected_articles += 1

            # Aggregate stats
            for simp, trad, count in body_subs:
                total_body_subs += count
                char_counts[simp] = char_counts.get(simp, 0) + count
            for simp, trad, count in hl_subs:
                total_headline_subs += count
                char_counts[simp] = char_counts.get(simp, 0) + count

        new_record = dict(record)
        new_record["generated_body"] = new_body
        new_record["generated_headline"] = new_headline

        if record_changed:
            # Add audit trail
            audit = {
                "fixed_at": datetime.now(timezone.utc).isoformat(),
                "headline_subs": [
                    {"simp": s, "trad": t, "count": c} for s, t, c in hl_subs
                ],
                "body_subs": [
                    {"simp": s, "trad": t, "count": c} for s, t, c in body_subs
                ],
            }
            new_record["simplified_chars_fixed_step2"] = audit

            # Drop any "simplified chars detected" warning from
            # validation_warnings, since we just fixed them.
            # Keep other warnings untouched.
            old_warnings = record.get("validation_warnings", [])
            new_warnings = [
                w for w in old_warnings
                if "simplified chars detected" not in w
            ]
            new_record["validation_warnings"] = new_warnings

        fixed_records.append(new_record)

    # Summary
    total_subs = total_body_subs + total_headline_subs
    print()
    print("=" * 60)
    print("[STATS] Fix summary")
    print("=" * 60)
    print(f"  Articles processed:        {len(records)}")
    print(f"  Articles affected:         {affected_articles}")
    print(f"  Headline chars fixed:      {total_headline_subs}")
    print(f"  Body chars fixed:          {total_body_subs}")
    print(f"  Total chars fixed:         {total_subs}")

    if char_counts:
        print("\n  Characters substituted:")
        for simp, count in sorted(char_counts.items(), key=lambda x: -x[1]):
            trad = mapping[simp]
            print(f"    {simp} -> {trad}: {count}")

    if affected_articles > 0:
        print("\n  Affected articles:")
        for record in fixed_records:
            if "simplified_chars_fixed_step2" in record:
                audit = record["simplified_chars_fixed_step2"]
                hl_summary = ", ".join(
                    f"{a['simp']}->{a['trad']}({a['count']})"
                    for a in audit["headline_subs"]
                )
                body_summary = ", ".join(
                    f"{a['simp']}->{a['trad']}({a['count']})"
                    for a in audit["body_subs"]
                )
                parts = []
                if hl_summary:
                    parts.append(f"headline: {hl_summary}")
                if body_summary:
                    parts.append(f"body: {body_summary}")
                print(f"    [{record['article_id']}] {'; '.join(parts)}")

    if dry_run:
        print("\n[DRY RUN] No changes written. Run without --dry-run to apply.")
        return

    if total_subs == 0:
        print("\n[INFO] No fixes needed. File unchanged.")
        return

    # Backup
    backup_path = input_path.with_suffix(
        f".jsonl.backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    shutil.copy2(input_path, backup_path)
    print(f"\n[INFO] Backup saved: {backup_path.name}")

    # Write fixed
    with open(input_path, "w", encoding="utf-8") as f:
        for record in fixed_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[DONE] Fixed file saved: {input_path.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Auto-fix Simplified Chinese character leaks in Step 2 output."
    )
    parser.add_argument(
        "--file", type=str, default=str(DEFAULT_INPUT),
        help=f"Path to Step 2 JSONL file (default: {DEFAULT_INPUT})"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report what would be fixed without writing."
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Step 2 Simplified Chinese Character Fixer")
    print("=" * 60)
    process_file(Path(args.file), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
