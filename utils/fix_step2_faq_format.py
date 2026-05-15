"""
fix_step2_faq_format.py
=======================

Fix the FAQ "A>" formatting bug in full_geo_articles.jsonl.

WHAT THIS FIXES
---------------
DeepSeek V3.2 occasionally emits "A>" instead of "A:" in FAQ answer
markers. This is a systematic model quirk (appeared in ~12% of the
original 106 articles and ~27% of the 11 regenerated articles).
Example:

  <p><strong>Q: 問題</strong></p>
  <p>A> 答案</p>    <-- WRONG
  <p>A: 答案</p>    <-- CORRECT

The Step 2.5a judge docked language_quality and geo_structure points
for this, but it's a trivial mechanical fix that shouldn't affect
evaluation scores. This script fixes it across the entire corpus.

WHAT THIS SCRIPT DOES
---------------------
1. Reads data/synthetic/full_geo_articles.jsonl
2. For each record, replaces all instances of "A>" with "A:" in the
   generated_body field (handles both <p>A> and standalone A> forms)
3. Creates a timestamped backup before writing
4. Reports what changed

USAGE
-----
    python fix_step2_faq_format.py --dry-run   # show what would change
    python fix_step2_faq_format.py             # apply the fix
"""

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
INPUT_PATH = PROJECT_ROOT / "data" / "synthetic" / "full_geo_articles.jsonl"


def fix_faq_markers(html: str) -> tuple[str, int]:
    """
    Replace A> with A: in FAQ answer markers.

    Returns (fixed_html, count_of_replacements).

    We match several variants:
      - <p>A> text        -> <p>A: text
      - <p>A>text         -> <p>A: text  (no space)
      - A> text (standalone, less common)

    The regex is conservative: only matches A> at the start of a
    paragraph or after whitespace, not in the middle of a word.
    """
    # Count before fixing
    count = len(re.findall(r'A>', html))
    if count == 0:
        return html, 0

    # Fix: replace A> with A: when it appears as a FAQ answer marker.
    # The most common pattern is <p>A> or after a newline.
    fixed = re.sub(r'(<p>)\s*A>\s*', r'\1A: ', html)
    # Also handle any standalone A> at the start of a line
    fixed = re.sub(r'(?<=\n)A>\s*', 'A: ', fixed)

    actual_replacements = count - len(re.findall(r'A>', fixed))
    return fixed, actual_replacements


def process(dry_run: bool) -> None:
    if not INPUT_PATH.exists():
        print(f"[ERROR] File not found: {INPUT_PATH}")
        sys.exit(1)

    print(f"[INFO] Reading: {INPUT_PATH}")
    records = []
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"[INFO] Loaded {len(records)} records")

    affected = 0
    total_replacements = 0
    fixed_records = []

    for r in records:
        body = r.get("generated_body", "")
        fixed_body, count = fix_faq_markers(body)

        new_r = dict(r)
        if count > 0:
            affected += 1
            total_replacements += count
            new_r["generated_body"] = fixed_body

            # Also remove any validation warning about A> that may exist
            old_warnings = r.get("validation_warnings", [])
            new_warnings = [
                w for w in old_warnings
                if "A>" not in w
            ]
            new_r["validation_warnings"] = new_warnings

        fixed_records.append(new_r)

    # Report
    print()
    print("=" * 60)
    print("[STATS] FAQ format fix summary")
    print("=" * 60)
    print(f"  Records processed:     {len(records)}")
    print(f"  Records affected:      {affected}")
    print(f"  Total A> replaced:     {total_replacements}")

    if affected > 0:
        print("\n  Affected articles:")
        for orig, fixed in zip(records, fixed_records):
            orig_count = len(re.findall(r'A>', orig.get("generated_body", "")))
            fixed_count = len(re.findall(r'A>', fixed.get("generated_body", "")))
            if orig_count > fixed_count:
                print(f"    [{orig['article_id']}] {orig_count} -> {fixed_count} A> markers")

    if dry_run:
        print("\n[DRY RUN] No changes written.")
        return

    if affected == 0:
        print("\n[INFO] No A> formatting issues found. File unchanged.")
        return

    # Backup
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = INPUT_PATH.with_suffix(f".jsonl.backup_faq_fix_{timestamp}")
    shutil.copy2(INPUT_PATH, backup_path)
    print(f"\n[INFO] Backup: {backup_path.name}")

    # Write
    with open(INPUT_PATH, "w", encoding="utf-8") as f:
        for r in fixed_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[DONE] Fixed file saved: {INPUT_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="Fix A> FAQ formatting bug in Step 2 output."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would change without writing."
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Step 2 FAQ Format Fixer (A> -> A:)")
    print("=" * 60)
    process(args.dry_run)


if __name__ == "__main__":
    main()
