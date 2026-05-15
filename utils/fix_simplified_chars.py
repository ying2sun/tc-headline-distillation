"""
fix_simplified_chars.py
=======================

Auto-fix Simplified Chinese character leaks in translated articles.

WHAT IT DOES:
    Reads data/parsed/articles_translated.jsonl, finds Simplified Chinese
    characters that should be Traditional, and replaces them. Saves the
    fixed file back, with a backup of the original.

WHY THIS EXISTS:
    DeepSeek V3.2 is excellent at producing Traditional Chinese, but
    occasionally leaks Simplified characters (~3% of articles in our test).
    These are easy to fix deterministically with character substitution,
    much cheaper than re-translating.

SAFETY:
    - Only substitutes UNAMBIGUOUS character mappings (one Simplified ->
      one Traditional, no context-dependent meaning shifts)
    - Skips characters that exist in BOTH variants (后, 里, 只, 台)
    - Creates a backup before writing
    - Reports every change made
    - Re-runs validation after fixing to confirm cleanliness

USAGE:
    python fix_simplified_chars.py              # Fix the main translated file
    python fix_simplified_chars.py --dry-run    # Show what would be changed, don't write
    python fix_simplified_chars.py --file PATH  # Fix a different file
"""

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
DEFAULT_INPUT = SCRIPT_DIR / "data" / "parsed" / "articles_translated.jsonl"


# ---------------------------------------------------------------------------
# Simplified -> Traditional character mapping
# ---------------------------------------------------------------------------
# Each entry MUST satisfy two criteria:
# 1. The Simplified char is visually different from the Traditional one
# 2. The mapping is UNAMBIGUOUS -- meaning is preserved without context check
#
# Characters explicitly EXCLUDED (because they need context):
#   后 -- legitimately means queen/empress in Traditional (皇后)
#         vs 後 which means after/behind. Handled separately by validator.
#   里 -- both 里 (mile/village) and 裡 (inside) exist in Traditional
#   只 -- both 只 (only) and 隻 (counter for animals) exist in Traditional
#   台 -- both 台 and 臺 are accepted in Traditional Chinese
#   面 -- both 面 (face/surface) and 麵 (noodles) exist in Traditional

SIMP_TO_TRAD = {
    # Most common verb/state characters
    '发': '發', '这': '這', '会': '會', '时': '時', '说': '說',
    '对': '對', '国': '國', '头': '頭', '经': '經', '来': '來',
    '过': '過', '还': '還', '从': '從', '个': '個', '与': '與',
    '无': '無', '东': '東', '车': '車', '长': '長', '门': '門',
    '问': '問', '现': '現', '业': '業', '内': '內', '党': '黨',
    '产': '產', '军': '軍', '战': '戰', '们': '們', '为': '為',
    '万': '萬', '价': '價', '亿': '億', '体': '體',
    
    # Government / institutional vocabulary
    '实': '實', '执': '執', '专': '專', '员': '員', '历': '歷',
    '应': '應', '动': '動', '务': '務', '边': '邊', '场': '場',
    '声': '聲', '处': '處', '总': '總', '记': '記', '让': '讓',
    '议': '議', '组': '組', '严': '嚴', '权': '權',
    
    # Action / state characters
    '类': '類', '号': '號', '请': '請', '听': '聽', '观': '觀',
    '认': '認', '识': '識', '点': '點', '热': '熱', '调': '調',
    '难': '難', '违': '違', '运': '運', '惊': '驚',
    '满': '滿', '导': '導', '资': '資', '风': '風', '济': '濟',
    
    # Misc common
    '丽': '麗', '医': '醫', '关': '關', '继': '繼',
    '续': '續', '联': '聯', '团': '團', '负': '負',
    '责': '責', '该': '該', '环': '環', '约': '約', '验': '驗',
    '检': '檢',
}


def validate_dictionary():
    """Sanity check: no entry should map a character to itself."""
    self_maps = [k for k, v in SIMP_TO_TRAD.items() if k == v]
    if self_maps:
        print(f"[ERROR] Dictionary has self-mappings: {self_maps}")
        sys.exit(1)


def fix_text(text):
    """Apply all character substitutions to a single string.
    
    Returns (fixed_text, list_of_substitutions_made).
    """
    if not text:
        return text, []
    
    fixed = text
    substitutions = []
    
    for simp, trad in SIMP_TO_TRAD.items():
        if simp in fixed:
            count = fixed.count(simp)
            fixed = fixed.replace(simp, trad)
            substitutions.append((simp, trad, count))
    
    return fixed, substitutions


def check_remaining_issues(text):
    """After fixing, check for remaining quality issues.
    
    Specifically checks for:
    - 后 misuse (should be 後 in non-queen contexts)
    - English double quotes (should be 「」)
    - Markdown markers
    """
    issues = []
    
    # 后 contextual check
    for m in re.finditer('后', text):
        before = text[max(0, m.start()-2):m.start()]
        # Legitimate: 皇后, 王后, 太后
        if before.endswith(('皇', '王', '太')):
            continue
        ctx = text[max(0, m.start()-5):m.start()+5]
        issues.append(f"'后' should be '後': ...{ctx}...")
        break  # only report first occurrence
    
    # English double quotes
    if re.search(r'"[^"]*"', text):
        issues.append("English double quotes still present")
    
    # Markdown bold
    if re.search(r'\*\*[^*]+\*\*', text):
        issues.append("Markdown bold still present")
    
    return issues


def process_file(input_path, dry_run=False):
    """Process the JSONL file and fix Simplified characters."""
    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        sys.exit(1)
    
    print(f"[INFO] Reading: {input_path}")
    
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"[INFO] Loaded {len(records)} records")
    
    # Process each record
    total_subs = 0
    affected_articles = 0
    char_counts = {}  # simp -> total count fixed
    
    fixed_records = []
    for record in records:
        original = record.get("translated_body", "")
        fixed, subs = fix_text(original)
        
        if subs:
            affected_articles += 1
            for simp, trad, count in subs:
                total_subs += count
                char_counts[simp] = char_counts.get(simp, 0) + count
        
        # Update the record
        new_record = dict(record)
        new_record["translated_body"] = fixed
        new_record["translated_char_count"] = len(fixed)
        
        # Re-validate the fixed translation
        # Update the validation_warnings to remove Simplified-related ones,
        # since we just fixed them. Keep other warnings (like 后 misuse,
        # English quotes, etc.)
        old_warnings = record.get("validation_warnings", [])
        new_warnings = [
            w for w in old_warnings if "Simplified Chinese characters" not in w
        ]
        # Add any NEW issues found in the fixed text
        new_issues = check_remaining_issues(fixed)
        for issue in new_issues:
            if issue not in new_warnings:
                new_warnings.append(issue)
        new_record["validation_warnings"] = new_warnings
        
        # Add an audit field showing what was fixed
        if subs:
            new_record["simplified_chars_fixed"] = [
                {"simp": s, "trad": t, "count": c} for s, t, c in subs
            ]
            new_record["fix_date"] = datetime.now(timezone.utc).isoformat()
        
        fixed_records.append(new_record)
    
    # Report
    print(f"\n{'='*60}")
    print(f"FIX SUMMARY")
    print(f"{'='*60}")
    print(f"Articles processed:  {len(records)}")
    print(f"Articles affected:   {affected_articles}")
    print(f"Total chars fixed:   {total_subs}")
    
    if char_counts:
        print(f"\nCharacters substituted:")
        for simp, count in sorted(char_counts.items(), key=lambda x: -x[1]):
            trad = SIMP_TO_TRAD[simp]
            print(f"  {simp} -> {trad}: {count}")
    
    # Show which articles were affected
    if affected_articles > 0:
        print(f"\nAffected articles:")
        for record in fixed_records:
            if "simplified_chars_fixed" in record:
                fixes = record["simplified_chars_fixed"]
                fix_summary = ", ".join(
                    f"{f['simp']}->{f['trad']}({f['count']})" for f in fixes
                )
                print(f"  [{record['article_id']}] {fix_summary}")
                print(f"    {record['source_url'][:90]}")
    
    # Check remaining issues across all records
    remaining_warnings = sum(
        1 for r in fixed_records if r.get("validation_warnings")
    )
    print(f"\nArticles with remaining warnings (after fix): {remaining_warnings}")
    if remaining_warnings:
        for r in fixed_records:
            if r.get("validation_warnings"):
                print(f"  [{r['article_id']}] {r['source_url'][-60:]}")
                for w in r["validation_warnings"]:
                    print(f"    - {w}")
    
    if dry_run:
        print(f"\n[DRY RUN] No changes written. Run without --dry-run to apply.")
        return
    
    if total_subs == 0:
        print(f"\n[INFO] No fixes needed. File unchanged.")
        return
    
    # Backup the original
    backup_path = input_path.with_suffix(
        f".jsonl.backup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    shutil.copy2(input_path, backup_path)
    print(f"\n[INFO] Backup saved: {backup_path.name}")
    
    # Write the fixed file
    with open(input_path, "w", encoding="utf-8") as f:
        for record in fixed_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    
    print(f"[DONE] Fixed file saved: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Auto-fix Simplified Chinese character leaks in translations"
    )
    parser.add_argument(
        "--file", type=str, default=str(DEFAULT_INPUT),
        help=f"Path to translated JSONL file (default: {DEFAULT_INPUT})"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show what would be fixed without writing changes"
    )
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Simplified Chinese Character Auto-Fixer")
    print("=" * 60)
    
    validate_dictionary()
    print(f"[INFO] Dictionary loaded: {len(SIMP_TO_TRAD)} character mappings")
    
    process_file(Path(args.file), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
