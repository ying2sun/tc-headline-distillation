"""
Quick inspection tool for Step 1.5 output.

USAGE:
    python inspect_step1_5.py           # Show TEST results (default)
    python inspect_step1_5.py --full    # Show full run results
    python inspect_step1_5.py --stats   # Just show statistics, no content

Prints each article side-by-side: source English + translated Chinese,
so you can verify the translation quality and glossary enforcement.
"""

import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent


def load_jsonl(path):
    """Load a JSONL file into a list of dicts."""
    if not path.exists():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def preview_text(text, max_chars=400):
    """Show first N characters of text, with ellipsis if truncated."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n    ... [truncated, {len(text)} chars total]"


def check_glossary_compliance(chinese_text):
    """Quick check: does the translation use key glossary terms correctly?
    
    Returns a list of (term, status) tuples where status is OK or WARNING.
    """
    checks = []
    
    # Check for forbidden Simplified Chinese terms when Traditional equivalent exists
    simplified_vs_traditional = [
        ("旧金山", "should be 三藩市"),
        ("圣地亚哥", "should be 聖地牙哥"),
        ("加萨", "should be 加沙"),
        ("人工智慧", "should be 人工智能 (HK convention)"),
        ("聯準會", "should be 美聯儲 (HK convention)"),
        ("摩托車", "should be 電單車 (HK convention)"),
        ("機車", "should be 電單車 (HK convention)"),
    ]
    
    for bad, warning in simplified_vs_traditional:
        if bad in chinese_text:
            checks.append(("GLOSSARY", f"[WARNING] Found '{bad}' -- {warning}"))
    
    # Check for Trump title rule
    if "特朗普" in chinese_text:
        if "前總統特朗普" in chinese_text or "前总统特朗普" in chinese_text:
            checks.append(("TITLE_RULE", "[WARNING] Found '前總統特朗普' -- forbidden by glossary"))
    
    # Check for Simplified Chinese contamination (basic heuristic)
    # Look for very common simplified-only characters
    simplified_chars = set("国产这发个时实现话还进说对后们业内电长头没国门问题经么")
    found_simplified = [c for c in chinese_text if c in simplified_chars]
    if found_simplified:
        unique_simplified = list(set(found_simplified))[:5]
        checks.append(("ENCODING", 
            f"[WARNING] Possible Simplified Chinese chars found: {' '.join(unique_simplified)}"))
    
    if not checks:
        checks.append(("GLOSSARY", "[OK] No obvious glossary violations detected"))
    
    return checks


def show_article(record, index, total):
    """Display a single article record with source + translation."""
    print("\n" + "=" * 70)
    print(f"  ARTICLE {index}/{total}")
    print("=" * 70)
    
    print(f"\n  ID: {record.get('article_id', 'N/A')}")
    print(f"  URL: {record.get('source_url', 'N/A')}")
    print(f"  Title: {record.get('source_title', 'N/A')}")
    print(f"  Model: {record.get('model_used', 'N/A')}")
    print(f"  Source length: {record.get('source_char_count', 0)} chars")
    print(f"  Translated length: {record.get('translated_char_count', 0)} chars")
    
    print(f"\n  --- SOURCE (English) ---")
    print(f"  {preview_text(record.get('source_body', ''), 500)}")
    
    print(f"\n  --- TRANSLATION (Traditional Chinese) ---")
    print(f"  {preview_text(record.get('translated_body', ''), 500)}")
    
    print(f"\n  --- GLOSSARY CHECKS ---")
    checks = check_glossary_compliance(record.get('translated_body', ''))
    for category, msg in checks:
        print(f"  {msg}")


def show_stats(english_records, translated_records):
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("  STATISTICS")
    print("=" * 70)
    
    print(f"\n  English articles fetched: {len(english_records)}")
    print(f"  Chinese translations:     {len(translated_records)}")
    
    if english_records:
        en_lengths = [r.get('char_count', 0) for r in english_records]
        print(f"\n  English length (chars):")
        print(f"    Min:    {min(en_lengths)}")
        print(f"    Max:    {max(en_lengths)}")
        print(f"    Mean:   {sum(en_lengths) // len(en_lengths)}")
    
    if translated_records:
        cn_lengths = [r.get('translated_char_count', 0) for r in translated_records]
        print(f"\n  Chinese length (chars):")
        print(f"    Min:    {min(cn_lengths)}")
        print(f"    Max:    {max(cn_lengths)}")
        print(f"    Mean:   {sum(cn_lengths) // len(cn_lengths)}")
        
        # Models used
        models = {}
        for r in translated_records:
            m = r.get('model_used', 'unknown')
            models[m] = models.get(m, 0) + 1
        print(f"\n  Models used:")
        for m, count in models.items():
            print(f"    {m}: {count}")
        
        # Overall glossary compliance
        violations = 0
        for r in translated_records:
            checks = check_glossary_compliance(r.get('translated_body', ''))
            for _, msg in checks:
                if "[WARNING]" in msg:
                    violations += 1
                    break
        print(f"\n  Glossary check: {len(translated_records) - violations}/{len(translated_records)} articles clean")


def main():
    parser = argparse.ArgumentParser(description="Inspect Step 1.5 output")
    parser.add_argument("--full", action="store_true",
                        help="Show full run results instead of TEST results")
    parser.add_argument("--stats", action="store_true",
                        help="Only show statistics, not article content")
    args = parser.parse_args()
    
    if args.full:
        en_path = SCRIPT_DIR / "data" / "english_sources" / "articles_en.jsonl"
        cn_path = SCRIPT_DIR / "data" / "parsed" / "articles_translated.jsonl"
        label = "FULL RUN"
    else:
        en_path = SCRIPT_DIR / "data" / "english_sources" / "articles_en_TEST.jsonl"
        cn_path = SCRIPT_DIR / "data" / "parsed" / "articles_translated_TEST.jsonl"
        label = "TEST RUN"
    
    print(f"\n[INFO] Inspecting {label}")
    print(f"  English: {en_path}")
    print(f"  Chinese: {cn_path}")
    
    english_records = load_jsonl(en_path)
    translated_records = load_jsonl(cn_path)
    
    if not english_records and not translated_records:
        print(f"\n[ERROR] No output files found.")
        print(f"        Expected at: {en_path}")
        print(f"        Did you run step1_5_collect_and_translate.py?")
        return
    
    # Show stats first
    show_stats(english_records, translated_records)
    
    if args.stats:
        return
    
    # Show each translated article in detail
    if translated_records:
        print("\n\n" + "#" * 70)
        print("#  DETAILED ARTICLE VIEW")
        print("#" * 70)
        for i, record in enumerate(translated_records, 1):
            show_article(record, i, len(translated_records))
    elif english_records:
        # We have fetched articles but no translations yet
        print("\n[INFO] No translations found. Showing fetched English articles only.")
        for i, record in enumerate(english_records, 1):
            print("\n" + "=" * 70)
            print(f"  ARTICLE {i}/{len(english_records)}")
            print("=" * 70)
            print(f"  ID: {record.get('article_id', 'N/A')}")
            print(f"  URL: {record.get('url', 'N/A')}")
            print(f"  Title: {record.get('title', 'N/A')}")
            print(f"  Length: {record.get('char_count', 0)} chars")
            print(f"\n  --- BODY PREVIEW ---")
            print(f"  {preview_text(record.get('body', ''), 400)}")
    
    print("\n")


if __name__ == "__main__":
    main()
