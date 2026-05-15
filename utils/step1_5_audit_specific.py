"""
step1_5_audit_specific.py
=========================

Re-audit a specific list of articles after re-translation.

WHY THIS EXISTS
---------------
After step1_5_retranslate.py replaces broken translations with fresh
ones from Claude Sonnet 4.6, we need to verify the new translations
are actually clean. The existing step1_5_audit.py is resume-safe and
will SKIP articles that are already in step1_5_audit.jsonl. So we
need a way to force re-auditing of specific article_ids regardless
of the resume cache.

This script does that: takes the list of article_ids that have
retranslation metadata (translator_model_v2 set), removes their old
audit records from step1_5_audit.jsonl, and re-runs the auditor
against just those articles.

WHAT THIS SCRIPT DOES
---------------------
1. Reads articles_translated.jsonl, finds records with translator_model_v2
   field set (these are the re-translated ones)
2. Reads step1_5_audit.jsonl, removes any records matching those IDs
   (with backup of the audit file first)
3. Imports the auditor logic from step1_5_audit.py and runs it on
   just the re-translated articles
4. Appends the new audit results to step1_5_audit.jsonl

USAGE
-----
    python step1_5_audit_specific.py --dry-run   # show plan
    python step1_5_audit_specific.py             # re-audit all retranslated

The script always asks for cost confirmation before making API calls.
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
AUDIT_PATH = PROJECT_ROOT / "data" / "evaluated" / "step1_5_audit.jsonl"


def import_auditor():
    """
    Import the audit logic from step1_5_audit.py without triggering
    its CLI. We reuse build_system_prompt, call_auditor, validate_audit_output,
    and process_one so the audit logic stays in one place.
    """
    import importlib.util
    script_path = PROJECT_ROOT / "step1_5_audit.py"
    if not script_path.exists():
        print(f"[ERROR] step1_5_audit.py not found at: {script_path}")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("step1_5_audit_module", script_path)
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


def load_audit_records() -> list[dict]:
    if not AUDIT_PATH.exists():
        return []
    records = []
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_audit_records(records: list[dict]) -> None:
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_PATH, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def append_audit_record(record: dict) -> None:
    """Append a single new audit record (used during the run)."""
    with open(AUDIT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def backup_audit_file() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = AUDIT_PATH.with_suffix(
        f".jsonl.backup_pre_reaudit_{timestamp}"
    )
    shutil.copy2(AUDIT_PATH, backup_path)
    return backup_path


def find_retranslated_articles(translated_records: list[dict]) -> list[dict]:
    """
    Find articles that have been re-translated.
    Identified by the translator_model_v2 field set by step1_5_retranslate.py.
    """
    return [r for r in translated_records if r.get("translator_model_v2")]


# =============================================================================
# MAIN
# =============================================================================

def run(args) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY not found in .env")
        sys.exit(1)

    auditor = import_auditor()

    print("[INFO] Loading translated records and audit records...")
    translated = load_translated_records()
    audit = load_audit_records()
    print(f"[INFO] Translated records: {len(translated)}")
    print(f"[INFO] Existing audit records: {len(audit)}")

    # Find re-translated articles
    retranslated = find_retranslated_articles(translated)
    if not retranslated:
        print("[OK] No re-translated articles found (no translator_model_v2 field).")
        print("     Did you run step1_5_retranslate.py first?")
        return

    print(f"[INFO] Re-translated articles to re-audit: {len(retranslated)}")

    retranslated_ids = {r["article_id"] for r in retranslated}

    # Show which articles will be re-audited
    print()
    print("Articles to re-audit:")
    for r in retranslated:
        title = r.get("source_title", "")[:60]
        print(f"  [{r['article_id']}] {title}")

    if args.dry_run:
        print()
        print("[DRY RUN] Would re-audit the above articles. No API calls made.")
        return

    # Cost confirmation
    print()
    print(f"[STATS] Articles to re-audit: {len(retranslated)}")
    print(f"[STATS] Auditor model: {auditor.AUDITOR_MODEL}")
    estimated_cost = auditor.estimate_cost(retranslated)
    print(f"[STATS] Estimated cost: ${estimated_cost:.4f} USD")
    print()
    confirm = input("Proceed? [y/N]: ").strip().lower()
    if confirm != "y":
        print("[INFO] Aborted.")
        return

    # Backup the audit file
    if AUDIT_PATH.exists():
        backup_path = backup_audit_file()
        print(f"[INFO] Audit file backup: {backup_path.name}")

    # Remove the old audit records for these IDs, write the trimmed file
    kept = [r for r in audit if r["article_id"] not in retranslated_ids]
    removed = len(audit) - len(kept)
    write_audit_records(kept)
    print(f"[INFO] Removed {removed} stale audit records, {len(kept)} kept")

    # Run the auditor on each re-translated article
    print("[INFO] Building auditor system prompt...")
    system_prompt = auditor.build_system_prompt()

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    success = 0
    schema_issues = 0
    api_errors = 0
    severity_counts = {"none": 0, "minor": 0, "moderate": 0, "severe": 0}
    start = time.time()

    for record in tqdm(retranslated, desc="Re-auditing"):
        try:
            result = auditor.process_one(client, system_prompt, record)

            if result.get("schema_problems"):
                schema_issues += 1
                print(f"\n[WARN] {record['article_id']}: {result['schema_problems']}")
            else:
                success += 1
                sev = result.get("severity", "unknown")
                severity_counts[sev] = severity_counts.get(sev, 0) + 1

                if sev == "severe":
                    print(f"\n[STILL SEVERE] {record['article_id']}: {record.get('source_title','')[:60]}")
                    for issue in result.get("flagged_issues", [])[:2]:
                        print(f"  EN: {issue.get('english','')[:80]}")
                        print(f"  ZH: {issue.get('chinese','')[:80]}")
                        print(f"  -> {issue.get('problem','')[:100]}")

            append_audit_record(result)
            auditor.log_api_call(
                {
                    "model": result.get("auditor_model"),
                    "input_tokens": result.get("input_tokens"),
                    "output_tokens": result.get("output_tokens"),
                },
                record["article_id"],
            )

        except Exception as e:
            api_errors += 1
            print(f"\n[ERROR] {record['article_id']}: {e}")
            append_audit_record({
                "article_id": record["article_id"],
                "error": str(e),
                "audit_date": datetime.now(timezone.utc).isoformat(),
            })

    elapsed = time.time() - start
    print()
    print("=" * 60)
    print("[DONE] Re-audit complete")
    print("=" * 60)
    print(f"[STATS] Time elapsed:        {elapsed:.1f}s ({elapsed/60:.1f}m)")
    print(f"[STATS] Successful audits:   {success}")
    print(f"[STATS] Schema issues:       {schema_issues}")
    print(f"[STATS] API errors:          {api_errors}")
    print()
    print("[STATS] Severity distribution (re-translated articles only):")
    for sev in ["none", "minor", "moderate", "severe"]:
        count = severity_counts.get(sev, 0)
        pct = (100 * count / success) if success > 0 else 0
        print(f"  {sev:<10} {count:>4}  ({pct:.0f}%)")
    print()

    # Re-read to count needs_retranslation accurately
    final_audit = load_audit_records()
    still_flagged = [
        r for r in final_audit
        if r["article_id"] in retranslated_ids and r.get("needs_retranslation")
    ]
    print(f"[STATS] Still flagged needs_retranslation: {len(still_flagged)}")
    if still_flagged:
        print()
        print("[WARN] These re-translations STILL have problems:")
        for r in still_flagged:
            print(f"  [{r['article_id']}] severity={r.get('severity')}")
            for issue in (r.get("flagged_issues") or [])[:1]:
                print(f"    -> {issue.get('problem','')[:120]}")
        print()
        print("[INFO] Consider manually reviewing or re-translating these articles.")
    else:
        print()
        print("[OK] All re-translated articles passed the audit.")
        print("     You can proceed to re-run Step 2 on them.")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Re-audit articles after re-translation."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show plan without making API calls."
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
