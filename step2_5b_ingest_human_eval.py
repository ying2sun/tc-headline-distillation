"""
Step 2.5b (part 2): Ingest the filled human evaluation worksheet.

WHAT THIS SCRIPT DOES:
    1. Reads data/evaluated/human_eval_worksheet.xlsx (the Scores sheet).
    2. Validates: all 20 rows filled, scores are integers 1-5, would_train_on
       is y or n, article_ids match the frozen sample.
    3. Writes data/evaluated/human_scores.jsonl with the SAME schema as
       ai_scores.jsonl so step2_5c_agreement_analysis.py can join them
       directly on article_id.

SCHEMA MATCH:
    ai_scores.jsonl stores each criterion as {"score": int, "rationale": str}.
    Human scores use the same nested shape with rationale="" -- this keeps
    step2_5c simple (one extractor: record["scores"][criterion]["score"]).

RUN:
    python step2_5b_ingest_human_eval.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from openpyxl import load_workbook
except ImportError:
    print("[ERROR] openpyxl is not installed. Run: pip install openpyxl")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))
from configs.eval_rubric import CRITERIA, RUBRIC_VERSION

ROOT = Path(__file__).parent
EVAL_DIR = ROOT / "data" / "evaluated"
SAMPLE_FILE = EVAL_DIR / "human_eval_sample.json"
WORKSHEET_FILE = EVAL_DIR / "human_eval_worksheet.xlsx"
OUTPUT_FILE = EVAL_DIR / "human_scores.jsonl"


def fail(msg: str) -> None:
    print(f"[ERROR] {msg}")
    sys.exit(1)


def normalize_yn(val) -> bool | None:
    """Accept y/Y/yes/True/1 as True, n/N/no/False/0 as False, else None."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in {"y", "yes", "true", "1"}:
        return True
    if s in {"n", "no", "false", "0"}:
        return False
    return None


def normalize_score(val) -> int | None:
    """Parse score cell to int in {1..5} or None if empty/invalid."""
    if val is None or val == "":
        return None
    try:
        n = int(val)
    except (ValueError, TypeError):
        return None
    if 1 <= n <= 5:
        return n
    return None


def main() -> None:
    # Load the frozen sample so we can verify the worksheet matches it.
    if not SAMPLE_FILE.exists():
        fail(f"Sample file missing: {SAMPLE_FILE}. Run step2_5b_prepare_human_eval.py first.")
    sample_payload = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    expected_ids = set(sample_payload["article_ids"])
    expected_size = sample_payload["size"]
    sample_seed = sample_payload["seed"]

    if not WORKSHEET_FILE.exists():
        fail(f"Worksheet missing: {WORKSHEET_FILE}. Run step2_5b_prepare_human_eval.py first.")

    # Prompt for evaluator name once -- baked into every output record.
    evaluator_name = input("Evaluator name (e.g., your initials): ").strip()
    if not evaluator_name:
        fail("Evaluator name is required.")
    evaluator_id = f"human_{evaluator_name}"

    print(f"[INFO] Loading {WORKSHEET_FILE.name}...")
    wb = load_workbook(WORKSHEET_FILE, data_only=True)
    if "Scores" not in wb.sheetnames:
        fail("Workbook has no 'Scores' sheet. Was it modified?")
    ws = wb["Scores"]

    # Column layout (must match the prepare script):
    # 1:#  2:article_id  3:source_title  4:Article sheet  5..10:criteria  11:would_train_on  12:concerns
    COL_ARTICLE_ID = 2
    COL_CRITERIA_START = 5  # first criterion column
    COL_WOULD_TRAIN = COL_CRITERIA_START + len(CRITERIA)
    COL_CONCERNS = COL_WOULD_TRAIN + 1

    errors: list[str] = []
    records: list[dict] = []
    seen_ids: set[str] = set()
    now_iso = datetime.now(timezone.utc).isoformat()

    # Rows 2..N are data rows (row 1 is the header).
    for row_idx in range(2, 2 + expected_size):
        aid = ws.cell(row=row_idx, column=COL_ARTICLE_ID).value
        if not aid:
            errors.append(f"Row {row_idx}: missing article_id (expected all {expected_size} rows present).")
            continue
        aid = str(aid).strip()

        if aid in seen_ids:
            errors.append(f"Row {row_idx}: duplicate article_id {aid}.")
            continue
        seen_ids.add(aid)

        if aid not in expected_ids:
            errors.append(f"Row {row_idx}: article_id {aid} not in the frozen sample.")
            continue

        # Parse the six criterion scores.
        scores: dict[str, dict] = {}
        row_errors: list[str] = []
        for i, crit in enumerate(CRITERIA):
            raw = ws.cell(row=row_idx, column=COL_CRITERIA_START + i).value
            parsed = normalize_score(raw)
            if parsed is None:
                row_errors.append(f"    {crit}: invalid or missing (got {raw!r})")
            else:
                scores[crit] = {"score": parsed, "rationale": ""}

        wt_raw = ws.cell(row=row_idx, column=COL_WOULD_TRAIN).value
        wt = normalize_yn(wt_raw)
        if wt is None:
            row_errors.append(f"    would_train_on: invalid or missing (got {wt_raw!r})")

        concerns_raw = ws.cell(row=row_idx, column=COL_CONCERNS).value
        concerns = str(concerns_raw).strip() if concerns_raw else ""

        if row_errors:
            errors.append(f"Row {row_idx} (article_id={aid}):\n" + "\n".join(row_errors))
            continue

        records.append({
            "article_id": aid,
            "evaluator_id": evaluator_id,
            "scores": scores,
            "would_train_on": wt,
            "concerns": concerns,
            "sample_seed": sample_seed,
            "sample_size": expected_size,
            "rubric_version": RUBRIC_VERSION,
            "evaluated_at": now_iso,
        })

    # Check that every sampled article got a record.
    missing_ids = expected_ids - seen_ids
    if missing_ids:
        errors.append(f"Missing records for {len(missing_ids)} article(s): {sorted(missing_ids)}")

    if errors:
        print(f"[ERROR] Validation failed with {len(errors)} issue(s):")
        for e in errors:
            print(f"  - {e}")
        print("\n[ERROR] Fix the worksheet and re-run. No output file was written.")
        sys.exit(1)

    # Write output. Append-safe behavior: if the file exists, warn before overwriting.
    if OUTPUT_FILE.exists():
        ans = input(f"{OUTPUT_FILE.name} already exists. Overwrite? (y/n): ").strip().lower()
        if ans != "y":
            print("[INFO] Aborted. Nothing written.")
            sys.exit(0)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[OK] Validated {len(records)} records.")
    print(f"[OK] Rubric version: {RUBRIC_VERSION}")
    print(f"[OK] Evaluator: {evaluator_id}")
    print(f"[DONE] Wrote {OUTPUT_FILE}")
    print("[DONE] Next: build and run step2_5c_agreement_analysis.py")


if __name__ == "__main__":
    main()
