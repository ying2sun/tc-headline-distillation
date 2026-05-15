"""
Step 2.5b (part 1): Prepare the human evaluation worksheet.

WHAT THIS SCRIPT DOES:
    1. Samples 20 article_ids from the 106-article corpus using seed=42.
       The sample is FROZEN to data/evaluated/human_eval_sample.json on
       first run so that re-running never changes which articles you score.
    2. Joins the 20 articles across articles_translated.jsonl (for English
       source + Chinese translation) and full_geo_articles.jsonl (for
       generated headline + body).
    3. Writes data/evaluated/human_eval_worksheet.xlsx with:
         - Instructions sheet
         - Rubric sheet (from configs/eval_rubric.py -- single source of truth)
         - Scores sheet (the ONLY sheet you edit)
         - 20 per-article sheets, one per article, read-only reference

WHY A SPREADSHEET AND NOT A CLI:
    A CLI locks in each score before showing the next article. A spreadsheet
    lets you see all 20 at once, calibrate as you go, and revise earlier
    scores when you realize mid-way that your "4" on fidelity was too loose.
    Mid-session calibration is the #1 way to make human eval more reliable;
    a CLI would actively prevent it.

ANCHORING PREVENTION:
    This script does not read ai_scores.jsonl. At all. The AI's scores
    cannot leak into the worksheet, by construction.

RUN:
    python step2_5b_prepare_human_eval.py
    python step2_5b_prepare_human_eval.py --force   # regenerate even if xlsx exists
"""

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# openpyxl is the standard Python library for writing .xlsx files. If the user
# does not have it installed, we give a helpful error rather than a stack trace.
try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
except ImportError:
    print("[ERROR] openpyxl is not installed. Run: pip install openpyxl")
    sys.exit(1)

# Import the rubric from the single source of truth. If 2.5a ever gets updated
# the rubric, this sheet will reflect that update too.
sys.path.insert(0, str(Path(__file__).parent))
from configs.eval_rubric import (
    CRITERIA,
    CRITERIA_SHORT,
    RUBRIC,           # now a single markdown string (byte-identical to 2.5a)
    RUBRIC_VERSION,
)

# ---------- paths (relative to the project root / this script's directory) ----------

ROOT = Path(__file__).parent
TRANSLATED_JSONL = ROOT / "data" / "parsed" / "articles_translated.jsonl"
GEO_JSONL = ROOT / "data" / "synthetic" / "full_geo_articles.jsonl"
EVAL_DIR = ROOT / "data" / "evaluated"
SAMPLE_FILE = EVAL_DIR / "human_eval_sample.json"
WORKSHEET_FILE = EVAL_DIR / "human_eval_worksheet.xlsx"

SAMPLE_SEED = 42
SAMPLE_SIZE = 20

# ---------- data loading ----------

def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file into a list of dicts. UTF-8 throughout for Chinese text."""
    if not path.exists():
        print(f"[ERROR] Missing file: {path}")
        sys.exit(1)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[ERROR] {path.name} line {i}: {e}")
                sys.exit(1)
    return records


def index_by_id(records: list[dict]) -> dict[str, dict]:
    """Build an article_id -> record dict for O(1) joins."""
    return {r["article_id"]: r for r in records}


# ---------- sampling (deterministic, persisted) ----------

def get_or_create_sample(all_ids: list[str]) -> list[str]:
    """
    Return the list of 20 article_ids to evaluate.

    WHY PERSISTENCE MATTERS:
        random.Random(42).sample() is deterministic given the same input list
        in the same order. But if the corpus ever changes (another article
        added, removed, or re-ordered), the sample would silently shift. That
        would invalidate any partial human scoring already completed.
        So on first run we freeze the sample to disk; later runs read from disk.
    """
    if SAMPLE_FILE.exists():
        payload = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
        print(f"[INFO] Using existing sample from {SAMPLE_FILE.name}")
        print(f"[INFO] Sample seed: {payload['seed']}, size: {len(payload['article_ids'])}")
        return payload["article_ids"]

    # Sort before sampling to guarantee reproducibility regardless of JSONL order.
    sorted_ids = sorted(all_ids)
    rng = random.Random(SAMPLE_SEED)
    sample_ids = rng.sample(sorted_ids, SAMPLE_SIZE)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": SAMPLE_SEED,
        "size": SAMPLE_SIZE,
        "total_corpus_size": len(all_ids),
        "article_ids": sample_ids,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rubric_version": RUBRIC_VERSION,
    }
    SAMPLE_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[OK] Sample frozen to {SAMPLE_FILE.name} (seed={SAMPLE_SEED}, n={SAMPLE_SIZE})")
    return sample_ids


# ---------- HTML -> readable plaintext ----------

def html_to_plaintext(html: str) -> str:
    """
    Convert the GEO body HTML to readable plaintext with markdown-ish markers.

    Why not leave it as raw HTML?
        The user is scoring content and structure, not rendering. Tags add
        visual noise. Using ## for h2 and - for li preserves the structure
        cues without requiring the reader to mentally parse tags.

    This is intentionally simple (regex, not a real parser) because the
    input is known-good HTML produced by our own Step 2 pipeline.
    """
    s = html

    # Convert block-level tags to plaintext markers FIRST (before stripping).
    s = re.sub(r"<h2[^>]*>\s*(.*?)\s*</h2>", r"\n\n## \1\n", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<li[^>]*>\s*(.*?)\s*</li>", r"- \1\n", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"</?ul[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"</?ol[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<p[^>]*>\s*(.*?)\s*</p>", r"\1\n\n", s, flags=re.DOTALL | re.IGNORECASE)
    # Preserve <strong> as bold markers so the "本文核心內容：" label stays visible.
    s = re.sub(r"<strong[^>]*>\s*(.*?)\s*</strong>", r"**\1**", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<b[^>]*>\s*(.*?)\s*</b>", r"**\1**", s, flags=re.DOTALL | re.IGNORECASE)

    # Strip anything else.
    s = re.sub(r"<[^>]+>", "", s)

    # Clean up whitespace: collapse 3+ newlines to 2, trim per line.
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = "\n".join(line.rstrip() for line in s.splitlines())
    return s.strip()


# ---------- workbook building ----------

def sheet_name_for(index: int, article_id: str) -> str:
    """
    Excel sheet names cap at 31 chars and forbid : \\ / ? * [ ].
    We use 'A01_<first 8 of id>' -- zero-padded so sheets sort naturally.
    """
    short_id = re.sub(r"[^A-Za-z0-9_-]", "", article_id)[:8]
    return f"A{index:02d}_{short_id}"


def write_instructions_sheet(wb: Workbook) -> None:
    ws = wb.create_sheet("Instructions", 0)
    lines = [
        ("TC Headline Distillation -- Human Evaluation Worksheet", True),
        ("", False),
        (f"Rubric version: {RUBRIC_VERSION}", False),
        (f"Sample seed: {SAMPLE_SEED}  |  Sample size: {SAMPLE_SIZE}", False),
        ("", False),
        ("HOW TO USE THIS WORKBOOK", True),
        ("", False),
        ("1. Read the Rubric sheet once before starting. It contains the", False),
        ("   exact Chinese rubric text that the AI judge saw in Step 2.5a.", False),
        ("   All five score levels (1-5) are anchored -- read each anchor", False),
        ("   before deciding your score.", False),
        ("", False),
        ("2. Open the Scores sheet. This is the ONLY sheet you edit.", False),
        ("", False),
        ("3. For each article (row in Scores):", False),
        ("     a. Click the link in the 'Article sheet' column to jump to the", False),
        ("        per-article reference sheet.", False),
        ("     b. Read: English source, Chinese translation, generated headline,", False),
        ("        generated GEO body.", False),
        ("     c. Return to the Scores sheet (Ctrl+Page Up or click the tab).", False),
        ("     d. Enter scores 1-5 for each of the 6 criteria.", False),
        ("     e. Enter y/n for would_train_on.", False),
        ("     f. Optional: note any concerns in free text.", False),
        ("", False),
        ("4. Save the file as you go. When all 20 rows are complete, run:", False),
        ("       python step2_5b_ingest_human_eval.py", False),
        ("", False),
        ("ANCHORING WARNING", True),
        ("", False),
        ("Do NOT open data/evaluated/ai_scores.jsonl or review any AI evaluation", False),
        ("output until AFTER you have scored all 20 articles and saved the file.", False),
        ("Seeing the AI scores first will bias your own scoring and invalidate", False),
        ("the correlation analysis in Step 2.5c.", False),
        ("", False),
        ("CALIBRATION TIP", True),
        ("", False),
        ("It is normal to recalibrate around article 8-10. If you realize your", False),
        ("earlier 4s should have been 3s, go back and revise. Consistency across", False),
        ("the 20 articles matters more than locking in your first impression.", False),
    ]
    for i, (text, is_header) in enumerate(lines, 1):
        cell = ws.cell(row=i, column=1, value=text)
        if is_header:
            cell.font = Font(bold=True, size=12)
    ws.column_dimensions["A"].width = 90


def write_rubric_sheet(wb: Workbook) -> None:
    """
    Render the rubric markdown string line-by-line into the Rubric sheet.

    WHY LINE-BY-LINE AND NOT A PARSED TABLE:
        The rubric in step2_5a_ai_evaluation.py is a single Chinese markdown
        string. If we parse it into a table (criterion rows x anchor
        columns), we risk silent parsing errors that make the human see
        subtly different text than the AI saw. Rendering the string
        line-by-line guarantees byte-identical display with zero parsing.

        The cost is one row per line (~70 rows). The benefit is that the
        rubric on screen matches the rubric in the AI judge prompt
        character-for-character, which is what the correlation analysis
        in 2.5c requires.

    Headers (lines starting with '# ' or '## ') are bolded so the
    criterion structure is still visually navigable.
    """
    ws = wb.create_sheet("Rubric")

    # Banner row.
    banner = ws.cell(
        row=1,
        column=1,
        value=f"Rubric version: {RUBRIC_VERSION}  |  "
              "This is the exact text shown to the AI judge in Step 2.5a. "
              "Human scores must be grounded in these same anchors.",
    )
    banner.font = Font(bold=True, italic=True, size=11)
    banner.fill = PatternFill("solid", fgColor="FFF3CD")
    ws.row_dimensions[1].height = 40
    banner.alignment = Alignment(wrap_text=True, vertical="center")

    # Render each line of the rubric in its own row, starting from row 3
    # (row 2 is a spacer for breathing room).
    for i, line in enumerate(RUBRIC.splitlines(), start=3):
        cell = ws.cell(row=i, column=1, value=line)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

        # Bold H1 (# ...) and H2 (## ...) headers. We do NOT strip the
        # '#' markers -- keeping them makes it obvious this is the raw
        # markdown the AI saw.
        stripped = line.lstrip()
        if stripped.startswith("# ") or stripped.startswith("## "):
            cell.font = Font(bold=True, size=12)
            # A bit of extra row height for headers so they stand out.
            ws.row_dimensions[i].height = 22
        elif stripped.startswith("- **"):
            # Score anchor lines -- keep normal weight but ensure enough
            # height for the typically-long anchor description.
            ws.row_dimensions[i].height = 32

    # One wide column -- the rubric is prose and reads better as a
    # single column than split across multiple.
    ws.column_dimensions["A"].width = 120


def write_scores_sheet(wb: Workbook, sample_ids: list[str], article_lookup: dict) -> None:
    """
    The Scores sheet is the only editable sheet. Columns:
        article_id | source_title | sheet_link | [6 score columns] | would_train_on | concerns
    """
    ws = wb.create_sheet("Scores")

    headers = ["#", "article_id", "source_title", "Article sheet"] \
              + [CRITERIA_SHORT[c] for c in CRITERIA] \
              + ["would_train_on (y/n)", "concerns (free text)"]

    for col, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=col, value=h)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
        c.alignment = Alignment(wrap_text=True, vertical="center")

    ws.row_dimensions[1].height = 40

    # Data validation: scores restricted to integers 1-5.
    score_validation = DataValidation(
        type="whole",
        operator="between",
        formula1=1,
        formula2=5,
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="Invalid score",
        error="Score must be an integer between 1 and 5.",
    )
    score_validation.prompt = "Enter integer 1-5"
    score_validation.promptTitle = "Score"
    ws.add_data_validation(score_validation)

    # Data validation: would_train_on restricted to y/n/Y/N.
    yn_validation = DataValidation(
        type="list",
        formula1='"y,n"',
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="Invalid value",
        error="Enter y or n.",
    )
    ws.add_data_validation(yn_validation)

    for i, aid in enumerate(sample_ids, start=2):
        geo = article_lookup[aid]["geo"]
        ws.cell(row=i, column=1, value=i - 1)
        ws.cell(row=i, column=2, value=aid)
        ws.cell(row=i, column=3, value=geo.get("source_title", ""))

        # Hyperlink to the per-article sheet. Excel internal-link syntax: #SheetName!A1
        sheet_name = sheet_name_for(i - 1, aid)
        link_cell = ws.cell(row=i, column=4, value="Open")
        link_cell.hyperlink = f"#'{sheet_name}'!A1"
        link_cell.font = Font(color="0000EE", underline="single")

        # Apply validations to score cells (cols 5-10) and y/n cell (col 11).
        for score_col in range(5, 5 + len(CRITERIA)):
            cell = ws.cell(row=i, column=score_col)
            score_validation.add(cell)
        yn_cell = ws.cell(row=i, column=5 + len(CRITERIA))
        yn_validation.add(yn_cell)

    # Column widths.
    ws.column_dimensions["A"].width = 4
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 40
    ws.column_dimensions["D"].width = 12
    for idx in range(len(CRITERIA)):
        ws.column_dimensions[get_column_letter(5 + idx)].width = 14
    ws.column_dimensions[get_column_letter(5 + len(CRITERIA))].width = 18
    ws.column_dimensions[get_column_letter(6 + len(CRITERIA))].width = 50

    # Freeze header row and the ID columns for easy scrolling.
    ws.freeze_panes = "E2"


def write_article_sheet(wb: Workbook, index: int, aid: str, translated: dict, geo: dict) -> None:
    """One sheet per article. Read-only reference."""
    ws = wb.create_sheet(sheet_name_for(index, aid))

    def header(row: int, text: str) -> None:
        c = ws.cell(row=row, column=1, value=text)
        c.font = Font(bold=True, size=12)
        c.fill = PatternFill("solid", fgColor="EEEEEE")
        ws.row_dimensions[row].height = 22

    def body(row: int, text: str) -> None:
        c = ws.cell(row=row, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        # Row height scales with content length (rough heuristic).
        lines = max(1, text.count("\n") + len(text) // 80)
        ws.row_dimensions[row].height = min(15 * lines + 10, 600)

    r = 1
    header(r, f"Article {index} of {SAMPLE_SIZE}  |  article_id: {aid}")
    r += 1
    header(r, f"Source: {translated.get('source_title', '')}")
    r += 1
    body(r, f"URL: {translated.get('source_url', '')}")
    r += 1
    body(r, f"Source media: {translated.get('source_media', '')}")
    r += 2

    header(r, "1. English source (body)")
    r += 1
    body(r, translated.get("source_body", ""))
    r += 2

    header(r, "2. Chinese translation (input to Step 2)")
    r += 1
    body(r, translated.get("translated_body", ""))
    r += 2

    header(r, "3. Generated headline")
    r += 1
    body(r, geo.get("headline", geo.get("generated_headline", "")))
    r += 2

    header(r, "4. Generated GEO body (plaintext rendering)")
    r += 1
    html = geo.get("body_html", geo.get("generated_body", ""))
    body(r, html_to_plaintext(html))
    r += 2

    # Back-to-scores link at the bottom.
    back_cell = ws.cell(row=r, column=1, value="<- Back to Scores sheet")
    back_cell.hyperlink = "#'Scores'!A1"
    back_cell.font = Font(color="0000EE", underline="single")

    ws.column_dimensions["A"].width = 120


# ---------- main ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Step 2.5b human evaluation worksheet.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate the xlsx even if it already exists (sample file is still reused).",
    )
    args = parser.parse_args()

    if WORKSHEET_FILE.exists() and not args.force:
        print(f"[WARNING] {WORKSHEET_FILE} already exists.")
        print("[WARNING] Re-running would overwrite any scores you have entered.")
        print("[WARNING] Use --force if you really want to regenerate.")
        sys.exit(1)

    print("[INFO] Loading corpus...")
    translated = load_jsonl(TRANSLATED_JSONL)
    geo = load_jsonl(GEO_JSONL)
    print(f"[INFO] Loaded {len(translated)} translated, {len(geo)} GEO articles")

    translated_idx = index_by_id(translated)
    geo_idx = index_by_id(geo)

    # Intersection -- we need both records to evaluate an article.
    common_ids = sorted(set(translated_idx) & set(geo_idx))
    if len(common_ids) < SAMPLE_SIZE:
        print(f"[ERROR] Only {len(common_ids)} articles have both translation and GEO records.")
        sys.exit(1)
    print(f"[INFO] {len(common_ids)} articles available for sampling")

    sample_ids = get_or_create_sample(common_ids)

    # Verify every sampled id is present in both indices (guards against corpus drift).
    missing = [aid for aid in sample_ids if aid not in translated_idx or aid not in geo_idx]
    if missing:
        print(f"[ERROR] Sample references {len(missing)} article(s) missing from the corpus:")
        for m in missing:
            print(f"        {m}")
        print("[ERROR] The corpus has changed since the sample was frozen.")
        print("[ERROR] Either restore the missing articles or delete the sample file")
        print(f"        ({SAMPLE_FILE.name}) to re-sample. Be aware that re-sampling")
        print("        invalidates any human scoring already done.")
        sys.exit(1)

    article_lookup = {
        aid: {"translated": translated_idx[aid], "geo": geo_idx[aid]}
        for aid in sample_ids
    }

    print("[INFO] Building workbook...")
    wb = Workbook()
    # Remove the default sheet that Workbook() creates; we add our own.
    wb.remove(wb.active)

    write_instructions_sheet(wb)
    write_rubric_sheet(wb)
    write_scores_sheet(wb, sample_ids, article_lookup)

    for i, aid in enumerate(sample_ids, start=1):
        write_article_sheet(
            wb,
            i,
            aid,
            article_lookup[aid]["translated"],
            article_lookup[aid]["geo"],
        )
        print(f"[OK]  Article {i:2d}/{SAMPLE_SIZE}: {aid}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    wb.save(WORKSHEET_FILE)
    print(f"[DONE] Worksheet written to {WORKSHEET_FILE}")
    print(f"[DONE] Open it, fill in the Scores sheet, then run step2_5b_ingest_human_eval.py")


if __name__ == "__main__":
    main()
