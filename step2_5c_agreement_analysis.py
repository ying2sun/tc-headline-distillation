"""
step2_5c_agreement_analysis.py
==============================

Step 2.5c of the TC Headline Distillation pipeline.

WHAT THIS SCRIPT DOES
---------------------
Joins the AI evaluation scores (Step 2.5a) with the human evaluation
scores (Step 2.5b) on the 20 overlapping article_ids and computes:

    1. Per-criterion Pearson correlation (6 values + p-values)
    2. Overall pooled Pearson r (all 120 observations)
    3. Mean bias per criterion (human - AI, reveals systematic leniency
       or harshness in either evaluator)
    4. Score distribution comparison
    5. would_train_on agreement rate
    6. A qualitative interpretation of the results

WHY PEARSON AND NOT SPEARMAN OR COHEN'S KAPPA
----------------------------------------------
Pearson measures linear agreement on a 1-5 ordinal scale treated as
interval. For 5-level Likert-type scores, Pearson and Spearman give
nearly identical results; Pearson is more interpretable. Cohen's Kappa
penalizes for chance agreement but is designed for categorical data,
not ordered scales -- and with only 20 observations per criterion,
Kappa would be unstable due to sparse cells. If Pearson r is high but
mean bias is nonzero, that means the evaluators agree on RANKING but
disagree on LEVEL -- which is fine for our purpose (identifying weak
articles), since ranking is what matters for filtering training data.

OUTPUT
------
    data/evaluated/agreement_report.md
    Console summary

USAGE
-----
    python step2_5c_agreement_analysis.py
"""

import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from configs.eval_rubric import CRITERIA, CRITERIA_SHORT, RUBRIC_VERSION

# ---------- paths ----------

ROOT = Path(__file__).parent
EVAL_DIR = ROOT / "data" / "evaluated"
AI_SCORES_PATH = EVAL_DIR / "ai_scores.jsonl"
HUMAN_SCORES_PATH = EVAL_DIR / "human_scores.jsonl"
SAMPLE_FILE = EVAL_DIR / "human_eval_sample.json"
REPORT_PATH = EVAL_DIR / "agreement_report.md"


# ---------- data loading ----------

def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[ERROR] Missing file: {path}")
        sys.exit(1)
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_score(record: dict, criterion: str) -> int | None:
    """
    Extract a numeric score from a record's scores dict.

    Handles two possible shapes:
        - Nested: {"scores": {"fidelity": {"score": 5, "rationale": "..."}}}
        - Flat:   {"scores": {"fidelity": 5}}

    WHY BOTH:
        The AI judge (2.5a) always produces the nested shape. The human
        ingest script (2.5b) also writes nested shape. But defensive
        handling of both shapes costs nothing and prevents a silent
        failure if either upstream script's schema ever changes.
    """
    scores = record.get("scores", {})
    val = scores.get(criterion)
    if val is None:
        return None
    if isinstance(val, dict):
        return val.get("score")
    if isinstance(val, (int, float)):
        return int(val)
    return None


# ---------- statistics ----------

def pearson_r(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """
    Compute Pearson correlation coefficient and two-tailed p-value.

    Implemented from scratch to avoid requiring scipy. The p-value is
    computed via the t-distribution approximation:
        t = r * sqrt(n-2) / sqrt(1 - r^2)
    with n-2 degrees of freedom. We use the incomplete beta function
    for the p-value.

    Returns (r, p). If the inputs have zero variance (all identical),
    returns (NaN, NaN) rather than raising.
    """
    n = len(xs)
    if n != len(ys) or n < 3:
        return (float("nan"), float("nan"))

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n

    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]

    sum_dxdy = sum(a * b for a, b in zip(dx, dy))
    sum_dx2 = sum(a * a for a in dx)
    sum_dy2 = sum(b * b for b in dy)

    denom = math.sqrt(sum_dx2 * sum_dy2)
    if denom == 0:
        return (float("nan"), float("nan"))

    r = sum_dxdy / denom
    # Clamp to [-1, 1] to handle floating-point drift.
    r = max(-1.0, min(1.0, r))

    # p-value via t-distribution approximation.
    if abs(r) >= 1.0:
        p = 0.0
    else:
        t = r * math.sqrt((n - 2) / (1 - r * r))
        p = two_tailed_t_pvalue(t, n - 2)

    return (r, p)


def two_tailed_t_pvalue(t: float, df: int) -> float:
    """
    Approximate two-tailed p-value for Student's t-distribution.

    Uses the regularized incomplete beta function:
        p = I_{df/(df+t^2)}(df/2, 1/2)

    This is a well-known identity. We approximate the incomplete beta
    via a continued fraction expansion which converges quickly for our
    typical df (18-118). Accuracy is ~1e-8, more than sufficient.
    """
    x = df / (df + t * t)
    a = df / 2.0
    b = 0.5
    p = regularized_incomplete_beta(x, a, b)
    return p


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """
    I_x(a, b) via the Lentz continued fraction algorithm.

    Reference: Numerical Recipes, Press et al., section 6.4.
    """
    if x < 0 or x > 1:
        return float("nan")
    if x == 0 or x == 1:
        return x

    # For numerical stability, use the symmetry relation if x > (a+1)/(a+b+2).
    if x > (a + 1) / (a + b + 2):
        return 1.0 - regularized_incomplete_beta(1 - x, b, a)

    # Log of the prefactor: x^a * (1-x)^b / (a * B(a,b))
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) / a

    # Lentz's continued fraction.
    TINY = 1e-30
    f = 1.0 + TINY
    c = f
    d = 1.0 - (a + b) * x / (a + 1)
    if abs(d) < TINY:
        d = TINY
    d = 1.0 / d
    f = d

    for m in range(1, 200):
        # Even step.
        m2 = 2 * m
        num = m * (b - m) * x / ((a + m2 - 1) * (a + m2))
        d = 1.0 + num * d
        if abs(d) < TINY:
            d = TINY
        c = 1.0 + num / c
        if abs(c) < TINY:
            c = TINY
        d = 1.0 / d
        f *= c * d

        # Odd step.
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))
        d = 1.0 + num * d
        if abs(d) < TINY:
            d = TINY
        c = 1.0 + num / c
        if abs(c) < TINY:
            c = TINY
        d = 1.0 / d
        delta = c * d
        f *= delta

        if abs(delta - 1.0) < 1e-10:
            break

    return front * (f - 1.0)


# ---------- analysis ----------

def build_paired_data(ai_records: list[dict], human_records: list[dict],
                      sample_ids: list[str]) -> dict:
    """
    Build paired score vectors for each criterion.

    Returns:
        {
            "fidelity": {"ai": [5,4,...], "human": [4,3,...], "ids": [...]},
            ...
        }

    Only includes articles where BOTH evaluators produced a valid score
    for that criterion (defensive -- in practice all 20 should have all 6).
    """
    ai_index = {r["article_id"]: r for r in ai_records}
    human_index = {r["article_id"]: r for r in human_records}

    paired = {c: {"ai": [], "human": [], "ids": []} for c in CRITERIA}

    for aid in sample_ids:
        ai_rec = ai_index.get(aid)
        human_rec = human_index.get(aid)
        if ai_rec is None or human_rec is None:
            print(f"[WARNING] article {aid} missing from one evaluator, skipping")
            continue

        for c in CRITERIA:
            ai_s = extract_score(ai_rec, c)
            hu_s = extract_score(human_rec, c)
            if ai_s is not None and hu_s is not None:
                paired[c]["ai"].append(ai_s)
                paired[c]["human"].append(hu_s)
                paired[c]["ids"].append(aid)

    return paired


def compute_agreement(paired: dict) -> dict:
    """Compute all agreement statistics from paired data."""
    results = {}
    all_ai = []
    all_human = []

    for c in CRITERIA:
        ai = paired[c]["ai"]
        hu = paired[c]["human"]
        n = len(ai)

        r, p = pearson_r([float(x) for x in ai], [float(x) for x in hu])
        mean_ai = sum(ai) / n if n else 0
        mean_hu = sum(hu) / n if n else 0
        bias = mean_hu - mean_ai  # positive = human scored higher
        exact_match = sum(1 for a, h in zip(ai, hu) if a == h)

        results[c] = {
            "n": n,
            "r": r,
            "p": p,
            "mean_ai": mean_ai,
            "mean_hu": mean_hu,
            "bias": bias,
            "exact_match": exact_match,
            "exact_match_pct": 100 * exact_match / n if n else 0,
            "ai_dist": dict(sorted(Counter(ai).items())),
            "hu_dist": dict(sorted(Counter(hu).items())),
        }

        all_ai.extend(ai)
        all_human.extend(hu)

    # Overall pooled correlation (all 120 observations).
    overall_r, overall_p = pearson_r(
        [float(x) for x in all_ai],
        [float(x) for x in all_human],
    )
    results["_overall"] = {
        "n": len(all_ai),
        "r": overall_r,
        "p": overall_p,
        "mean_ai": sum(all_ai) / len(all_ai) if all_ai else 0,
        "mean_hu": sum(all_human) / len(all_human) if all_human else 0,
        "bias": (sum(all_human) - sum(all_ai)) / len(all_ai) if all_ai else 0,
    }

    return results


def compute_would_train_agreement(ai_records: list[dict],
                                   human_records: list[dict],
                                   sample_ids: list[str]) -> dict:
    """Agreement on the boolean would_train_on field."""
    ai_index = {r["article_id"]: r for r in ai_records}
    human_index = {r["article_id"]: r for r in human_records}

    agree = 0
    disagree = 0
    details = []

    for aid in sample_ids:
        ai_rec = ai_index.get(aid)
        human_rec = human_index.get(aid)
        if ai_rec is None or human_rec is None:
            continue

        ai_wt = ai_rec.get("would_train_on")
        hu_wt = human_rec.get("would_train_on")

        if ai_wt == hu_wt:
            agree += 1
        else:
            disagree += 1
            details.append({
                "article_id": aid,
                "ai": ai_wt,
                "human": hu_wt,
            })

    total = agree + disagree
    return {
        "agree": agree,
        "disagree": disagree,
        "total": total,
        "agreement_pct": 100 * agree / total if total else 0,
        "disagreement_details": details,
    }


# ---------- report generation ----------

def interpret_r(r: float) -> str:
    """Human-readable interpretation of a Pearson r value."""
    if math.isnan(r):
        return "undefined (zero variance)"
    abs_r = abs(r)
    if abs_r >= 0.7:
        return "strong"
    if abs_r >= 0.5:
        return "moderate"
    if abs_r >= 0.3:
        return "weak"
    return "negligible"


def format_r(r: float) -> str:
    if math.isnan(r):
        return "NaN"
    return f"{r:.3f}"


def format_p(p: float) -> str:
    if math.isnan(p):
        return "NaN"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def generate_report(results: dict, wt_agreement: dict,
                    sample_payload: dict) -> str:
    """Build the markdown report."""
    lines = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines.append("# Step 2.5c: Human-AI Agreement Analysis")
    lines.append("")
    lines.append(f"**Generated:** {now}")
    lines.append(f"**Rubric version:** {RUBRIC_VERSION}")
    lines.append(f"**Sample:** {sample_payload.get('size', '?')} articles, "
                 f"seed={sample_payload.get('seed', '?')}")
    lines.append("")

    # --- Overall ---
    ov = results["_overall"]
    lines.append("## Overall Agreement")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Observations | {ov['n']} (= {len(CRITERIA)} criteria x "
                 f"{sample_payload.get('size', '?')} articles) |")
    lines.append(f"| Pearson r | {format_r(ov['r'])} ({interpret_r(ov['r'])}) |")
    lines.append(f"| p-value | {format_p(ov['p'])} |")
    lines.append(f"| Mean AI score | {ov['mean_ai']:.2f} |")
    lines.append(f"| Mean human score | {ov['mean_hu']:.2f} |")
    lines.append(f"| Mean bias (human - AI) | {ov['bias']:+.2f} |")
    lines.append("")

    bias_dir = "higher" if ov["bias"] > 0 else "lower"
    lines.append(f"The human evaluator scored {abs(ov['bias']):.2f} points "
                 f"**{bias_dir}** than the AI on average across all criteria.")
    lines.append("")

    # --- Per-criterion ---
    lines.append("## Per-Criterion Breakdown")
    lines.append("")
    lines.append("| Criterion | n | Pearson r | p-value | Interpretation "
                 "| AI mean | Human mean | Bias |")
    lines.append("|-----------|---|-----------|---------|----------------"
                 "|---------|------------|------|")

    for c in CRITERIA:
        cr = results[c]
        lines.append(
            f"| {CRITERIA_SHORT[c]} "
            f"| {cr['n']} "
            f"| {format_r(cr['r'])} "
            f"| {format_p(cr['p'])} "
            f"| {interpret_r(cr['r'])} "
            f"| {cr['mean_ai']:.2f} "
            f"| {cr['mean_hu']:.2f} "
            f"| {cr['bias']:+.2f} |"
        )
    lines.append("")

    # --- Score distribution ---
    lines.append("## Score Distributions")
    lines.append("")
    for c in CRITERIA:
        cr = results[c]
        lines.append(f"### {CRITERIA_SHORT[c]}")
        lines.append("")
        lines.append("| Score | AI count | Human count |")
        lines.append("|-------|----------|-------------|")
        all_scores = sorted(set(list(cr["ai_dist"].keys()) + list(cr["hu_dist"].keys())))
        for s in all_scores:
            lines.append(f"| {s} | {cr['ai_dist'].get(s, 0)} | {cr['hu_dist'].get(s, 0)} |")
        lines.append("")

    # --- Exact match ---
    lines.append("## Exact Match Rates")
    lines.append("")
    lines.append("How often human and AI gave the exact same score (not just correlated).")
    lines.append("")
    lines.append("| Criterion | Exact matches | Rate |")
    lines.append("|-----------|---------------|------|")
    for c in CRITERIA:
        cr = results[c]
        lines.append(f"| {CRITERIA_SHORT[c]} | {cr['exact_match']}/{cr['n']} "
                     f"| {cr['exact_match_pct']:.0f}% |")
    lines.append("")

    # --- would_train_on ---
    lines.append("## would_train_on Agreement")
    lines.append("")
    lines.append(f"| Metric | Value |")
    lines.append(f"|--------|-------|")
    lines.append(f"| Agreement | {wt_agreement['agree']}/{wt_agreement['total']} "
                 f"({wt_agreement['agreement_pct']:.0f}%) |")
    lines.append(f"| Disagreements | {wt_agreement['disagree']} |")
    lines.append("")
    if wt_agreement["disagreement_details"]:
        lines.append("Disagreement details:")
        lines.append("")
        lines.append("| article_id | AI says | Human says |")
        lines.append("|------------|---------|------------|")
        for d in wt_agreement["disagreement_details"]:
            lines.append(f"| {d['article_id']} | {d['ai']} | {d['human']} |")
        lines.append("")

    # --- Interpretation ---
    lines.append("## Interpretation")
    lines.append("")

    # Build criterion-level takeaways.
    strong = [c for c in CRITERIA if not math.isnan(results[c]["r"]) and results[c]["r"] >= 0.7]
    moderate = [c for c in CRITERIA if not math.isnan(results[c]["r"]) and 0.5 <= results[c]["r"] < 0.7]
    weak = [c for c in CRITERIA if not math.isnan(results[c]["r"]) and results[c]["r"] < 0.5]

    if strong:
        labels = ", ".join(CRITERIA_SHORT[c] for c in strong)
        lines.append(f"**Strong agreement (r >= 0.7):** {labels}")
        lines.append("")
    if moderate:
        labels = ", ".join(CRITERIA_SHORT[c] for c in moderate)
        lines.append(f"**Moderate agreement (0.5 <= r < 0.7):** {labels}")
        lines.append("")
    if weak:
        labels = ", ".join(CRITERIA_SHORT[c] for c in weak)
        lines.append(f"**Weak/negligible agreement (r < 0.5):** {labels}")
        lines.append("")

    # Bias summary.
    harsh_criteria = [c for c in CRITERIA if results[c]["bias"] < -0.3]
    lenient_criteria = [c for c in CRITERIA if results[c]["bias"] > 0.3]
    if harsh_criteria:
        labels = ", ".join(CRITERIA_SHORT[c] for c in harsh_criteria)
        lines.append(f"**Human scored notably harsher on:** {labels}")
        lines.append("")
    if lenient_criteria:
        labels = ", ".join(CRITERIA_SHORT[c] for c in lenient_criteria)
        lines.append(f"**Human scored notably more lenient on:** {labels}")
        lines.append("")

    # Decision guidance.
    lines.append("## Decision Guidance")
    lines.append("")
    if not math.isnan(ov["r"]) and ov["r"] >= 0.5:
        lines.append(
            "The overall correlation is moderate-to-strong, which means the "
            "AI judge's scores on the remaining ~86 unevaluated articles are "
            "a reasonable proxy for human judgment. The AI's would_train_on "
            "decisions can be used for training data filtering, with the "
            "understanding that the AI may be systematically "
            f"{'more lenient' if ov['bias'] < 0 else 'harsher'} "
            "than a human reviewer."
        )
    else:
        lines.append(
            "The overall correlation is below 0.5. Before trusting the AI "
            "judge's bulk scores, investigate per-criterion disagreements "
            "and consider whether the rubric needs revision or whether "
            "evaluator fatigue affected the human scores."
        )
    lines.append("")

    lines.append("## Methodological Notes")
    lines.append("")
    lines.append(
        "- The human evaluator noted fatigue during scoring, which may "
        "introduce random noise. Random noise lowers r but does not create "
        "systematic bias, so it makes the correlation a conservative "
        "estimate (true agreement is likely higher than measured)."
    )
    lines.append(
        "- With n=20 per criterion, Pearson r has wide confidence intervals. "
        "Values between 0.3 and 0.7 should be interpreted cautiously."
    )
    lines.append(
        "- The human evaluator identified systematic GEO structural "
        "weaknesses (lead duplication, FAQ redundancy, weak atomic-fact "
        "density) that may not be fully captured by the geo_structure "
        "criterion's rubric anchors. This suggests the rubric itself may "
        "underspecify GEO quality -- a finding for future rubric revision, "
        "not a flaw in the scoring."
    )
    lines.append("")

    return "\n".join(lines)


# ---------- console summary ----------

def print_summary(results: dict, wt_agreement: dict) -> None:
    ov = results["_overall"]
    print()
    print("=" * 65)
    print("  Step 2.5c: Human-AI Agreement Analysis")
    print("=" * 65)
    print()
    print(f"  Overall Pearson r:  {format_r(ov['r'])}  ({interpret_r(ov['r'])})")
    print(f"  Overall p-value:    {format_p(ov['p'])}")
    print(f"  Mean bias (H - AI): {ov['bias']:+.2f}")
    print()
    print(f"  {'Criterion':<30} {'r':>7} {'p':>8} {'AI':>6} {'Human':>6} {'Bias':>6}")
    print(f"  {'-'*30} {'-'*7} {'-'*8} {'-'*6} {'-'*6} {'-'*6}")
    for c in CRITERIA:
        cr = results[c]
        print(f"  {CRITERIA_SHORT[c]:<30} "
              f"{format_r(cr['r']):>7} "
              f"{format_p(cr['p']):>8} "
              f"{cr['mean_ai']:>6.2f} "
              f"{cr['mean_hu']:>6.2f} "
              f"{cr['bias']:>+6.2f}")
    print()
    print(f"  would_train_on agreement: "
          f"{wt_agreement['agree']}/{wt_agreement['total']} "
          f"({wt_agreement['agreement_pct']:.0f}%)")
    if wt_agreement["disagreement_details"]:
        for d in wt_agreement["disagreement_details"]:
            print(f"    Disagree: {d['article_id']}  AI={d['ai']}  Human={d['human']}")
    print()


# ---------- main ----------

def main() -> None:
    print("[INFO] Loading data...")

    # Load the frozen sample to know which 20 articles to compare.
    if not SAMPLE_FILE.exists():
        print(f"[ERROR] Sample file missing: {SAMPLE_FILE}")
        print("[ERROR] Run step2_5b_prepare_human_eval.py first.")
        sys.exit(1)
    sample_payload = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    sample_ids = sample_payload["article_ids"]

    # Rubric version check: if human_scores.jsonl records tagged with a
    # different rubric version, the correlation is comparing scores grounded
    # in different definitions. Warn loudly.
    human_records = load_jsonl(HUMAN_SCORES_PATH)
    human_rubric_versions = {r.get("rubric_version") for r in human_records}
    if human_rubric_versions and human_rubric_versions != {RUBRIC_VERSION}:
        print(f"[WARNING] human_scores.jsonl contains rubric version(s) "
              f"{human_rubric_versions}, but eval_rubric.py has {RUBRIC_VERSION}.")
        print("[WARNING] Correlation may be invalid if rubric anchors changed.")

    ai_records = load_jsonl(AI_SCORES_PATH)
    print(f"[INFO] AI scores: {len(ai_records)} records")
    print(f"[INFO] Human scores: {len(human_records)} records")
    print(f"[INFO] Sample: {len(sample_ids)} article_ids")

    # Build paired data.
    paired = build_paired_data(ai_records, human_records, sample_ids)

    # Check we got enough paired observations.
    min_n = min(len(paired[c]["ai"]) for c in CRITERIA)
    if min_n < 5:
        print(f"[ERROR] Only {min_n} paired observations on some criteria.")
        print("[ERROR] Need at least 5 for a meaningful correlation.")
        sys.exit(1)
    print(f"[INFO] Paired observations per criterion: {min_n}")

    # Compute agreement.
    results = compute_agreement(paired)
    wt_agreement = compute_would_train_agreement(ai_records, human_records, sample_ids)

    # Print console summary.
    print_summary(results, wt_agreement)

    # Generate and write report.
    report = generate_report(results, wt_agreement, sample_payload)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"[DONE] Report written to {REPORT_PATH}")
    print()


if __name__ == "__main__":
    main()
