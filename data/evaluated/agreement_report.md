# Step 2.5c: Human-AI Agreement Analysis

**Generated:** 2026-04-18 04:52 UTC
**Rubric version:** v1
**Sample:** 20 articles, seed=42

## Overall Agreement

| Metric | Value |
|--------|-------|
| Observations | 120 (= 6 criteria x 20 articles) |
| Pearson r | 0.136 (negligible) |
| p-value | 0.529 |
| Mean AI score | 4.49 |
| Mean human score | 4.02 |
| Mean bias (human - AI) | -0.47 |

The human evaluator scored 0.47 points **lower** than the AI on average across all criteria.

## Per-Criterion Breakdown

| Criterion | n | Pearson r | p-value | Interpretation | AI mean | Human mean | Bias |
|-----------|---|-----------|---------|----------------|---------|------------|------|
| 事實忠實度 / Fidelity | 20 | -0.205 | 0.851 | negligible | 4.80 | 4.15 | -0.65 |
| 資訊保留度 / Info preservation | 20 | -0.238 | 0.781 | negligible | 4.45 | 3.75 | -0.70 |
| 香港報章語體 / HK voice | 20 | 0.430 | 0.046 | weak | 4.10 | 4.00 | -0.10 |
| GEO 結構質量 / GEO structure | 20 | -0.228 | 0.804 | negligible | 4.00 | 3.60 | -0.40 |
| 詞彙一致性 / Glossary | 20 | -0.054 | 0.997 | negligible | 4.80 | 4.15 | -0.65 |
| 語言質量 / Language quality | 20 | 0.135 | 0.952 | negligible | 4.80 | 4.45 | -0.35 |

## Score Distributions

### 事實忠實度 / Fidelity

| Score | AI count | Human count |
|-------|----------|-------------|
| 2 | 0 | 1 |
| 3 | 0 | 3 |
| 4 | 4 | 8 |
| 5 | 16 | 8 |

### 資訊保留度 / Info preservation

| Score | AI count | Human count |
|-------|----------|-------------|
| 3 | 1 | 7 |
| 4 | 9 | 11 |
| 5 | 10 | 2 |

### 香港報章語體 / HK voice

| Score | AI count | Human count |
|-------|----------|-------------|
| 3 | 0 | 6 |
| 4 | 18 | 8 |
| 5 | 2 | 6 |

### GEO 結構質量 / GEO structure

| Score | AI count | Human count |
|-------|----------|-------------|
| 3 | 2 | 8 |
| 4 | 16 | 12 |
| 5 | 2 | 0 |

### 詞彙一致性 / Glossary

| Score | AI count | Human count |
|-------|----------|-------------|
| 3 | 1 | 4 |
| 4 | 2 | 9 |
| 5 | 17 | 7 |

### 語言質量 / Language quality

| Score | AI count | Human count |
|-------|----------|-------------|
| 3 | 0 | 3 |
| 4 | 4 | 5 |
| 5 | 16 | 12 |

## Exact Match Rates

How often human and AI gave the exact same score (not just correlated).

| Criterion | Exact matches | Rate |
|-----------|---------------|------|
| 事實忠實度 / Fidelity | 8/20 | 40% |
| 資訊保留度 / Info preservation | 7/20 | 35% |
| 香港報章語體 / HK voice | 10/20 | 50% |
| GEO 結構質量 / GEO structure | 9/20 | 45% |
| 詞彙一致性 / Glossary | 7/20 | 35% |
| 語言質量 / Language quality | 11/20 | 55% |

## would_train_on Agreement

| Metric | Value |
|--------|-------|
| Agreement | 9/20 (45%) |
| Disagreements | 11 |

Disagreement details:

| article_id | AI says | Human says |
|------------|---------|------------|
| 1f8c16c39abd | True | False |
| e8145af1c864 | True | False |
| 5390f1802d3b | True | False |
| 37a9e073d30d | True | False |
| b2389a5e5dff | True | False |
| b8151a1e41bd | True | False |
| 86ee87251adf | True | False |
| 35dfe3ce6a46 | True | False |
| 42c88bff2e6d | True | False |
| bc3c66eabeb6 | True | False |
| b3f31fea1943 | True | False |

## Interpretation

**Weak/negligible agreement (r < 0.5):** 事實忠實度 / Fidelity, 資訊保留度 / Info preservation, 香港報章語體 / HK voice, GEO 結構質量 / GEO structure, 詞彙一致性 / Glossary, 語言質量 / Language quality

**Human scored notably harsher on:** 事實忠實度 / Fidelity, 資訊保留度 / Info preservation, GEO 結構質量 / GEO structure, 詞彙一致性 / Glossary, 語言質量 / Language quality

## Decision Guidance

The overall correlation is below 0.5. Before trusting the AI judge's bulk scores, investigate per-criterion disagreements and consider whether the rubric needs revision or whether evaluator fatigue affected the human scores.

## Methodological Notes

- The human evaluator noted fatigue during scoring, which may introduce random noise. Random noise lowers r but does not create systematic bias, so it makes the correlation a conservative estimate (true agreement is likely higher than measured).
- With n=20 per criterion, Pearson r has wide confidence intervals. Values between 0.3 and 0.7 should be interpreted cautiously.
- The human evaluator identified systematic GEO structural weaknesses (lead duplication, FAQ redundancy, weak atomic-fact density) that may not be fully captured by the geo_structure criterion's rubric anchors. This suggests the rubric itself may underspecify GEO quality -- a finding for future rubric revision, not a flaw in the scoring.
