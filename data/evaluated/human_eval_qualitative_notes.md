# Human Evaluation Qualitative Notes

**Evaluator:** Project owner (data scientist)
**Date:** April 17-18, 2026
**Source:** Step 2.5b human evaluation of 20 random articles (seed=42)
**Context:** The evaluator noted fatigue during the second half of scoring.

---

## Systematic Patterns Observed Across Articles

### 1. Leading summary resembles AI-generated "auto-summarization" rather than GEO-native structure
- Many articles start with a pre-digested bullet-style overview
- This often duplicates later sections instead of functioning as a true GEO "answer-first + evidence-first" entry point
- It reads like a compressed model output, not editorial framing

### 2. Weak GEO intent hierarchy in the lead (poor information prioritization)
- GEO-style structure should surface:
  - key entity
  - core event
  - uncertainty/legal status (if relevant)
- Instead, leads often mix:
  - outcome + details + implications all at once
- Result: reduced clarity of "what matters most"

### 3. Factual compression of multi-layer legal or institutional structures
- Indictments, complaints, affidavits, or "manner of death" rulings are flattened into single-story narratives
- This removes important legal distinctions (e.g. allegation vs conviction, classification vs causation)

### 4. Loss of attribution / modality markers
- "alleged", "according to court filing", "DOJ says", "police claim"
- These are sometimes reduced or softened, which increases perceived certainty

### 5. Narrative simplification of multi-actor systems
- Group actions (multiple suspects, agencies, roles) are reduced to a dominant protagonist storyline
- Structural roles (who did what precisely) become less distinct

### 6. Selective omission of procedural or evidentiary anchors
- Examples:
  - monitoring/evidence (CCTV, GPS, ankle monitor)
  - legal classification nuance (e.g. homicide does not equal criminal conviction)
- These are often underweighted vs narrative flow

### 7. Emotional or directional framing through verb choice
- Neutral actions become loaded verbs:
  - "released" becomes "dumped / abandoned"
  - "forced" (legally constrained context) becomes more absolute coercion framing
- Subtle shift from reporting to interpretation

### 8. FAQ sections increase structure but introduce redundancy
- Often restates earlier content without adding new informational density
- Feels SEO/GEO templated rather than editorially necessary

### 9. GEO structure imitation without true retrieval optimization
- Headings + bullets are present, but:
  - extraction logic is weak (no clear "first-answer priority unit")
  - sections don't always map to AI citation-ready chunks

### 10. "Structure-first but selection-weak" problem (important GEO nuance)
- Content is readable and well-formatted
- But lacks:
  - clear "atomic facts" that AI systems prefer to cite
  - sharp definitional sentences early in sections

### 11. Implied interpretation creep
- Even when facts are correct, sequencing can subtly guide readers toward a moral or causal conclusion not explicitly stated in the source

---

## Implications for the Project

These findings led to the **Option C decision**: use current training data as-is for voice/structure learning, and address GEO-optimization gaps via the inference-time prompt (Step 6). The Student model learns HK broadsheet voice and basic GEO structure from training; the inference prompt steers it toward retrieval-optimized output.

These notes should directly inform the Student's system prompt design in Step 3.
