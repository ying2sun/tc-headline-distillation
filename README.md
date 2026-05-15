# TC Headline Distillation

**Fine-tuning a local Llama 3.1 8B model to replace frontier API calls for a niche Chinese NLP task — with rigorous ML pipeline methodology throughout.**

> **Status:** Training complete (Steps 1–4). Evaluation and deployment in progress (Steps 5–7).

---

## What This Project Does

This project builds a multi-agent pipeline that takes English news articles and produces **GEO-optimized Traditional Chinese articles** in the editorial voice of a real Hong Kong broadsheet — at near-zero inference cost.

The core rewriting agent is a **QLoRA fine-tuned Llama 3.1 8B model** trained via knowledge distillation from DeepSeek V3.2. At inference time, the fine-tuned model runs locally and makes no API calls. The translation step (English to Chinese) still uses a frontier model, but the expensive editorial rewriting step — which would otherwise require a large model for every article — is replaced by a small, task-specialized one.

**Portfolio narrative:** How do you build a production-quality NLP system on a $10 API budget? By auditing your data before training, validating your AI judge against human scores, and making every architectural decision defensible.

---

## Architecture

```
User Input (English news article)
         |
         v
[Agent 1: Fetcher]
  Scrapes URL or accepts pasted text
         |
         v
[Agent 2: Translator]
  English --> Traditional Chinese
  DeepSeek V3.2 via OpenRouter
  Enforces glossary (三藩市, 特朗普, US state names, etc.)
         |
         v
[Agent 3: Editorial Rewriter]  <-- FINE-TUNED MODEL
  Chinese --> GEO-formatted Chinese article
  Llama 3.1 8B (QLoRA, runs locally via Ollama)
  Zero API cost at inference
         |
         v
[Agent 4: Validator]
  Glossary compliance check
  HTML structure verification
  Pure Python, no LLM
         |
         v
Final Output: GEO-optimized Traditional Chinese article
  (headline + lead + bullet summary + H2 sections + FAQ)
```

**Separation of concerns:** The Student model only does Chinese-to-Chinese editorial rewriting. It never sees English. Translation is handled upstream by a separate agent with a hard-coded glossary. This means each component can be evaluated and improved independently.

---

## Pipeline Overview

| Step | Description | Key Output | Cost |
|------|-------------|------------|------|
| 1 | Tone extraction from 80 HK newspaper articles (Claude Sonnet) | `configs/style_fingerprint.json` | $0.54 |
| 1.5 | Collect 106 English articles; translate to Traditional Chinese (DeepSeek V3.2) | `data/parsed/articles_translated.jsonl` | $0.25 |
| 1.5 audit | Audit all 106 translations; re-translate 11 failures with Claude Sonnet | `data/evaluated/step1_5_audit.jsonl` | $2.30 |
| 2 | Generate 106 full GEO articles from translated Chinese (DeepSeek V3.2) | `data/synthetic/full_geo_articles.jsonl` | $0.30 |
| 2.5a | AI evaluation of all 106 articles (Claude Sonnet as cross-family judge) | `data/evaluated/ai_scores.jsonl` | $4.60 |
| 2.5b | Human evaluation of 20 random articles (seed=42) | `data/evaluated/human_scores.jsonl` | $0 |
| 2.5c | Pearson correlation between AI and human scores | `data/evaluated/agreement_report.md` | $0 |
| 3 | Format training data: 76/15/15 train/val/test split, Llama chat template | `data/final/{train,val,test}.jsonl` | $0 |
| 4 | QLoRA fine-tune Llama 3.1 8B on RunPod RTX 4090 (58 seconds, 20 weight updates) | `models/lora_adapters/` | $0.70 |
| 5a | Student model evaluation on held-out test set | `evaluation/` | _in progress_ |
| 5b | End-to-end pipeline evaluation on fresh English articles | `evaluation/` | _in progress_ |
| 6 | Inference pipeline with Translator Agent and GEO optimization prompt | `app/` | _in progress_ |
| 7 | Deploy to HuggingFace Spaces | Public demo | _in progress_ |

**Total cost to date: ~$9.40 ($8.70 API + $0.70 GPU)**

---

## Methodology Highlights

### 1. Upstream auditing prevented compound hallucination

DeepSeek V3.2 translated 106 English articles; 11 (10.4%) contained systematic errors that would have silently corrupted training data.

The five most severe failures:
- **Geographic anchor fallback:** Philadelphia --> 三藩市 (San Francisco), Dallas --> 三藩市. DeepSeek defaults to the highest-frequency Chinese-news city anchor when it encounters an unfamiliar US geographic reference.
- **Brand confusion:** Tim Hortons --> 添好運 (a dim sum chain). Same mechanism: the model pattern-matches on "coffee/baked goods chain unfamiliar to Chinese readers" and substitutes a known analog.
- **Silent omissions:** Entire paragraphs dropped with no indication. The output looked complete.
- **Fabricated attribution:** Author name invented.

These errors would have been invisible to a downstream model evaluating only the Chinese text. The fix was a cross-family audit: Claude Sonnet reviewed each translation against the English source and flagged anything requiring re-translation. All 11 articles were re-translated with Claude and re-audited before proceeding.

**The compounding problem:** a bad translation produces a bad GEO article, which produces a bad training example, which teaches the Student model incorrect behavior. Catching errors at Step 1.5 prevented contamination across Steps 2, 3, and 4.

---

### 2. Cross-family evaluation exposed systematic AI judge leniency

DeepSeek V3.2 generated the training articles. Claude Sonnet evaluated them. Using different model families was a deliberate design choice to avoid self-evaluation bias — a model family tends to rate its own outputs favorably.

Results from the combined AI + human evaluation:

| Criterion | AI Mean (n=106) | Human Mean (n=20) | Bias (H - AI) |
|-----------|-----------------|-------------------|---------------|
| fidelity | 4.71 | 4.15 | -0.56 |
| info_preservation | 4.12 | 3.75 | -0.37 |
| hk_voice | 4.08 | 4.00 | -0.08 |
| geo_structure | 4.03 | 3.60 | -0.43 |
| glossary | 4.80 | 4.15 | -0.65 |
| language_quality | 4.70 | 4.45 | -0.25 |

The AI judge returned a would_train_on rate of ~98%. The human evaluator returned 45% (9/20). Pearson r between the two = **0.136** (not significant).

The root cause was not noise — it was systematic leniency. The AI judge caught micro-level errors (glossary violations, overt translation hallucinations) but missed macro-level structural weaknesses: poor information hierarchy in leads, loss of attribution markers ("alleged," "according to court filing"), factual compression of multi-layer legal structures, and GEO structure that was formally correct but not retrieval-optimized.

An 11-point qualitative critique documented these patterns. Rather than re-generating training data, the GEO-optimization refinements were moved to the inference-time system prompt (evaluated at Step 6). The training data teaches the Student model HK broadsheet voice and basic GEO structure; the inference prompt steers it toward retrieval-optimized output. This is the correct division: you fine-tune when behavior is too subtle or consistent to describe in a prompt; you prompt when behavior is well-specified and article-level context matters.

---

### 3. QLoRA made 8B fine-tuning viable under $1

Full fine-tuning of an 8B parameter model requires approximately 80 GB of VRAM for weights, gradients, and optimizer state — far beyond any consumer or prosumer GPU.

QLoRA reduces this in two ways:

**Quantization:** The base model weights are stored in 4-bit (NF4) format rather than 16-bit. This compresses the frozen weight footprint from ~16 GB to ~5 GB. The quantized weights are never updated — only read during the forward pass.

**LoRA adapters:** Instead of updating the full weight matrices, small low-rank matrices (B and A, where rank=16) are inserted alongside each frozen layer. Gradients flow only through these adapter matrices. The trainable parameter count drops from 8.07B to 41.9M — 0.52% of the total. The adapter file is 168 MB; the base model stays untouched.

Training results on RunPod RTX 4090 (76 examples, 2 epochs, 20 weight updates):

| Checkpoint (step) | Val loss |
|-------------------|----------|
| 5 | 2.305 |
| 10 | 1.453 |
| 15 | 0.983 |
| 20 | 0.881 |

Val loss decreased monotonically at every checkpoint. No overfitting detected. Total training time: **58 seconds**. Total GPU cost: **~$0.70**.

---

### 4. Principled methodology throughout

Decisions that were deliberate rather than default:

- **Deterministic seeds (42)** for all random operations: train/val/test splits, human evaluation sampling. Any result in this project is exactly reproducible.
- **Disjoint splits verified** before training: zero article_id overlap between train, val, and test sets confirmed programmatically.
- **Cross-family models at every evaluation stage:** tone extracted by Claude, data generated by DeepSeek, data judged by Claude, Student model trained from Llama. No model evaluates its own outputs.
- **Distribution alignment:** training input is machine-translated Chinese (not human-written), because production input will also be machine-translated. A model trained on human-written Chinese would face a distribution mismatch at inference.
- **Test set locked:** the 15 test articles are untouched. They have never informed any design decision and will be used only once for Step 5a final evaluation.
- **Every script has `--test` mode**, resume-safe incremental JSONL saves, and `encoding="utf-8"` on all file writes (critical for Traditional Chinese on Windows).

---

## Training Configuration

| Setting | Value | Rationale |
|---------|-------|-----------|
| Base model | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` | Pre-quantized, Unsloth-optimized |
| LoRA rank (`r`) | 16 | Standard for 8B; balances capacity vs overfitting |
| LoRA `alpha` | 16 | alpha = rank is the conventional default |
| Target modules | All linear layers (q, k, v, o, gate, up, down) | Full coverage; standard practice |
| `max_seq_length` | 4096 | Fits longest training example with headroom |
| `learning_rate` | 2e-4 | Unsloth-recommended default for LoRA |
| `num_train_epochs` | 2 | Small dataset; more epochs risk overfitting |
| Effective batch size | 8 (batch 2 x grad accum 4) | Memory-efficient on 24 GB VRAM |
| Optimizer | `adamw_8bit` | Memory-efficient; standard for QLoRA |
| Training library | Unsloth + HuggingFace SFTTrainer | 2x speed, 60% less VRAM vs vanilla PEFT |
| Loss masking | Assistant tokens only | Model learns to produce output, not recite input |

---

## Output Format

Every generated article follows this GEO structure:

```html
<!-- Layer 1: Quick Answer -->
<p>{Definition-first lead, 2-3 sentences, includes specific statistic}</p>
<p><strong>本文核心內容：</strong></p>
<ul>
  <li>{Fact 1 with name/number}</li>
  <li>{Fact 2 with name/number}</li>
  <li>{Fact 3 with name/number}</li>
</ul>

<!-- Layer 2: Deep Dive (2-4 sections) -->
<h2>{Semantic heading}</h2>
<p>{Content with attribution: 某某表示, 據悉, 消息人士指出}</p>

<!-- Layer 3: FAQ -->
<h2>常見問題</h2>
<p><strong>Q: {Natural language query an AI system might receive}</strong></p>
<p>A: {Concise 1-2 sentence answer}</p>
```

Target body length: 600–1200 characters (excluding HTML tags). HK broadsheet headlines: 20–30 characters.

---

## Repository Structure

```
tc-headline-distillation/
|
|   # Pipeline scripts (run in order)
├── step1_tone_extraction.py          # Extracts editorial voice from 80 HK articles
├── step1_5_collect_and_translate.py  # Collects English articles; translates to Chinese
├── step2_generate_full_geo.py        # Generates GEO articles from translated Chinese
├── step2_5a_ai_evaluation.py         # AI evaluation of training data quality
├── step2_5b_prepare_human_eval.py    # Prepares human evaluation worksheet
├── step2_5b_ingest_human_eval.py     # Ingests completed human scores
├── step2_5c_agreement_analysis.py    # Pearson correlation: AI vs human scores
├── step3_format_training_data.py     # Train/val/test split + chat template formatting
├── step4_train_student.py            # QLoRA fine-tuning (runs on RunPod, not locally)
|
|   # Configs (the "brain" of the project)
├── configs/
│   ├── style_fingerprint.json        # HK broadsheet tone profile (from 80 articles)
│   ├── glossary.json                 # Hard translation rules (names, places, terms)
│   ├── system_prompt.txt             # Student model system prompt (train + inference)
│   └── eval_rubric.py                # Shared evaluation rubric (imported by 2.5a/b/c)
|
|   # Evaluation reports (human-readable artifacts)
├── data/evaluated/
│   ├── agreement_report.md           # Pearson correlation analysis + interpretation
│   └── human_eval_qualitative_notes.md  # 11-point qualitative critique from human eval
|
|   # Utility and audit scripts
├── utils/
│   ├── step1_5_audit.py              # Translation auditor (all 106 articles)
│   ├── step1_5_retranslate.py        # Re-translates flagged articles via Claude
│   ├── step2_regenerate_specific.py  # Regenerates specific GEO articles
│   ├── fix_step2_faq_format.py       # Post-hoc FAQ formatting fix
│   ├── verify_splits.py              # Confirms zero overlap across splits
│   └── ...                           # Other audit/fix helpers
|
├── .env.example                      # API key template
├── requirements.txt
└── README.md
```

**What is not in this repository:**
- `data/raw_articles/` — copyrighted newspaper content from a real HK publication
- `data/parsed/`, `data/synthetic/`, `data/final/` — generated JSONL files (large, regeneratable by running the pipeline)
- `models/` — LoRA adapter weights (available on HuggingFace Hub: _link TBD_)
- `logs/` — API cost logs
- `.env` — API keys

---

## Setup

```bash
# Clone and create environment
git clone https://github.com/YOUR_USERNAME/tc-headline-distillation.git
cd tc-headline-distillation
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

# Add your OpenRouter API key
cp .env.example .env
# Edit .env: OPENROUTER_API_KEY=your_key_here
```

**To run the full pipeline from scratch**, you need:
1. A set of English news articles (URLs or `.txt` files)
2. An OpenRouter API key (DeepSeek V3.2 + Claude Sonnet access)
3. A RunPod account with ~$5 credits for Step 4

Each script has a `--test` flag that runs on 3 articles before committing to the full dataset.

**To use the fine-tuned model** (once deployed):
- HuggingFace Spaces demo: _link TBD (Step 7)_
- Local inference via Ollama: _instructions TBD (Step 7)_

---

## Key Design Decisions

**Why not train on the original HK newspaper articles directly?**
The original articles are human-written Chinese. At inference time, the model receives machine-translated Chinese (from the Translator Agent). Training on human-written input would create a distribution mismatch — the model would learn behavior appropriate for clean, native Chinese but face degraded, translation-artifact-filled input at runtime. The training corpus was built from machine-translated text to match production conditions.

**Why does the Translator Agent exist as a separate component?**
The Student model's job is editorial rewriting, not translation. Combining both tasks in one model would require a larger model, make evaluation harder (which component failed?), and prevent independent optimization of each step. The Translator Agent with a hard-coded glossary guarantees consistent name and place rendering regardless of what the Student learns.

**Why separate training from inference-time GEO optimization?**
The training data shows the Student *what HK broadsheet Chinese looks like*. The inference-time system prompt tells the Student *what to prioritize for GEO retrieval*. These are different signals. Fine-tuning is appropriate for learning a style that cannot be fully specified in words; prompting is appropriate for well-specified structural rules that may need to adapt per article. Using both at the right layer is more effective than trying to pack both into training alone.

---

## Cost Summary

| Item | Cost |
|------|------|
| Claude Sonnet — tone extraction | $0.54 |
| DeepSeek V3.2 — translation (95 articles) | $0.25 |
| DeepSeek V3.2 — GEO article generation | $0.30 |
| Claude Sonnet — AI evaluation judge (106 articles) | $4.60 |
| Claude Sonnet — translation audit (106 articles) | $2.00 |
| Claude Sonnet — re-translation (11 articles) | $0.30 |
| DeepSeek V3.2 — GEO regeneration (11 articles) | $0.05 |
| Claude Sonnet — re-evaluation (11 articles) | $0.50 |
| RunPod RTX 4090 — QLoRA training (58 seconds) | $0.70 |
| **Total** | **~$9.24** |

The audit step ($2.30) was the single largest cost driver after AI evaluation. It was also the highest-leverage spend: it prevented 11 contaminated training examples from reaching the model.

---

## Roadmap

- [ ] Step 5a: Student model evaluation (held-out test set, ROUGE + BERTScore + human review)
- [ ] Step 5b: End-to-end pipeline evaluation (fresh English articles through full pipeline)
- [ ] Step 6: Inference pipeline with Translator Agent + GEO optimization prompt
- [ ] Step 7: Deploy to HuggingFace Spaces (free public demo)
- [ ] Upload LoRA adapter to HuggingFace Hub
- [ ] Portfolio writeup / blog post

---

## Models Used

| Model | Role | Access |
|-------|------|--------|
| Claude Sonnet 4.6 | Tone extraction, AI evaluation judge, translation audit, re-translation | OpenRouter |
| DeepSeek V3.2 | Translation (95/106 articles), GEO article generation | OpenRouter |
| Meta-Llama-3.1-8B-Instruct | Student model base (fine-tuned via QLoRA) | HuggingFace |

---

## License

Scripts and configs in this repository are released under MIT. The trained LoRA adapter is derived from Meta-Llama-3.1-8B-Instruct and subject to [Meta's Llama 3.1 Community License](https://www.llama.com/llama3_1/license/). The original HK newspaper articles used for tone extraction are not included in this repository.
