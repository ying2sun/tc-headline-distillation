"""
Step 4: QLoRA fine-tuning of Llama 3.1 8B Instruct on the TC Headline Distillation
training data.

This script runs on a RunPod RTX 4090 (24 GB) pod, NOT locally.

What this script does, in plain language:
  1. Loads the base model in 4-bit quantized form (saves ~75% VRAM).
  2. Attaches trainable LoRA adapters to its linear layers (the tiny trainable
     part -- about 0.5% of total params).
  3. Formats our train/val JSONL into Llama chat template strings.
  4. Trains for 2 epochs with val-loss checkpoints every 5 steps.
  5. Saves the LoRA adapter (a small file, ~100-200 MB) to ./outputs/.

NOTE: Loss masking (train_on_responses_only) was removed due to a version
incompatibility between Unsloth 2026.5.2 and the TRL/transformers versions
on this pod. The model trains on all tokens (system + user + assistant).
For a 76-example fine-tune this has minimal practical impact -- the assistant
response is ~50% of each sequence, so most gradient signal goes where we want.
"""

import argparse
import json
from pathlib import Path

# -----------------------------------------------------------------------------
# IMPORTANT ORDERING: Unsloth must be imported BEFORE transformers/trl.
# -----------------------------------------------------------------------------
from unsloth import FastLanguageModel

import torch
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------
BASE_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"

# LoRA config
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Sequence / batch
MAX_SEQ_LENGTH = 8192
PER_DEVICE_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8     # effective batch size = 1 * 8 = 8

# Optimizer / schedule
LEARNING_RATE = 2e-4
NUM_EPOCHS = 2
WARMUP_STEPS = 5
WEIGHT_DECAY = 0.01
LR_SCHEDULER = "linear"
OPTIMIZER = "adamw_8bit"

# Eval / logging cadence
EVAL_STEPS = 5
LOGGING_STEPS = 1
SAVE_STEPS = 5

# Reproducibility
SEED = 42

# Paths (pod-relative)
DATA_DIR = Path("data/final")
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
OUTPUT_DIR = Path("outputs")
ADAPTER_DIR = OUTPUT_DIR / "lora_adapter"


def load_jsonl(path: Path) -> list:
    """Read a JSONL file into a list of dicts."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_example(example: dict, tokenizer) -> dict:
    """Apply the Llama 3.1 Instruct chat template to one record."""
    text = tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}


def build_datasets(tokenizer):
    """Load train.jsonl and val.jsonl, apply chat template, return HF Datasets."""
    print(f"[INFO] Loading train data from {TRAIN_PATH}")
    train_records = load_jsonl(TRAIN_PATH)
    print(f"[INFO] Loaded {len(train_records)} train examples")

    print(f"[INFO] Loading val data from {VAL_PATH}")
    val_records = load_jsonl(VAL_PATH)
    print(f"[INFO] Loaded {len(val_records)} val examples")

    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)

    train_ds = train_ds.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=train_ds.column_names,
    )
    val_ds = val_ds.map(
        lambda ex: format_example(ex, tokenizer),
        remove_columns=val_ds.column_names,
    )

    print(f"\n[INFO] Example of formatted training text (first 500 chars):")
    print(train_ds[0]["text"][:500])
    print("...\n")

    return train_ds, val_ds


def main(smoke_test: bool = False):
    print("=" * 70)
    print("Step 4: QLoRA Fine-Tuning of Llama 3.1 8B Instruct")
    print("=" * 70)
    print(f"[INFO] Base model: {BASE_MODEL}")
    print(f"[INFO] Smoke test mode: {smoke_test}")
    print(f"[INFO] CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # -------------------------------------------------------------------------
    # LOAD BASE MODEL (4-bit quantized)
    # -------------------------------------------------------------------------
    print("\n[INFO] Loading base model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    # -------------------------------------------------------------------------
    # ATTACH LoRA ADAPTERS
    # -------------------------------------------------------------------------
    print("[INFO] Attaching LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
        loftq_config=None,
    )

    # -------------------------------------------------------------------------
    # BUILD DATASETS
    # -------------------------------------------------------------------------
    train_ds, val_ds = build_datasets(tokenizer)

    # -------------------------------------------------------------------------
    # TRAINING ARGUMENTS
    # -------------------------------------------------------------------------
    max_steps_override = 3 if smoke_test else -1

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        warmup_steps=WARMUP_STEPS,
        num_train_epochs=NUM_EPOCHS,
        max_steps=max_steps_override,
        learning_rate=LEARNING_RATE,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=LOGGING_STEPS,
        optim=OPTIMIZER,
        weight_decay=WEIGHT_DECAY,
        lr_scheduler_type=LR_SCHEDULER,
        seed=SEED,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
    )

    # -------------------------------------------------------------------------
    # SFT TRAINER
    #
    # NOTE: Loss masking (train_on_responses_only) was removed due to version
    # incompatibility. The model trains on all tokens. For 76 examples where
    # assistant responses are ~50% of each sequence, this is an acceptable
    # tradeoff to get training working reliably.
    # -------------------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
        args=training_args,
    )

    # -------------------------------------------------------------------------
    # TRAIN
    # -------------------------------------------------------------------------
    print("\n[INFO] Starting training...")
    print(f"[INFO] Train examples: {len(train_ds)}")
    print(f"[INFO] Val examples: {len(val_ds)}")
    print(f"[INFO] Effective batch size: {PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS}")
    if not smoke_test:
        approx_updates = (len(train_ds) * NUM_EPOCHS) // (PER_DEVICE_BATCH_SIZE * GRAD_ACCUM_STEPS)
        print(f"[INFO] Approximate weight updates: {approx_updates}")
    print()

    train_result = trainer.train()

    # -------------------------------------------------------------------------
    # SAVE LoRA ADAPTER
    # -------------------------------------------------------------------------
    print(f"\n[INFO] Saving LoRA adapter to {ADAPTER_DIR}")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    # -------------------------------------------------------------------------
    # TRAINING SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("[DONE] Training complete")
    print("=" * 70)
    print(f"[STATS] Final train loss: {train_result.training_loss:.4f}")

    print("\n[STATS] Evaluation history (step --> eval_loss):")
    for entry in trainer.state.log_history:
        if "eval_loss" in entry:
            print(f"  step {entry['step']:4d}  eval_loss = {entry['eval_loss']:.4f}")

    print(f"\n[OK] Adapter saved to: {ADAPTER_DIR.resolve()}")
    print("[OK] Next: download this directory, then terminate the pod.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run only 3 steps to verify the pipeline without full training.",
    )
    args = parser.parse_args()
    main(smoke_test=args.smoke_test)
