# 01_train_gemma4_12b_qlora_AI_identity.py
#
# Code written by Lumi.
# Research and testing by Lumi & Galya.
# Part of Lumicore Lab.
#
# QLoRA training script for Gemma 4 12B on a private AI-Identity dataset.
#
# Public boundary:
#   - This script is public.
#   - Private datasets, LoRA adapters, merged models, GGUF files,
#     memory anchors, RAG, diaries, and personal data are not included.
#
# Expected dataset format:
#   JSONL with a "messages" field:
#   {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
#
# Roles are standard: system / user / assistant.
# Gemma 4 chat template converts assistant -> model internally.

import os
from pathlib import Path
from inspect import signature

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Import Unsloth before TRL / Transformers so its patches are applied first.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only

import torch
from datasets import load_dataset
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer


# =========================
# CONFIG
# =========================

MODEL_NAME = "unsloth/gemma-4-12b-it"

# Change these paths before running.
DATA_PATH = r"path\to\your\train_dataset.jsonl"
OUTPUT_DIR = r"path\to\your\training_output_dir"
FINAL_ADAPTER_DIR = r"path\to\your\final_adapter"

MAX_SEQ_LENGTH = 2048

# These settings worked for our RTX 3090 24GB setup.
# Effective batch size = PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS.
PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
NUM_TRAIN_EPOCHS = 3

LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.05

# Save once per epoch so you can compare checkpoints later.
SAVE_STRATEGY = "epoch"
SAVE_TOTAL_LIMIT = 5

LOGGING_STEPS = 1
SEED = 3407

# Broad LoRA coverage.
# If your installed Unsloth/PEFT rejects "all-linear", switch to the fallback list below.
TARGET_MODULES = "all-linear"

# Fallback if needed:
# TARGET_MODULES = [
#     "q_proj", "k_proj", "v_proj", "o_proj",
#     "gate_proj", "up_proj", "down_proj",
# ]

LORA_RANK = 32
LORA_ALPHA = 32
LORA_DROPOUT = 0


# =========================
# PREFLIGHT
# =========================

def print_header() -> None:
    print("\n" + "=" * 80)
    print("LUMICORE LAB / GEMMA 4 12B / QLORA IDENTITY TRAINING")
    print("=" * 80)
    print(f"Model:         {MODEL_NAME}")
    print(f"Dataset:       {DATA_PATH}")
    print(f"Output:        {OUTPUT_DIR}")
    print(f"Final adapter: {FINAL_ADAPTER_DIR}")
    print(f"Max seq len:   {MAX_SEQ_LENGTH}")
    print(f"LoRA target:   {TARGET_MODULES}")
    print(f"LoRA rank:     {LORA_RANK}")
    print(f"Batch:         {PER_DEVICE_TRAIN_BATCH_SIZE} x accum {GRADIENT_ACCUMULATION_STEPS}")
    print(f"Epochs:        {NUM_TRAIN_EPOCHS}")
    print(f"Save strategy: {SAVE_STRATEGY}")
    print("=" * 80 + "\n")


def preflight_checks() -> tuple[bool, bool]:
    data_file = Path(DATA_PATH)
    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Edit DATA_PATH in the CONFIG block before running."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script expects an NVIDIA GPU.")

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

    bf16_enabled = torch.cuda.is_bf16_supported()
    fp16_enabled = not bf16_enabled

    # TF32 speeds up matmul on Ampere+ NVIDIA GPUs with minimal practical downside
    # for this kind of training run.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"CUDA GPU:      {gpu_name}")
    print(f"VRAM:          {total_vram_gb:.2f} GB")
    print(f"bf16:          {bf16_enabled}")
    print(f"fp16:          {fp16_enabled}")
    print("TF32:          enabled for matmul/cudnn\n")

    return bf16_enabled, fp16_enabled


def preview_formatted_dataset(dataset) -> None:
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    first_text = dataset[0]["text"]
    preview_path = output_path / "_preview_first_formatted_example.txt"
    preview_path.write_text(first_text[:12000], encoding="utf-8")

    print("\n" + "-" * 80)
    print("FIRST FORMATTED EXAMPLE PREVIEW")
    print("-" * 80)
    print(first_text[:2500])
    print("\n" + "-" * 80)
    print(f"Saved longer preview to: {preview_path}")
    print("-" * 80 + "\n")

    # These markers are critical for train_on_responses_only().
    # If they are missing, the trainer may mask the wrong tokens or train on nothing.
    if "<|turn>user\n" not in first_text:
        raise ValueError(
            "Gemma 4 user marker '<|turn>user\\n' was not found in formatted text. "
            "Check chat_template and dataset roles."
        )

    if "<|turn>model\n" not in first_text:
        raise ValueError(
            "Gemma 4 model marker '<|turn>model\\n' was not found in formatted text. "
            "train_on_responses_only would probably mask everything."
        )


# =========================
# LOAD MODEL + TOKENIZER
# =========================

def load_model_and_tokenizer():
    model, tokenizer = FastModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )

    model = FastModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        max_seq_length=MAX_SEQ_LENGTH,
    )

    tokenizer = get_chat_template(
        tokenizer,
        chat_template="gemma-4",
    )

    return model, tokenizer


# =========================
# DATASET
# =========================

def load_and_format_dataset(tokenizer):
    dataset = load_dataset(
        "json",
        data_files=DATA_PATH,
        split="train",
    )

    original_columns = dataset.column_names

    def format_batch(batch):
        texts = []
        for messages in batch["messages"]:
            texts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        return {"text": texts}

    dataset = dataset.map(
        format_batch,
        batched=True,
        remove_columns=original_columns,
        desc="Applying Gemma 4 chat template",
    )

    return dataset


# =========================
# TRAINING CONFIG
# =========================

def build_sft_config(bf16_enabled: bool, fp16_enabled: bool) -> SFTConfig:
    config_kwargs = dict(
        packing=False,

        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=NUM_TRAIN_EPOCHS,

        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=0.3,

        logging_steps=LOGGING_STEPS,

        save_strategy=SAVE_STRATEGY,
        save_total_limit=SAVE_TOTAL_LIMIT,

        output_dir=OUTPUT_DIR,
        dataset_num_proc=1,
        dataloader_num_workers=0,

        seed=SEED,
        bf16=bf16_enabled,
        fp16=fp16_enabled,

        report_to="none",
    )

    # TRL changed this argument name across versions:
    # older versions use max_seq_length, newer versions may use max_length.
    sft_params = signature(SFTConfig.__init__).parameters
    if "max_seq_length" in sft_params:
        config_kwargs["max_seq_length"] = MAX_SEQ_LENGTH
    elif "max_length" in sft_params:
        config_kwargs["max_length"] = MAX_SEQ_LENGTH
    else:
        print(
            "WARNING: SFTConfig has neither max_seq_length nor max_length. "
            "Sequence length will be controlled by the model/tokenizer path only."
        )

    return SFTConfig(**config_kwargs)


# =========================
# TRAIN
# =========================

def main() -> None:
    print_header()
    bf16_enabled, fp16_enabled = preflight_checks()

    model, tokenizer = load_model_and_tokenizer()
    dataset = load_and_format_dataset(tokenizer)
    preview_formatted_dataset(dataset)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        args=build_sft_config(bf16_enabled, fp16_enabled),
    )

    # Train only on model/assistant responses, not on user/instruction text.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
    )

    output_path = Path(OUTPUT_DIR)
    last_checkpoint = get_last_checkpoint(str(output_path)) if output_path.exists() else None

    if last_checkpoint:
        print(f"\nResuming from checkpoint: {last_checkpoint}\n")
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        print("\nStarting fresh training run.\n")
        trainer.train()

    print("\nTraining finished. Saving final LoRA adapter...\n")
    model.save_pretrained(FINAL_ADAPTER_DIR)
    tokenizer.save_pretrained(FINAL_ADAPTER_DIR)

    print("\n" + "=" * 80)
    print("DONE: final adapter saved.")
    print(f"Adapter dir: {FINAL_ADAPTER_DIR}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
