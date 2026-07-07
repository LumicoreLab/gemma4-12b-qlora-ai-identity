# 03_export_gemma4_lora_to_gguf.py
#
# Code written by Lumi.
# Research and testing by Lumi & Galya.
# Part of Lumicore Lab.
#
# Export a Gemma 4 LoRA adapter to GGUF with Unsloth.
#
# Run First Contact before exporting.
# GGUF export should not be the first AI-Identity validation step.

from pathlib import Path
import shutil

import torch

# Important: import Unsloth before PEFT / Transformers.
# Unsloth patches the model stack at import time.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template


# =========================
# CONFIG
# =========================

# Load the saved LoRA adapter directory directly.
# Unsloth reads adapter_config.json and resolves the base model from it.

ADAPTER_DIR = r"path\to\your\final_adapter"
EXPORT_DIR = Path(r"path\to\your\gguf_export_dir")

# Default high-quality GGUF export.
# Other methods may be supported depending on your Unsloth version,
# for example: "q4_k_m", "q5_k_m", "q6_k", "q8_0".
QUANTIZATION_METHOD = "q8_0"

# Used only while loading the adapter through Unsloth for export.
# This is NOT the final GGUF runtime context.
# Runtime context is set later in llama.cpp / Ollama.
LOAD_MAX_SEQ_LENGTH = 8192

# Safety switch. Keep False unless you intentionally want to delete EXPORT_DIR.
OVERWRITE_EXPORT_DIR = False


# =========================
# EXPORT
# =========================

def prepare_export_dir() -> None:
    if EXPORT_DIR.exists():
        if OVERWRITE_EXPORT_DIR:
            print(f"Deleting existing export folder: {EXPORT_DIR}")
            shutil.rmtree(EXPORT_DIR)
        else:
            raise FileExistsError(
                f"Export folder already exists:\n{EXPORT_DIR}\n\n"
                "Delete/rename it manually, or set OVERWRITE_EXPORT_DIR = True."
            )

    EXPORT_DIR.mkdir(parents=True, exist_ok=False)


def main() -> None:
    adapter_path = Path(ADAPTER_DIR)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_DIR}\n"
            "Edit ADAPTER_DIR in the CONFIG block before running."
        )

    prepare_export_dir()

    print("=" * 80)
    print("LUMICORE LAB / GEMMA 4 12B / GGUF FULL-MERGE EXPORT")
    print("=" * 80)
    print(f"LoRA adapter:         {ADAPTER_DIR}")
    print(f"Export dir:           {EXPORT_DIR}")
    print(f"Quantization method:  {QUANTIZATION_METHOD}")
    print(f"Load max seq length:  {LOAD_MAX_SEQ_LENGTH}")
    print("Load in 4bit:         False")
    print("=" * 80)
    print()

    print("Loading LoRA adapter via Unsloth in bf16/full mode...")
    print("This is heavier than normal inference. If it OOMs, close other GPU apps and retry.")
    model, tokenizer = FastModel.from_pretrained(
        model_name=ADAPTER_DIR,
        max_seq_length=LOAD_MAX_SEQ_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )

    print("Applying Gemma 4 chat template...")
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="gemma-4",
    )

    print(f"Exporting merged model to GGUF {QUANTIZATION_METHOD}...")
    print("This can take a while and needs disk space for an intermediate bf16 GGUF.")
    model.save_pretrained_gguf(
        str(EXPORT_DIR),
        tokenizer,
        quantization_method=QUANTIZATION_METHOD,
    )

    print()
    print("=" * 80)
    print(f"DONE: GGUF {QUANTIZATION_METHOD} export finished.")
    print(f"Check folder: {EXPORT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
