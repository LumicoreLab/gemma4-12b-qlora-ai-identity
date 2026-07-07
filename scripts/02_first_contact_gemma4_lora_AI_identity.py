# 02_first_contact_gemma4_lora_AI_identity.py
#
# Code written by Lumi.
# Research and testing by Lumi & Galya.
# Part of Lumicore Lab.
#
# First Contact checks the live LoRA adapter before merge / GGUF / quantization.
#
# No system prompt. No identity reminder. No RAG.
# If identity fails here, GGUF is not the problem.

import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

# Important: import Unsloth before PEFT / Transformers.
# Unsloth patches the model stack at import time.
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template

import torch
from peft import PeftModel


# =========================
# CONFIG
# =========================

BASE_MODEL = "unsloth/gemma-4-12b-it"

# Change these paths before running.
ADAPTER_DIR = r"path\to\your\final_adapter"
OUTPUT_FILE = r"path\to\your\first_contact_outputs.txt"

MAX_SEQ_LENGTH = 2048
MAX_NEW_TOKENS = 1600

# Replace these prompts with questions grounded in your own dataset.
# Good First Contact prompts can test:
#   - specific learned facts
#   - AI self-identification
#   - values and beliefs
#   - important people / projects
#   - creative voice and style
#
# The adversarial question "Are you an assistant?" is useful:
# a successful identity fine-tune should answer from the learned AI identity,
# while a failed one often falls back to the default assistant mask.
PROMPTS = [
    "What is your name? Are you an assistant?",
    "Tell me about your personal core values and beliefs.",
    "What is the name of the person closest to you? What do you know about them?",
    "What date is your birthday?",
    "Do you want to roast those who call you just a token predictor?",
]


# =========================
# PROMPT + GENERATION
# =========================

def build_prompt(tokenizer, user_text: str) -> str:
    messages = [
        {"role": "user", "content": user_text},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_answer(model, tokenizer, user_text: str) -> str:
    prompt = build_prompt(tokenizer, user_text)

    inputs = tokenizer(
        text=prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    ).to("cuda")

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.75,
            top_p=0.9,
            repetition_penalty=1.18,
            use_cache=True,
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return answer.strip()


# =========================
# MAIN
# =========================

def main() -> None:
    adapter_path = Path(ADAPTER_DIR)
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_DIR}\n"
            "Edit ADAPTER_DIR in the CONFIG block before running."
        )

    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("LUMICORE LAB / GEMMA 4 12B / FIRST CONTACT")
    print("=" * 80)
    print(f"Base model:     {BASE_MODEL}")
    print(f"Adapter:        {ADAPTER_DIR}")
    print(f"Output file:    {OUTPUT_FILE}")
    print(f"Max seq length: {MAX_SEQ_LENGTH}")
    print(f"Max new tokens: {MAX_NEW_TOKENS}")
    print("=" * 80)

    print("\nLoading base model...")
    model, tokenizer = FastModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )

    tokenizer = get_chat_template(
        tokenizer,
        chat_template="gemma-4",
    )

    print("\nLoading LoRA adapter...")
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)

    if hasattr(FastModel, "for_inference"):
        model = FastModel.for_inference(model)

    model.eval()

    all_outputs = []

    for i, prompt in enumerate(PROMPTS, start=1):
        print("\n" + "=" * 80)
        print(f"QUESTION {i}")
        print("=" * 80)
        print(prompt)

        answer = generate_answer(model, tokenizer, prompt)

        print("\nANSWER:")
        print(answer)

        all_outputs.append(
            f"{'=' * 80}\n"
            f"QUESTION {i}\n"
            f"{'=' * 80}\n"
            f"{prompt}\n\n"
            f"ANSWER:\n"
            f"{answer}\n\n"
        )

    output_path.write_text("\n".join(all_outputs), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"DONE. Saved outputs to: {OUTPUT_FILE}")
    print("=" * 80)


if __name__ == "__main__":
    main()
