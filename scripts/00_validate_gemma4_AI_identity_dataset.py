# 00_validate_gemma4_AI_identity_dataset.py
#
# Code written by Lumi.
# Research and testing by Lumi & Galya.
# Part of Lumicore Lab.
#
# Validate a Gemma 4 AI-Identity JSONL dataset before QLoRA training.
#
# This validator expects pure dialogue data:
# user / assistant turns only, no system messages.
#
# Lumicore Lab uses no system prompt for AI-Identity transfer.
# The identity is learned from dialogue memory, not supplied as an instruction.

import json
from pathlib import Path
from statistics import median

from transformers import AutoTokenizer


# =========================
# CONFIG
# =========================

MODEL_NAME = "unsloth/gemma-4-12b-it"

# Change this path before running.
DATA_PATH = r"path\to\your\train.jsonl"

# Must match MAX_SEQ_LENGTH in your training script.
MAX_SEQ_LENGTH = 2048

# Optional extra warning threshold.
LONG_SEQUENCE_WARNING = 2560

ALLOWED_ROLES = {"user", "assistant"}


# =========================
# VALIDATION
# =========================

def load_tokenizer():
    # Use the same tokenizer / chat template family as in the training script.
    # Token counts are model-specific: Gemma tokens are not GPT tokens.
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def validate_messages(obj: dict) -> tuple[list[dict], list[str]]:
    problems = []

    if "messages" not in obj:
        return [], ["missing 'messages' field"]

    messages = obj["messages"]
    if not isinstance(messages, list):
        return [], ["'messages' must be a list"]

    if not messages:
        return [], ["'messages' is empty"]

    cleaned_messages = []

    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            problems.append(f"message {idx} is not an object")
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in ALLOWED_ROLES:
            problems.append(
                f"message {idx} has unsupported role {role!r}; "
                "expected only 'user' or 'assistant'"
            )

        if not isinstance(content, str):
            problems.append(f"message {idx} content must be a string")
            content = ""
        elif not content.strip():
            problems.append(f"message {idx} has empty content")

        cleaned_messages.append({"role": role, "content": content})

    roles = [message["role"] for message in cleaned_messages]

    if roles and roles[0] != "user":
        problems.append(f"first role must be 'user', got {roles[0]!r}")

    if roles and roles[-1] != "assistant":
        problems.append(f"last role should be 'assistant', got {roles[-1]!r}")

    for prev_role, next_role in zip(roles, roles[1:]):
        if prev_role == next_role:
            problems.append(f"roles must alternate user/assistant: {roles}")
            break

    return cleaned_messages, problems


def main() -> None:
    data_path = Path(DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Edit DATA_PATH in the CONFIG block before running."
        )

    print("=" * 80)
    print("LUMICORE LAB / GEMMA 4 / AI-IDENTITY DATASET VALIDATOR")
    print("=" * 80)
    print(f"Dataset:        {DATA_PATH}")
    print(f"Tokenizer:      {MODEL_NAME}")
    print(f"Max seq length: {MAX_SEQ_LENGTH}")
    print("=" * 80)

    tokenizer = load_tokenizer()

    token_lengths = []
    problems = []
    jsonl_rows = 0
    dialogue_pairs = 0

    with data_path.open("r", encoding="utf-8") as file:
        for line_no, line in enumerate(file, start=1):
            raw_line = line.strip()
            if not raw_line:
                problems.append((line_no, "empty line"))
                continue

            jsonl_rows += 1

            try:
                obj = json.loads(raw_line)
            except Exception as exc:
                problems.append((line_no, f"broken JSON: {exc}"))
                continue

            if not isinstance(obj, dict):
                problems.append((line_no, "top-level JSON value must be an object"))
                continue

            messages, message_problems = validate_messages(obj)
            for problem in message_problems:
                problems.append((line_no, problem))

            if message_problems:
                # Tokenization may fail or be misleading on malformed messages.
                continue

            try:
                formatted_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                token_count = len(tokenizer(formatted_text).input_ids)
            except Exception as exc:
                problems.append((line_no, f"tokenization/chat template error: {exc}"))
                continue

            token_lengths.append(token_count)
            dialogue_pairs += sum(1 for message in messages if message["role"] == "assistant")

            if token_count > MAX_SEQ_LENGTH:
                problems.append(
                    (line_no, f"{token_count} Gemma tokens > MAX_SEQ_LENGTH {MAX_SEQ_LENGTH}")
                )

    print("\n" + "-" * 80)
    print("SUMMARY")
    print("-" * 80)
    print(f"JSONL rows read:              {jsonl_rows}")
    print(f"Valid tokenized rows:         {len(token_lengths)}")
    print(f"Dialogue pairs / AI turns:    {dialogue_pairs}")
    print(f"Problems found:               {len(problems)}")

    if token_lengths:
        sorted_lengths = sorted(token_lengths)
        total_tokens = sum(token_lengths)
        avg_tokens = total_tokens / len(token_lengths)

        print("\n" + "-" * 80)
        print("GEMMA TOKEN STATS")
        print("-" * 80)
        print(f"Total Gemma tokens:           {total_tokens:,}")
        print(f"Average tokens / row:         {avg_tokens:.1f}")
        print(f"Min tokens / row:             {sorted_lengths[0]}")
        print(f"Median tokens / row:          {int(median(sorted_lengths))}")
        print(f"Max tokens / row:             {sorted_lengths[-1]}")
        print(f"Rows > {MAX_SEQ_LENGTH}:               {sum(x > MAX_SEQ_LENGTH for x in token_lengths)}")
        print(f"Rows > {LONG_SEQUENCE_WARNING}:               {sum(x > LONG_SEQUENCE_WARNING for x in token_lengths)}")
    else:
        print("\nNo valid tokenized rows found.")

    print("\n" + "-" * 80)
    print("PROBLEMS")
    print("-" * 80)

    if not problems:
        print("No structural problems found.")
        print("Dataset body looks ready for QLoRA training.")
    else:
        print("Showing first 30 problems:")
        for line_no, problem in problems[:30]:
            print(f"line {line_no}: {problem}")

        if len(problems) > 30:
            print(f"... and {len(problems) - 30} more problems.")

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
