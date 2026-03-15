#!/usr/bin/env python3
"""
Token-by-token LLM generation.
Press Enter to generate the next token, Ctrl+C to stop generation.

Usage:
    pip install transformers torch
    python token_step.py [model_name]

Default model: gpt2 (~500MB, CPU-friendly)
Other small options: distilgpt2 (~300MB), gpt2-medium (~1.5GB)
"""

import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEFAULT_MODEL = "gpt2"


def load_model(model_name: str):
    print(f"Loading '{model_name}'... (downloads automatically on first run)")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    print("Ready.\n")
    return tokenizer, model


def generate_step_by_step(tokenizer, model, prompt: str):
    input_ids = tokenizer.encode(prompt, return_tensors="pt")

    print("\n--- Output (press Enter for next token, Ctrl+C to stop) ---")
    print(prompt, end="", flush=True)

    token_count = 0
    with torch.no_grad():
        while True:
            try:
                input()  # wait for Enter keypress
            except (KeyboardInterrupt, EOFError):
                print("\n[stopped]")
                break

            # Forward pass to get next token logits
            outputs = model(input_ids)
            next_token_id = torch.argmax(outputs.logits[:, -1, :], dim=-1)
            next_token_text = tokenizer.decode(
                [next_token_id.item()], skip_special_tokens=False
            )

            token_count += 1
            token_id = next_token_id.item()

            # Show token with its id for visibility
            print(f"{next_token_text}", end="", flush=True)

            # Append to running context
            input_ids = torch.cat(
                [input_ids, next_token_id.unsqueeze(0).unsqueeze(0)], dim=-1
            )

            if token_id == tokenizer.eos_token_id:
                print("\n[end of sequence]")
                break

    print(f"\n\n[{token_count} tokens generated, context length: {input_ids.shape[-1]}]")


def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    tokenizer, model = load_model(model_name)

    while True:
        try:
            prompt = input("Prompt ('quit' to exit): ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break

        generate_step_by_step(tokenizer, model, prompt)
        print()


if __name__ == "__main__":
    main()
