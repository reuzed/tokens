#!/usr/bin/env python3
"""
Token-by-token local LLM generation.

Each Enter keypress generates the next greedy token and shows the top-5
probability candidates, so you can see what the model was considering.

Usage:
    uv run token_step.py                  # auto-downloads Qwen2.5-1.5B (~1 GB)
    uv run token_step.py /path/to/model.gguf
"""

import sys
import numpy as np
from llm_api import LocalLLM, download_model, DEFAULT_REPO, DEFAULT_FILE

SYSTEM_PROMPT = "You are a helpful assistant."


def format_chatml(user_message: str, system: str = SYSTEM_PROMPT) -> str:
    """Wrap a user message in Qwen/ChatML format."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_message}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def main() -> None:
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        print(f"No model path given.")
        print(f"Downloading {DEFAULT_FILE} from {DEFAULT_REPO} (~1 GB) …\n")
        model_path = download_model()

    print(f"Loading: {model_path}")
    llm = LocalLLM(model_path)
    print(f"Ready  — vocab size: {llm.n_vocab:,}\n")

    while True:
        try:
            prompt = input("Prompt ('quit' to exit): ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not prompt or prompt.lower() in ("quit", "exit", "q"):
            break

        formatted = format_chatml(prompt)
        tokens: list[int] = llm.tokenize(formatted)
        print(f"\n── Generating ({len(tokens)} prompt tokens) ──────────────")
        # Show just the user's message, not the ChatML scaffolding
        print(f"{prompt}", end="", flush=True)

        token_count = 0
        try:
            while True:
                input()  # wait for Enter

                top = llm.top_k_probs(tokens, k=5)
                best_id, best_str, best_prob = top[0]

                # Append best token ID and continue
                tokens.append(best_id)
                token_count += 1

                # Print the new token inline, then show candidates below
                print(best_str, end="", flush=True)
                candidates = "   ".join(
                    f"{s!r} {p:.1%}" for _, s, p in top
                )
                print(f"\n  ↳ [{candidates}]")
                # Reprint accumulated text so user sees full context
                print(llm.decode_tokens(tokens), end="", flush=True)

        except (KeyboardInterrupt, EOFError):
            print("\n[stopped]")

        print(f"\n\n[{token_count} tokens generated, context: {len(tokens)} tokens]\n")


if __name__ == "__main__":
    main()
