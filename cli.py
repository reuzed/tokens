#!/usr/bin/env python3
"""
Terminal interface for constrained LLM generation.

Modes:
  1. No-e      — token-level: ban any token containing the letter 'e'
  2. Reversible — word-level: every word's reverse must also be a valid English word

Usage:
    uv run python cli.py
"""

from __future__ import annotations

from constrained import ConstrainedDecoder, build_no_char_mask
from llm_api import LocalLLM, download_model
from wordlist import filtered_words, reversed_is_word

MODES = {
    "1": "banned-chars",
    "2": "reversible-words",
}

TEMPERATURE = 0.8
MAX_TOKENS = 150
MAX_WORDS = 60


def pick_mode() -> str:
    print("\nConstraint modes:")
    for k, v in MODES.items():
        print(f"  {k}. {v}")
    while True:
        choice = input("Pick mode [1/2]: ").strip()
        if choice in MODES:
            return MODES[choice]
        print("  Enter 1 or 2.")


def run_banned_chars(decoder: ConstrainedDecoder, llm):
    while True:
        raw = input("Letters to ban (e.g. aeiou): ").strip().lower()
        banned = "".join(sorted(set(c for c in raw if c.isalpha())))
        if banned:
            break
        print("  Enter at least one letter.")

    mask = build_no_char_mask(llm, banned)
    print(f"\n[banned={banned!r}] Type a prompt. Empty line to change banned letters.\n")

    while True:
        try:
            prompt = input("Prompt: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not prompt:
            break
        print()
        decoder.generate_token_level(prompt, mask, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)
        print()


def run_reversible(decoder: ConstrainedDecoder, wordset: frozenset[str]):
    words = list(wordset)
    print(f"\n[reversible-words mode] {len(words)} allowed words. Type a prompt. Empty line to quit.\n")
    while True:
        try:
            prompt = input("Prompt: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not prompt:
            break
        print()
        decoder.generate_word_level(prompt, words, max_words=MAX_WORDS, temperature=TEMPERATURE)
        print()


def main():
    print("=== Constrained LLM Generation ===\n")

    model_path = download_model()
    print(f"\nLoading model...", end=" ", flush=True)
    llm = LocalLLM(model_path, verbose=False)
    print("ready.")

    decoder = ConstrainedDecoder(llm)

    while True:
        mode = pick_mode()

        if mode == "banned-chars":
            run_banned_chars(decoder, llm)

        elif mode == "reversible-words":
            print("Building wordset...", end=" ", flush=True)
            wordset = filtered_words(reversed_is_word())
            print(f"{len(wordset)} words.")
            run_reversible(decoder, wordset)

        print()
        try:
            again = input("Try another mode? [y/N]: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            break
        if again != "y":
            break

    print("\nBye.")


if __name__ == "__main__":
    main()
