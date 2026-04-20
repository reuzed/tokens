"""
Constrained generation using LocalLLM.

Two modes:
  token_level  — mask out disallowed tokens each step (e.g. no-e)
  word_level   — pick from an allowlist word-by-word using first-token prob
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from llm_api import LocalLLM

_CACHE_DIR = Path(__file__).parent / ".cache"


# ---------------------------------------------------------------------------
# Token mask (for character-level constraints like "no e")
# ---------------------------------------------------------------------------

def _mask_cache_path(model_path: str, banned_char: str) -> Path:
    key = hashlib.md5(f"{model_path}:{banned_char}".encode()).hexdigest()[:12]
    return _CACHE_DIR / f"token_mask_{key}.npy"


def build_no_char_mask(llm: LocalLLM, banned_char: str) -> np.ndarray:
    """
    Boolean array of shape (vocab_size,): True = token allowed.
    Cached to disk so subsequent loads are instant.
    """
    banned = banned_char.lower()
    cache_path = _mask_cache_path(llm.llm.model_path, banned)

    if cache_path.exists():
        mask = np.load(cache_path)
        n = mask.sum()
        print(f"Loaded token mask from cache: {n}/{llm.n_vocab} tokens allowed ({100*n/llm.n_vocab:.1f}%)")
        return mask

    print(f"Building token mask for banned={banned!r} (vocab={llm.n_vocab})...", end=" ", flush=True)
    mask = np.ones(llm.n_vocab, dtype=bool)
    for i in range(llm.n_vocab):
        tok = llm.decode_token(i).lower()
        if any(c in tok for c in banned):
            mask[i] = False

    _CACHE_DIR.mkdir(exist_ok=True)
    np.save(cache_path, mask)
    n = mask.sum()
    print(f"{n}/{llm.n_vocab} allowed ({100*n/llm.n_vocab:.1f}%) — cached.")
    return mask


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def _sample(probs: np.ndarray, temperature: float) -> int:
    """Sample or argmax from a probability array."""
    if temperature <= 0:
        return int(np.argmax(probs))
    if temperature != 1.0:
        logits = np.log(np.clip(probs, 1e-10, None)) / temperature
        logits -= logits.max()
        probs = np.exp(logits)
    probs = probs / probs.sum()
    return int(np.random.choice(len(probs), p=probs))


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class ConstrainedDecoder:
    def __init__(self, llm: LocalLLM):
        self.llm = llm

    def generate_token_level(
        self,
        prompt: str,
        token_mask: np.ndarray,
        max_tokens: int = 150,
        temperature: float = 0.8,
        stream: bool = True,
    ) -> str:
        """Token-by-token generation with a precomputed vocab mask. Returns generated text."""
        tokens = self.llm.tokenize(prompt)
        if stream:
            print(prompt, end="", flush=True)

        parts: list[str] = []
        for _ in range(max_tokens):
            probs = self.llm.next_token_probs(tokens)
            probs[~token_mask] = 0.0
            total = probs.sum()
            if total == 0:
                if stream:
                    print("\n[no valid tokens]")
                break
            probs /= total

            next_id = _sample(probs, temperature)
            tok_str = self.llm.decode_token(next_id)
            parts.append(tok_str)
            if stream:
                print(tok_str, end="", flush=True)
            tokens.append(next_id)

            if next_id == self.llm.llm.token_eos():
                if stream:
                    print(" [eos]")
                break

        if stream:
            print()
        return "".join(parts)

    def generate_word_level(
        self,
        prompt: str,
        allowed_words: list[str],
        max_words: int = 60,
        temperature: float = 0.8,
        eos_sensitivity: float = 0.5,
    ) -> None:
        """
        Word-by-word generation from an allowlist.
        Scores each word by its first token's probability, then forces the
        full token sequence of the chosen word into context.

        eos_sensitivity: stop if p(EOS) > p(best_word) * eos_sensitivity.
            0.0 = never stop early, 1.0 = stop as soon as EOS beats best word.
        """
        tokens = self.llm.tokenize(prompt)
        eos_id = self.llm.llm.token_eos()
        # Newline token — a natural soft stop in text-completion models
        newline_ids = set(self.llm.tokenize("\n", add_bos=False))

        print("Precomputing word→token map...", end=" ", flush=True)
        first_token_map = self.llm.word_first_tokens(allowed_words)
        print(f"{len(first_token_map)} unique first-tokens for {len(allowed_words)} words.")

        print(prompt, end="", flush=True)

        recent: list[str] = []  # last few words, for repetition detection

        for _ in range(max_words):
            probs = self.llm.next_token_probs(tokens)

            scored = [
                (word, float(probs[tid]))
                for tid, word in first_token_map.items()
                if tid < self.llm.n_vocab
            ]
            if not scored:
                print("\n[no valid words]")
                break

            scored.sort(key=lambda x: x[1], reverse=True)
            word_mass = sum(p for _, p in scored)

            # Stop if EOS or newline has more probability mass than all allowed words combined
            p_stop = float(probs[eos_id]) if eos_id < self.llm.n_vocab else 0.0
            p_stop += sum(float(probs[nid]) for nid in newline_ids if nid < self.llm.n_vocab)
            if p_stop > word_mass * eos_sensitivity:
                print(" [stop]")
                break

            word_probs = np.array([p for _, p in scored])
            chosen_word = scored[_sample(word_probs, temperature)][0]

            # Repetition check: stop if a sequence of up to 4 words has repeated twice
            recent.append(chosen_word)
            n = len(recent)
            loop_detected = any(
                n >= 2 * k and recent[-2*k:-k] == recent[-k:]
                for k in range(1, 5)
            )
            if loop_detected:
                print(" [loop detected]")
                break

            # Force all tokens of the chosen word into context
            word_tokens = self.llm.tokenize(" " + chosen_word, add_bos=False)
            tokens.extend(word_tokens)
            print(" " + chosen_word, end="", flush=True)

        print()
