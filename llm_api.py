"""
Local quantized LLM API using llama-cpp-python (GGUF models).

Core class: LocalLLM
    .tokenize(text)                          → list[int]
    .decode_token(token_id)                  → str
    .next_token_probs(tokens)                → np.ndarray shape (vocab_size,)
    .top_k_probs(tokens, k)                  → list[(token_id, token_str, prob)]
    .word_first_tokens(words)                → dict[token_id → word]
    .allowed_word_probs(tokens, words)       → list[(word, prob, token_id)]

Default model: Qwen2.5-1.5B-Instruct Q4_K_M (~1 GB, good quality on CPU)
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

# ── Default model ─────────────────────────────────────────────────────────────
# Qwen2.5-1.5B-Instruct quantized to Q4_K_M (~1 GB).  Good quality/speed on CPU.
# Swap these two constants to use a different model, e.g.:
#   bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF  /  DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf
DEFAULT_REPO = "bartowski/Qwen2.5-1.5B-Instruct-GGUF"
DEFAULT_FILE = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
MODEL_CACHE_DIR = Path.home() / ".cache" / "llm_models"


def download_model(
    repo_id: str = DEFAULT_REPO,
    filename: str = DEFAULT_FILE,
    cache_dir: Path = MODEL_CACHE_DIR,
) -> str:
    """Download a GGUF model from HuggingFace Hub. Returns the local path."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {filename} from {repo_id} …")
    path = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=str(cache_dir))
    print(f"Cached at: {path}")
    return path


# ── Core API ──────────────────────────────────────────────────────────────────

class LocalLLM:
    """Thin wrapper around llama-cpp-python exposing token-level probabilities."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 2048,
        n_threads: int | None = None,
        verbose: bool = False,
    ) -> None:
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads or os.cpu_count(),
            logits_all=False,  # only compute logits for the last token (faster)
            verbose=verbose,
        )
        self.n_vocab: int = self.llm.n_vocab()

    # ── Tokenizer ──────────────────────────────────────────────────────────────

    def tokenize(self, text: str, add_bos: bool = True) -> list[int]:
        """Encode text to a list of token IDs."""
        return self.llm.tokenize(text.encode(), add_bos=add_bos)

    def decode_token(self, token_id: int) -> str:
        """Decode a single token ID to its string representation."""
        return self.llm.detokenize([token_id]).decode("utf-8", errors="replace")

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Decode a sequence of token IDs back to text."""
        return self.llm.detokenize(token_ids).decode("utf-8", errors="replace")

    # ── Probability API ────────────────────────────────────────────────────────

    def next_token_probs(self, context_tokens: list[int]) -> np.ndarray:
        """
        Run a forward pass and return a softmax probability distribution over
        the full vocabulary for the next token.

        Returns:
            np.ndarray of shape (vocab_size,), dtype float32, values sum to 1.
        """
        self.llm.reset()
        self.llm.eval(context_tokens)
        # llm._ctx.get_logits() returns a C float* pointer to the last token's
        # logits. np.ctypeslib.as_array gives a zero-copy view; .copy() detaches
        # it so it survives the next eval() call.
        ptr = self.llm._ctx.get_logits()
        logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()
        logits -= logits.max()  # numerical stability
        probs = np.exp(logits)
        probs /= probs.sum()
        return probs

    def top_k_probs(
        self, context_tokens: list[int], k: int = 20
    ) -> list[tuple[int, str, float]]:
        """
        Return the top-k most probable next tokens.

        Returns:
            List of (token_id, decoded_str, probability) sorted by prob descending.
        """
        probs = self.next_token_probs(context_tokens)
        top_ids = np.argsort(probs)[-k:][::-1]
        return [
            (int(tid), self.decode_token(int(tid)), float(probs[tid]))
            for tid in top_ids
        ]

    # ── Allow-list helpers ─────────────────────────────────────────────────────

    def word_first_tokens(self, words: list[str]) -> dict[int, str]:
        """
        For each word, find the first token ID produced when tokenizing it.
        Tries both 'word' and ' word' (leading-space variant used mid-sentence).

        Returns:
            {token_id: word} — maps first-token IDs to the word they can start.
            One token_id may map to only one word (first seen wins).
        """
        result: dict[int, str] = {}
        for word in words:
            for variant in (word, " " + word):
                toks = self.tokenize(variant, add_bos=False)
                if toks and toks[0] not in result:
                    result[toks[0]] = word
        return result

    def allowed_word_probs(
        self, context_tokens: list[int], allowed_words: list[str]
    ) -> list[tuple[str, float, int]]:
        """
        Given a context and an allow-list of words, return the probability
        assigned to each word's first token.

        This is the building block for constrained decoding: pick the allowed
        word whose first token has the highest probability.

        Returns:
            List of (word, first_token_prob, first_token_id) sorted by prob desc.
        """
        probs = self.next_token_probs(context_tokens)
        first_token_map = self.word_first_tokens(allowed_words)
        results = [
            (word, float(probs[tid]), tid)
            for tid, word in first_token_map.items()
            if tid < self.n_vocab
        ]
        results.sort(key=lambda x: x[1], reverse=True)
        return results
