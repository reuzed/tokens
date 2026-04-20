"""
Modal deployment for the constrained LLM API.

Deploy:   uv run modal deploy modal_app.py
Dev:      uv run modal serve modal_app.py
Run once: uv run modal run modal_app.py

Endpoints (after deploy):
  POST /generate_constrained
    body: {"prompt": "...", "banned_chars": "aeiou", "max_tokens": 150, "temperature": 0.8}
    returns: {"output": "...", "prompt": "...", "banned_chars": "..."}

  POST /generate
    body: {"prompt": "...", "allowed_words": ["word1", "word2", ...]}
    returns: {"allowed": [...], "top_k": [...]}

  POST /tokenize
    body: {"text": "..."}
    returns: {"token_ids": [...], "decoded": [...]}
"""

import modal

# ── ChatML helpers ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = "You are a helpful assistant."


def format_chatml(user_message: str, system: str = SYSTEM_PROMPT) -> str:
    """Wrap a user message in Qwen/ChatML format.

    The trailing '<|im_start|>assistant\\n' primes the model to respond as the
    assistant rather than continuing the user turn or producing exam-style text.
    """
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user_message}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


MODEL_REPO = "bartowski/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_FILE = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
MODEL_PATH = f"/model/{MODEL_FILE}"
MASK_DIR = "/masks"
PREBUILT_BANNED = ["a", "e", "i", "o", "u"]  # baked into the image at build time


def _build_masks_fn():
    """Run during image build to pre-compute vocab masks for common banned chars."""
    import os
    import pathlib
    import numpy as np
    from llama_cpp import Llama

    mask_dir = pathlib.Path(MASK_DIR)
    mask_dir.mkdir(exist_ok=True)

    print("Loading model for mask pre-computation …")
    llm = Llama(model_path=MODEL_PATH, n_ctx=1, n_threads=os.cpu_count(), logits_all=False, verbose=False)
    n_vocab = llm.n_vocab()
    print(f"Vocab size: {n_vocab:,}")

    for banned in PREBUILT_BANNED:
        out = mask_dir / f"mask_{banned}.npy"
        mask = np.ones(n_vocab, dtype=bool)
        for i in range(n_vocab):
            tok = llm.detokenize([i]).decode("utf-8", errors="replace").lower()
            if any(c in tok for c in banned):
                mask[i] = False
        np.save(out, mask)
        print(f"  {banned!r}: {int(mask.sum())}/{n_vocab} allowed — saved to {out}")

    print("Done.")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("llama-cpp-python", "numpy", "huggingface-hub", "fastapi[standard]")
    .run_commands(
        f"python -c \"from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='{MODEL_REPO}', filename='{MODEL_FILE}', local_dir='/model')\""
    )
    .run_function(_build_masks_fn)
)

app = modal.App("constrained-llm", image=image)


@app.cls(
    cpu=4,
    memory=3072,  # 3 GB — model is ~1 GB, leave headroom
    scaledown_window=300,  # keep warm for 5 min after last request
    timeout=600,  # 10 min ceiling; incremental eval should never approach this
)
class LLM:
    @modal.enter()
    def load(self):
        import os
        import ctypes
        import numpy as np
        from llama_cpp import Llama

        self.np = np
        self.ctypes = ctypes

        print(f"Loading model from {MODEL_PATH} …")
        self.llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=2048,
            n_threads=os.cpu_count(),
            logits_all=False,
            verbose=False,
        )
        self.n_vocab = self.llm.n_vocab()
        print(f"Model loaded. Vocab size: {self.n_vocab:,}")

        # Cache of precomputed banned-char masks: banned_str -> np.ndarray
        self._masks: dict[str, object] = {}

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _next_token_probs(self, tokens: list[int]):
        np = self.np
        self.llm.reset()
        self.llm.eval(tokens)
        ptr = self.llm._ctx.get_logits()
        logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()
        logits -= logits.max()
        probs = self.np.exp(logits)
        probs /= probs.sum()
        return probs

    def _decode_token(self, token_id: int) -> str:
        return self.llm.detokenize([token_id]).decode("utf-8", errors="replace")

    def _word_first_tokens(self, words: list[str]) -> dict[int, str]:
        result: dict[int, str] = {}
        for word in words:
            for variant in (word, " " + word):
                toks = self.llm.tokenize(variant.encode(), add_bos=False)
                if toks and toks[0] not in result:
                    result[toks[0]] = word
        return result

    def _get_mask(self, banned: str):
        """
        Return a boolean vocab mask for the given banned chars.
        Checks baked image files first (instant), then builds on demand.
        Results are cached in memory for the container's lifetime.
        """
        if banned in self._masks:
            return self._masks[banned]

        import pathlib
        np = self.np

        # Single-char bans may have been pre-built into the image
        if len(banned) == 1:
            baked = pathlib.Path(MASK_DIR) / f"mask_{banned}.npy"
            if baked.exists():
                mask = np.load(baked)
                print(f"Loaded pre-built mask for banned={banned!r}: {int(mask.sum())}/{self.n_vocab} allowed")
                self._masks[banned] = mask
                return mask

        # Multi-char ban: combine single-char masks if all are available, else build fresh
        parts = []
        for c in banned:
            p = pathlib.Path(MASK_DIR) / f"mask_{c}.npy"
            if p.exists():
                parts.append(np.load(p))
        if len(parts) == len(banned):
            # A token is allowed only if it passes every single-char mask
            mask = parts[0].copy()
            for p in parts[1:]:
                mask &= p
            print(f"Combined pre-built masks for banned={banned!r}: {int(mask.sum())}/{self.n_vocab} allowed")
        else:
            print(f"Building token mask for banned={banned!r} …")
            mask = np.ones(self.n_vocab, dtype=bool)
            for i in range(self.n_vocab):
                tok = self.llm.detokenize([i]).decode("utf-8", errors="replace").lower()
                if any(c in tok for c in banned):
                    mask[i] = False
            print(f"  {int(mask.sum())}/{self.n_vocab} tokens allowed")

        self._masks[banned] = mask
        return mask

    def _sample(self, probs, temperature: float) -> int:
        np = self.np
        if temperature <= 0:
            return int(np.argmax(probs))
        if temperature != 1.0:
            logits = np.log(np.clip(probs, 1e-10, None)) / temperature
            logits -= logits.max()
            probs = np.exp(logits)
        probs = probs / probs.sum()
        return int(np.random.choice(len(probs), p=probs))

    # ── Generation implementation ─────────────────────────────────────────────

    def _read_probs(self):
        """Read logits from the current KV-cache state and return a softmax probability array."""
        np = self.np
        ptr = self.llm._ctx.get_logits()
        logits = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return probs

    def _generate(self, prompt: str, banned_chars: str, max_tokens: int, temperature: float, use_chatml: bool = True) -> dict:
        """Core generation logic — plain method, callable from both web endpoints and @modal.method()."""
        banned = "".join(sorted(set(c for c in banned_chars.lower() if c.isalpha())))
        mask = self._get_mask(banned)
        formatted = format_chatml(prompt) if use_chatml else prompt

        # Eval the full prompt ONCE, then extend one token at a time (O(n), not O(n²))
        prompt_tokens = self.llm.tokenize(formatted.encode())
        self.llm.reset()
        self.llm.eval(prompt_tokens)

        parts: list[str] = []
        eos_id = self.llm.token_eos()
        for _ in range(max_tokens):
            probs = self._read_probs()
            probs[~mask] = 0.0
            total = float(probs.sum())
            if total == 0:
                break
            probs /= total
            next_id = self._sample(probs, temperature)
            parts.append(self._decode_token(next_id))
            if next_id == eos_id:
                break
            self.llm.eval([next_id])

        return {"output": "".join(parts), "prompt": prompt, "banned_chars": banned}

    # ── Modal method (for local entrypoint / .remote() calls) ─────────────────

    @modal.method()
    def run_constrained(self, prompt: str, banned_chars: str, max_tokens: int, temperature: float, use_chatml: bool = True) -> dict:
        return self._generate(prompt, banned_chars, max_tokens, temperature, use_chatml)

    # ── Web endpoints ─────────────────────────────────────────────────────────

    @modal.fastapi_endpoint(method="POST")
    def generate_constrained(self, body: dict) -> dict:
        """
        Constrained generation: ban tokens containing any of the specified characters.

        Body:
          prompt       (str)   — user message (wrapped in ChatML by default)
          banned_chars (str)   — letters to ban, e.g. "aeiou"  [default: "e"]
          max_tokens   (int)   — max tokens to generate          [default: 150]
          temperature  (float) — sampling temperature            [default: 0.8]
          use_chatml   (bool)  — wrap prompt in ChatML format    [default: true]

        Returns:
          {"output": "...", "prompt": "...", "banned_chars": "..."}
        """
        return self._generate(
            prompt=body.get("prompt", ""),
            banned_chars=body.get("banned_chars", "e"),
            max_tokens=int(body.get("max_tokens", 150)),
            temperature=float(body.get("temperature", 0.8)),
            use_chatml=bool(body.get("use_chatml", True)),
        )

    @modal.fastapi_endpoint(method="POST")
    def generate(self, body: dict) -> dict:
        """
        Given a prompt and an allow-list of words, return:
          - allowed word probabilities (for constrained decoding)
          - top-20 unconstrained next tokens

        Body:
          prompt        (str)  — user message
          allowed_words (list) — words to score
          use_chatml    (bool) — wrap prompt in ChatML format [default: true]
        """
        prompt: str = body["prompt"]
        allowed_words: list[str] = body.get("allowed_words", [])
        use_chatml: bool = bool(body.get("use_chatml", True))
        formatted = format_chatml(prompt) if use_chatml else prompt

        tokens = self.llm.tokenize(formatted.encode())
        probs = self._next_token_probs(tokens)

        # Allowed-word probabilities
        first_token_map = self._word_first_tokens(allowed_words)
        allowed_results = sorted(
            [
                {"word": word, "prob": float(probs[tid]), "token_id": tid}
                for tid, word in first_token_map.items()
                if tid < self.n_vocab
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        # Top-20 unconstrained
        import numpy as np
        top_ids = np.argsort(probs)[-20:][::-1]
        top_k = [
            {"token_id": int(tid), "text": self._decode_token(int(tid)), "prob": float(probs[tid])}
            for tid in top_ids
        ]

        return {"allowed": allowed_results, "top_k": top_k}

    @modal.fastapi_endpoint(method="POST")
    def tokenize(self, body: dict) -> dict:
        """Tokenize text and return token IDs with their decoded strings."""
        text: str = body["text"]
        token_ids = self.llm.tokenize(text.encode())
        return {
            "token_ids": token_ids,
            "decoded": [self._decode_token(tid) for tid in token_ids],
        }


# ── Local test (modal run modal_app.py) ──────────────────────────────────────

@app.local_entrypoint()
def main():
    llm = LLM()
    result = llm.run_constrained.remote(
        prompt="Write a short poem about autumn.",
        banned_chars="e",
        max_tokens=40,
        temperature=0.8,
        use_chatml=True,
    )
    print(f"Prompt:       {result['prompt']}")
    print(f"Banned chars: {result['banned_chars']!r}")
    print(f"Output:       {result['output']}")
