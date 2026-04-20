# Constrained LLM API

A self-hosted, token-probability API backed by **Qwen2.5-1.5B-Instruct** (quantized, CPU-only) running on [Modal](https://modal.com). All endpoints accept and return JSON.

---

## Base URL

After deploying with `modal deploy modal_app.py`, Modal prints three endpoint URLs — one per method. They follow the pattern:

```
https://<your-modal-username>--constrained-llm-llm-<method-name>.modal.run
```

Replace `<your-modal-username>` with your Modal workspace name. The three URLs will look like:

```
https://alice--constrained-llm-llm-generate-constrained.modal.run
https://alice--constrained-llm-llm-generate.modal.run
https://alice--constrained-llm-llm-tokenize.modal.run
```

> **Cold-start note:** The container scales to zero after 5 minutes of inactivity. The first request after that will take ~30–60 seconds while the model loads. Subsequent requests within the warm window are fast (~2–5 s per generation).

---

## Endpoints

### `POST /generate_constrained`

Generate text with a character ban-list. Any token whose text contains one of the banned characters is masked to zero probability before sampling, so the output is guaranteed to never contain those characters.

**Request body**

| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | string | required | The user's message |
| `banned_chars` | string | `"e"` | Letters to ban, e.g. `"aeiou"` bans all vowels |
| `max_tokens` | integer | `150` | Maximum tokens to generate |
| `temperature` | float | `0.8` | Sampling temperature. `0` = greedy (deterministic) |
| `use_chatml` | boolean | `true` | Wrap prompt in ChatML format so the model responds as an assistant rather than continuing the text |

**Response**

```json
{
  "output": "Autumn thoughts of gold and dying light...",
  "prompt": "Write a short poem about autumn.",
  "banned_chars": "e"
}
```

| Field | Description |
|---|---|
| `output` | The generated text (will not contain any banned characters) |
| `prompt` | Echo of your original prompt |
| `banned_chars` | Normalised sorted string of banned letters actually applied |

**Example — fetch**

```js
const response = await fetch(
  "https://alice--constrained-llm-llm-generate-constrained.modal.run",
  {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: "Write a short poem about autumn.",
      banned_chars: "e",
      max_tokens: 100,
      temperature: 0.8,
    }),
  }
);
const data = await response.json();
console.log(data.output);
```

**Example — curl**

```bash
curl -X POST \
  https://alice--constrained-llm-llm-generate-constrained.modal.run \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a short poem about autumn.", "banned_chars": "e", "max_tokens": 100}'
```

---

### `POST /generate`

Given a prompt, return the probability the model assigns to each word from an allow-list, plus the top-20 unconstrained next tokens. Use this to implement your own constrained decoding — pick the allowed word with the highest probability.

**Request body**

| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | string | required | The user's message |
| `allowed_words` | string[] | `[]` | Words to score against the next-token distribution |
| `use_chatml` | boolean | `true` | Wrap prompt in ChatML format |

**Response**

```json
{
  "allowed": [
    { "word": "autumn",  "prob": 0.142, "token_id": 18234 },
    { "word": "winter",  "prob": 0.089, "token_id": 14501 },
    { "word": "spring",  "prob": 0.031, "token_id": 9823  }
  ],
  "top_k": [
    { "token_id": 18234, "text": "autumn",  "prob": 0.142 },
    { "token_id": 220,   "text": " the",    "prob": 0.121 },
    ...
  ]
}
```

| Field | Description |
|---|---|
| `allowed` | Your word list scored against the next-token distribution, sorted by probability descending |
| `allowed[].word` | The word from your list |
| `allowed[].prob` | Probability assigned to the word's first token |
| `allowed[].token_id` | Token ID of the word's first token |
| `top_k` | Top-20 unconstrained next tokens from the full vocabulary |

> **How `prob` is computed:** The model predicts a distribution over ~152 000 tokens. For each word in `allowed_words`, the API finds the first token produced when tokenising that word (trying both `"word"` and `" word"` to handle mid-sentence spaces) and reports its raw probability. Pick the word with the highest `prob` for greedy constrained decoding.

**Example — fetch**

```js
const response = await fetch(
  "https://alice--constrained-llm-llm-generate.modal.run",
  {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: "The best season of the year is",
      allowed_words: ["autumn", "winter", "spring", "summer"],
    }),
  }
);
const { allowed } = await response.json();
const best = allowed[0].word; // e.g. "autumn"
```

---

### `POST /tokenize`

Tokenize a string and return the token IDs alongside their decoded text. Useful for understanding how the model splits words, debugging prompts, or computing token counts before making a generation request.

**Request body**

| Field | Type | Description |
|---|---|---|
| `text` | string | The text to tokenize |

**Response**

```json
{
  "token_ids": [2082, 220, 18234, 374, 264, 3461],
  "decoded": ["The", " ", "autumn", " is", " a", " season"]
}
```

| Field | Description |
|---|---|
| `token_ids` | List of integer token IDs |
| `decoded` | Each token ID decoded back to its string — note tokens often include a leading space |

**Example — fetch**

```js
const response = await fetch(
  "https://alice--constrained-llm-llm-tokenize.modal.run",
  {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: "The autumn is a season" }),
  }
);
const { token_ids, decoded } = await response.json();
console.log(`${token_ids.length} tokens`);
```

---

## Error handling

The API returns standard HTTP status codes. On error the response body is a FastAPI validation error object:

```json
{ "detail": "..." }
```

| Status | Meaning |
|---|---|
| `200` | Success |
| `422` | Request body failed validation (missing required field, wrong type) |
| `500` | Server-side error (check Modal logs with `modal logs constrained-llm`) |

A robust fetch wrapper:

```js
async function callLLM(endpoint, body) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(`LLM API error ${res.status}: ${err.detail}`);
  }
  return res.json();
}
```

---

## ChatML format

All endpoints default to `use_chatml: true`. This wraps your prompt in the format Qwen2.5-Instruct was fine-tuned on:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
{your prompt}<|im_end|>
<|im_start|>assistant
```

Without this, the model treats your input as raw text to continue rather than a chat message to respond to — leading to incoherent completions or output in Chinese (the model's training language).

Set `use_chatml: false` only if you are intentionally doing raw text continuation.

---

## Getting your endpoint URLs

After `modal deploy modal_app.py`, run:

```bash
modal app list
```

or check the [Modal dashboard](https://modal.com/apps). Each `@modal.fastapi_endpoint` method gets its own URL, printed during deployment.

---

## Copying this file to your clipboard from the terminal

**macOS**

```bash
pbcopy < API.md
```

Then paste with `Cmd+V` anywhere.

**Linux (X11)**

```bash
xclip -selection clipboard < API.md
# or
xsel --clipboard --input < API.md
```

**Linux (Wayland)**

```bash
wl-copy < API.md
```

**Print to terminal and pipe** (if you just want to read it):

```bash
cat API.md
```

**Copy the file itself** (e.g. to send to another agent via a path):

```bash
cp API.md /path/to/destination/API.md
```
