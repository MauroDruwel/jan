# Splash Inference Engine

Built-in macOS-only Jan provider (`jan.splash`) for
[Splash](https://github.com/incoai/splash), an Apple Silicon inference engine
(M3 or newer, macOS 26.4+) that pairs specialized per-model Metal kernels with
always-on DFlash2 speculative decoding.

## Capabilities & Parity

- **Platform:** macOS only (`IS_MACOS`); excluded from Windows and Linux bundles.
- **Model formats:** Manages both GGUF files and MLX safetensors directories in
  `splash/models/<id>/model.yml`.
- **Lifecycle:** Hub downloaded filter, HTTPS download (with optional `mmproj`
  and draft sidecar), local file/folder import (in-place, no weight copy),
  delete (protects external imported paths), display-name and ID rename
  (rewriting managed relative paths).
- **Live discovery:** Probes `GET /v1/models` with a short timeout and merges
  models served by a running Splash instance with Jan-managed entries.
- **Settings:** `base_url` (default `http://127.0.0.1:8000/v1`), optional
  `api_key`, fallback `ctx_len` (default `32768`), idle `timeout` (default `600s`),
  and `auto_unload`.
- **Parameters:** Maps Jan's `repeat_penalty` to Splash's `repetition_penalty`,
  forwards `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`,
  `frequency_penalty`, `json_schema` / `response_format`, `tools`, `tool_choice`,
  and `reasoning_effort`, and clamps ranges to Splash's documented API contract.
- **Streaming & tool calls:** Full SSE streaming with CRLF/LF buffering,
  idle-timeout reset per chunk, trailing-line flush, reasoning extraction,
  token usage reporting (`includeUsage: true`), and tool-call deltas.
- **Benchmarks:** See [BENCHMARKS.md](./BENCHMARKS.md) for Splash vs
  `llama.cpp` and MLX comparisons and reproducible Jan benchmark instructions.

## Running Splash

Jan does not spawn Splash yet (no Rust spawn plugin is included in this PR to
keep the change compact). Install and start Splash manually:

```bash
brew install incoai/tap/splash

# Hugging Face model (GGUF or MLX checkpoint)
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M

# Local file or directory managed/imported by Jan
splash serve --model local/<model-id> --model-dir /path/to/model --port 8000
```

Add `--api-key "$SPLASH_API_KEY"` only if you also set **API Key** in Jan's
Splash provider settings. Unloading in Jan detaches the session without
stopping the external Splash process.
