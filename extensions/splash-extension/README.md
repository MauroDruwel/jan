# Splash Inference Engine

Built-in Jan provider for [Splash](https://github.com/incoai/splash), a
local inference engine for Apple Silicon (M3 or newer, macOS 26.4 or
later) that combines DFlash2 speculative decoding with specialised Metal
kernels for a small set of model families. On the same GGUF, Splash
decodes **2.5-5.4x faster than llama.cpp Metal** on Apple Silicon (see
[BENCHMARKS.md](./BENCHMARKS.md)) — Jan on a Mac, several times faster.

## How it integrates

Same shape as the MLX built-in:

- Registered as a macOS-only built-in extension (`jan.splash`); Windows
  and Linux bundles never include it.
- Jan-managed models live in `splash/models/<id>/model.yml` next to their
  GGUF, so **download (hub/engine import), local GGUF import, delete,
  rename and per-model parameters** (sampler defaults, `ctx_len`) behave
  the same way as llama.cpp/MLX models. The hub downloaded filter also
  recognises Splash models.
- Models a running Splash server reports over `GET /v1/models` are listed
  too, so a Splash you started yourself works with zero Jan downloads.
- Provider settings: base URL (default `http://127.0.0.1:8000/v1`),
  optional API key, request timeout.

## Running Splash

Jan does not spawn the Splash process yet — that needs a native plugin
like `tauri-plugin-mlx`, deliberately left as a follow-up to keep this
change reviewable. Start Splash yourself:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
```

If you downloaded a model through Jan and Splash is not serving it yet,
loading it in Jan fails with the exact `splash serve` command for the
file Jan already downloaded. Unloading in Jan only detaches Jan; the
Splash server keeps running until you stop it. Splash listens on
localhost without authentication by default.
