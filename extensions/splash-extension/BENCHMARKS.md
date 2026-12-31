# Splash vs llama.cpp vs MLX Benchmarks

Vendor-published, independent/community, and Jan-measured figures are separated
explicitly below. **No Jan-side numbers are recorded yet** because this branch
was developed on Linux (`devserver`); run
[`benchmarks/benchmark.mjs`](./benchmarks/benchmark.mjs) on an Apple Silicon Mac
(M3+, macOS 26.4+) to add reproducible Jan measurements.

## 1. Splash vs llama.cpp (Vendor-Published, Same GGUF Weights)

Source: `incoai/splash` (`docs/performance.md`, Unsloth `UD-Q4_K_M` GGUFs,
greedy sampling, SPEED-Bench coding prompts over HTTP).

| Model | Engine | M5 Pro (20-core GPU) | M3 Max (40-core GPU) |
| --- | --- | ---: | ---: |
| Qwen3.8-27B | llama.cpp (Metal) | 16 tok/s | 17 tok/s |
| Qwen3.8-27B | llama.cpp (Metal + MTP) | 27 tok/s | 20 tok/s |
| Qwen3.8-27B | **Splash (DFlash2)** | **74 tok/s** | **92 tok/s** |
| Qwen3.6-35B-A3B | llama.cpp (Metal) | 69 tok/s | 66 tok/s |
| Qwen3.6-35B-A3B | **Splash (DFlash2)** | **175 tok/s** | **209 tok/s** |

- Decode speedup vs `llama.cpp`: **2.5x–3.2x** (35B-A3B) and **4.5x–5.3x** (27B).
- 2,048-token prefill (M5 Pro): **559 vs 374 tok/s** (27B) and **3,662 vs 1,968 tok/s** (35B-A3B).
- Next-token agreement vs `llama.cpp`: **99.30–99.45%** (27B) and **97.83–98.14%** (35B-A3B).

## 2. Splash vs MLX (Vendor & Community Context)

Sources: `incoai/splash` launch benchmarks (https://inco.ai) and community
replications comparing Splash against `mlx-lm` / oMLX on Apple Silicon M-series
Pro/Max hardware.

| Metric | Workload / Notes | Splash vs MLX |
| --- | --- | --- |
| Single-stream decode | Short-to-medium Qwen coding prompts | ~**1.6x–2.4x** faster than standard sequential `mlx-lm` (due to bundled DFlash2 speculative drafting + shape-specific Metal kernels) |
| Splash 1.0 launch (M5 Pro 16-core, 48 GB) | Qwen3.6-35B-A3B, short prompt | **210 tok/s** (1.7x vs next-fastest engine in vendor suite) |
| Splash 1.0 launch (M5 Pro 16-core, 48 GB) | Qwen3.8-27B, short prompt | **74 tok/s** (2.0x vs next-fastest engine in vendor suite) |
| Cached TTFT (32K replay) | Qwen3.6-35B-A3B / Qwen3.8-27B | **123 ms** (6.6x) / **282 ms** (7.3x) |
| Aggregate decode (4 concurrent) | Qwen3.6-35B-A3B / Qwen3.8-27B | **357 tok/s** (2.0x) / **170 tok/s** (3.9x) |

> **Note:** Exact MLX baseline tok/s varies with checkpoint quantization
> (4-bit vs 8-bit affine), prompt length, and whether prefix caching / multi-slot
> batching is enabled. Multi-turn agent wall-clock times can also diverge from
> raw decode tok/s when speculative drafts trigger extra turns or tool retries.

## 3. Independent Community Datapoint (Splash vs llama.cpp)

Source: https://github.com/incoai/splash/issues/1142 (`Qwen4-35B-A3B`,
Splash 1.8.0, 16-core M5 Pro 48 GB, same Unsloth GGUF, `llama-server` b12977):

- Decode: **150.6 vs 52.5 tok/s** (**2.9x**)
- 2K prefill: **2,540 vs 1,013 tok/s** (**2.5x**)
- 32K TTFT: **14.3s vs 37.6s** (**2.6x**)

## 4. Reproduce Against All Three Engines in Jan (macOS)

Run the same model family and quantization across all three providers, on AC
power with no other GPU workloads:

```bash
# 1. Splash (default port 8000)
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
node extensions/splash-extension/benchmarks/benchmark.mjs \
  --url http://127.0.0.1:8000/v1 --label splash

# 2. Jan llama.cpp (replace <port> with active llama-server session port)
node extensions/splash-extension/benchmarks/benchmark.mjs \
  --url http://127.0.0.1:<port>/v1 --label jan-llamacpp

# 3. Jan MLX (replace <port> with active mlx-server session port)
node extensions/splash-extension/benchmarks/benchmark.mjs \
  --url http://127.0.0.1:<port>/v1 --label jan-mlx
```

Record chip, unified memory, macOS version, Jan commit, Splash version, model
ID, and quantization alongside the printed median rows.
