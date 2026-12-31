# Splash vs llama.cpp: why this provider exists

Measured numbers and vendor claims are labelled separately. Nothing here is
a Jan measurement yet: Jan-side numbers must come from
`benchmarks/benchmark.mjs` on a real Mac (see below), same model file and
quant for both engines.

## Vendor-published, same GGUF weights (Splash project)

Source: https://github.com/incoai/splash/blob/HEAD/docs/performance.md
(Splash compared with llama.cpp on Metal, same Unsloth UD-Q4_K_M files,
greedy sampling, SPEED-Bench coding prompts over HTTP.)

Decode speed, tok/s:

| Model | Engine | M5 Pro (20-core GPU) | M3 Max (40-core GPU) |
| --- | --- | ---: | ---: |
| Qwen3.8-27B | llama.cpp | 16 | 17 |
| Qwen3.8-27B | llama.cpp with MTP | 27 | 20 |
| Qwen3.8-27B | **Splash** | **74** | **92** |
| Qwen3.6-35B-A3B | llama.cpp | 69 | 66 |
| Qwen3.6-35B-A3B | **Splash** | **175** | **209** |

That is 2.5-3.2x decode on the 35B-A3B and 4.5-5.3x on the 27B against
llama.cpp (2.7-4.6x against llama.cpp with MTP). Not a 1 tok/s difference.

Prefill of a 2,048-token chunk on the M5 Pro: 559 vs 374 tok/s (27B) and
3,662 vs 1,968 tok/s (35B-A3B), Splash vs llama.cpp.

Splash 1.0 launch table (M5 Pro 16-core GPU, 48 GB, ratios against the
next-fastest engine in that benchmark, not specifically llama.cpp):

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Decode, short prompt | 210 tok/s (1.7x) | 74 tok/s (2.0x) |
| Prefill, 32K prompt | 2,011 tok/s (1.3x) | 363 tok/s (1.2x) |
| Cached TTFT, 32K replay | 123 ms (6.6x) | 282 ms (7.3x) |
| Aggregate decode, 4 concurrent | 357 tok/s (2.0x) | 170 tok/s (3.9x) |

Accuracy check from the same source: next-token agreement between Splash
and llama.cpp is 99.30-99.45% (27B) and 97.83-98.14% (35B-A3B), in the same
range as llama.cpp CPU vs Metal (97.8% / 96.5-96.9%).

Caveats: Splash only supports a small set of model families, needs Apple
Silicon M3 or newer and macOS 26.4 or later, and these are the Splash
project's own measurements. That is exactly why it is an additional
provider next to llama.cpp, not a replacement.

## Independent/community datapoint

Source: https://github.com/incoai/splash/issues/1142 (Qwen4-35B-A3B,
Splash 1.8.0, 16-core M5 Pro 48 GB, same Unsloth GGUF, llama-server
build 12977, no speculation): decode 150.6 vs 52.5 tok/s (2.9x), prefill
2K 2,540 vs 1,013 tok/s (2.5x), 32K first token 14.3s vs 37.6s.

## Reproduce in Jan (Mac)

1. Start Splash: `splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`
2. Splash: `node benchmarks/benchmark.mjs --url http://127.0.0.1:8000/v1 --label splash`
3. Load the same GGUF in Jan via llama.cpp, note its session port, then:
   `node benchmarks/benchmark.mjs --url http://127.0.0.1:<port>/v1 --label jan-llamacpp`
4. Report chip, RAM, macOS version, Splash version, Jan version, model and
   quant next to the medians. AC power, no other GPU work.

## Why this matters for Jan on Mac

macOS is one of Jan's two largest platforms. Across the 13 stable
releases published in 2026, macOS assets (universal .dmg/.zip + updater
tarball) account for 611,277 of 1,341,164 GitHub installer downloads
(45.6%), roughly on par with Windows (43.8%) and well ahead of Linux
(10.7%); for v0.8.8 alone it is 137,930 of 322,428 (42.8%), including
26,820 .dmg downloads in its first 64 days. Download counts include
updates/reinstalls and are not unique users, but they show a large,
active Apple Silicon audience — the segment Jan already invested in
with native MLX support (v0.7.7) and an Apple-Silicon-only local engine
since v0.8.5 — which is exactly who a Splash provider serves.
Sources: GitHub releases API for janhq/jan (snapshot 2026-12-31),
https://github.com/janhq/jan/releases
