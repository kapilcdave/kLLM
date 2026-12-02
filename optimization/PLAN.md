# kLLM optimisation log

## 2026-11-17 — AArch64 Q4_0 × Q8_0 matvec

Target: accelerate the existing end-to-end Q4_0 CPU path without changing its
quantized activation format, matrix layout, or results.

The accepted comparison used control/candidate/control processes, nine samples
per process, a 4096 x 4096 matrix, and five worker threads on
`aarch64-apple-darwin`:

| Run | Kernel | Median latency | Rows/s |
|---|---|---:|---:|
| Control 1 | scalar | 2.262 ms | 1,810,620 |
| Candidate | NEON | 1.422 ms | 2,879,521 |
| Control 2 | scalar | 2.518 ms | 1,626,769 |

The candidate beat both neighbouring controls: 1.59x versus control 1 and
1.77x versus control 2. Earlier warm runs reached 0.361 ms, but that number is
not used as the accepted result because the adjacent controls drifted.

Correctness: `kernels::tests::kernels_agree_with_reference` and
`kernels::tests::multi_column_kernels_match_single_column` pass. The entire
library suite has one pre-existing AArch64 failure in
`vector_exp_and_swiglu_are_accurate` (absolute difference 0.000057 in an
unrelated exponential approximation).

## 2026-11-28 — persistent compiled context MVP

Target: avoid recomputing a repeated prompt prefix while preserving the exact
continuation distribution. The candidate includes loading the `.kctx` image;
the control computes the full prefix and the same suffix. `bench-context`
brackets each candidate with two controls and rejects any run whose
continuation logits differ bit-for-bit.

Implemented:

- model-fingerprinted, versioned `.kctx` files;
- original token ids plus used CPU KV rows and recurrent state;
- atomic context-image replacement;
- `run --save-context/--load-context` and `chat --memory`;
- a control/candidate/control benchmark command;
- explicit rejection of GPU-resident state until device transfer exists.

Correctness: the generated runnable GGUF test restores a 32-token prefix and
produces bit-identical suffix logits. Both default-feature and CPU-only
versions pass. The CLI unit suite passes. The full library suite remains at
86/87 because of the pre-existing AArch64
`vector_exp_and_swiglu_are_accurate` tolerance failure noted above.

Accepted real-model result: release CPU build on `arm64-apple-darwin`, five
threads, NEON kernels, AC power, SmolLM2-135M-Instruct Q4_0 (77.6 MB file), a
512-token prefix and one-token suffix. Six candidate runs were each bracketed
by full-prefill controls:

| Metric | Full prefill | Warm `.kctx` restore |
|---|---:|---:|
| Median TTFT path | 25.8846 s | 0.0899 s |
| Context image | — | 11.3 MiB |
| Speedup | 1x | **287.97x** |
| Continuation | reference | bit-identical logits, 6/6 |

Individual restore samples were 0.0812, 0.0983, 0.0812, 0.1145, 0.0814 and
0.1236 seconds. The 12 neighbouring controls ranged from 25.0215 to 27.9248
seconds, so every candidate beat both controls by far more than noise. The
machine reported `AC Power`, although its battery status also said
`discharging`; no GPU job was involved. A 2,048-token run was stopped cleanly
after several minutes because this CPU attention path made the full bracketed
qualification unsuitable for an interactive run.

The generated one-layer fixture also measured 2.7 ms full-prefill median
versus 0.6 ms warm restore (4.44x), but that remains only a smoke result. To
repeat the real-model protocol:

```text
kllm bench-context model.gguf -p 2048 --suffix 1 --repeat 6
```

### Dell x86 qualification

The exact published commit `549bf887db572e441690041e74256d757e9bd1c9`
was built in an isolated worktree on the Dell Precision 5520 with CUDA
disabled. The normal checkout, live 35B server and data recorders were not
modified or stopped.

- The full serial test matrix passed: 87 library tests, persistent-context,
  generation, divergence, perplexity, streaming, tokenizer and CLI tests.
- SmolLM2-135M-Instruct Q4_0, four AVX2 threads, 512-token prefix: 0.8234 s
  full prefill versus 0.0166 s restore, **49.75x**, 11.3 MiB image.
- The same model at 2,048 tokens: 7.9854 s versus 0.0381 s, **209.86x**,
  45.0 MiB image.
- Both context cells used six candidates bracketed by twelve controls; every
  continuation was bit-identical.

The Dell was a shared host: a Qwen3.5-35B kLLM server and recorders remained
active, load reached 4.95/5.25/3.88, and 5.2 GiB of swap was allocated. These
numbers qualify correctness and establish a strong effect, but they are not
an idle-machine publication run. Exact samples, hashes and the accompanying
six-round `llama-bench` comparison are in
`evals/dell-context-2026-11-28/`.

## 2026-12-01 — IQ2_XXS CPU enablement

Target: remove the GGUF weight-type blocker for CPU Qwen3.5-35B-A3B without
making a speed or model-quality claim before the real file is available.

Implemented GGML type 16 (`IQ2_XXS`), its exact 66-byte/256-value block
layout, the canonical 256-entry magnitude codebook, sign and sub-block-scale
unpacking, and a direct integer dot against Q8_K activations. The checked-in
codebook was mechanically compared with current llama.cpp's canonical table.

Qualification so far:

- a hand-constructed fixture checks codebook lookup, sign bits and scale;
- randomized rows check the direct dot against full f32 dequantization;
- all new tests pass in CPU-only and all-feature builds;
- the full CPU-only library suite remains 87/88 because of the pre-existing
  AArch64 `vector_exp_and_swiglu_are_accurate` tolerance failure (difference
  0.000057), unchanged from the earlier log entry;
- `cargo check --all-targets --all-features` passes.

Not qualified: the 35B-A3B GGUF is not present on this machine, so model load,
logits, perplexity, long-context stability and throughput remain unverified.
GPU IQ2_XXS and routed-FFN expert staging are still unsupported.
