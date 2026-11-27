# Inkling 2 Mini (`inkling2_loop`)

Inkling 2 Mini is a 26.4B-parameter, 8-of-128 mixture-of-experts model. Its
24 physical blocks are not its execution depth: blocks 6 through 17 run three
times, so a token visits 48 blocks. Every visit has independent KV and
short-convolution state even though the three core passes share weights.

## Current kLLM status

- Text inference implements the loop graph, relative-position attention,
  short convolutions, depth residuals, SiTU MoE and cross-pass message
  controllers. It accepts token ids because the Inkling pre-tokenizer is not
  implemented; vision remains out of scope.
- GGUF type 20 (`IQ4_NL`) is sized, dequantized and computed directly against
  Q8_0 activations. The x86-64 path uses AVX2/FMA codebook lookup and does not
  expand expert matrices to f32.
- `plan-model` recognizes `inkling2_loop.loop.{start,end,count}` and charges
  KV for all 48 logical cache slots from the 24 stored blocks.
- The greedy IQ4_NL continuation matches llama.cpp b12617 for all 32 checked
  tokens. On the reference laptop, kLLM decodes at 5.25 tok/s with each engine
  run alone, versus 2.63 tok/s for llama.cpp. Both use four threads, context
  512 and the unchanged `powersave` governor.

## Target model for the reference machine

Use `ggml-org/Inkling-2-Mini-GGUF`'s IQ4_NL quant (17.6 GB). It keeps most
expert weights at IQ4_NL and the remaining matrices at Q8_0. This is the only
official quant close to the 16 GiB machine: BF16 is 52.2 GB and Q8_0 is 27.8
GB. kLLM should leave experts memory-mapped and use the kernel page cache as
the expert cache, as it does for Qwen3-30B-A3B; making a repacked copy of the
experts would defeat the memory target.

Once the GGUF is local, inspect and plan it with:

```sh
hf download ggml-org/Inkling-2-Mini-GGUF \
  --include '*IQ4_NL*.gguf' --local-dir /home/kapil/ai/models/Inkling-2-Mini

cargo run --release -- inspect \
  /home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf

cargo run --release -- plan-model \
  /home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf \
  --vram-gib 3.7 --context 4096
```

Run the matched continuation with:

```sh
target/release/kllm inkling \
  /home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf \
  --tokens 371,151451,149879,151194,149884 \
  -n 32 --context 512 --threads 4 --ignore-eos
```

## CPU results

Six 32-token samples use the mean of the two central sorted values. Interleaved
runs are reported separately because two memory-mapped engines compete for the
same page cache and DRAM bandwidth.

| weights and schedule | llama.cpp | kLLM | greedy agreement |
| --- | ---: | ---: | --- |
| IQ4_NL, each engine alone | 2.63 tok/s | 5.25 tok/s | all 32 tokens |
| IQ4_NL, interleaved | 2.39 tok/s | 4.13 tok/s | all six runs |
| Q2_K, interleaved, old kernel | 7.15 tok/s | 5.82 tok/s | first five tokens |
| Q2_K, kLLM only, multi-row kernel | — | 6.31 tok/s | all 32 tokens vs llama.cpp |
| Q2_K, interleaved, Q3_K gemv, load 2.6–10 | 3.16 tok/s | 5.07 tok/s | all 32 tokens, all six runs |

The 10.1 GiB Q2_K file is a second quantization of the 16.4 GiB IQ4_NL file.
The old kernel split from llama.cpp at token six on a 0.006-logit near tie.
The multi-row Q2_K kernel matches llama.cpp for the whole 32-token greedy
continuation. In a powersave kLLM-only gate the old binary scored 5.29 and
5.47 tok/s on either side of 6.31. That window was slower than the earlier
interleaved 7.15 vs 5.82 run, and the one llama.cpp pass taken at the end of
it started at load 2.04 and is not a speed result. The published interleaved
llama.cpp number is still 7.15 tok/s. A later loaded window, with expert
repack on and load climbing from 2.6 to 10, reran both engines: the Q3_K gemv
scored 5.07 tok/s against llama.cpp at 3.16 tok/s, and every sample matched
all 32 greedy tokens. That window does not replace the quiet 7.15.

Long context is a separate measurement. The runner allocates one f32 KV slot
per visit, up to context 8192. Twenty physical blocks are sliding-window 1024,
and the loop makes 40 of the 48 visits sliding. The other 8 visits keep the
whole prompt. Attention now stores each head contiguously, sums the 128-wide
dot in f64, and skips positions outside the sliding window. On 2026-11-24 a
2048-token prompt at context 4096, four threads, Q2_K, expert repack off:
kLLM prefill 4.67 tok/s and decode 4.41 tok/s, llama.cpp b12617 prefill 4.85
and decode 4.02. The first six generated tokens match. The seventh is a 0.14
logit gap. Context 512 still matches all 32 tokens.

Eight decode threads reduce IQ4_NL throughput to 3.91 tok/s, so four remains
the default for this four-core/eight-thread machine. Expert repacking is also
left off: it needs about 11 GiB for IQ4_NL, and the Q2_K variant was slower
even when the copy fit.

## Where the time goes

The laptop sustains about 17.1 GB/s for a read-only 512 MiB stream. IQ4_NL
decode moves approximately 3.5 GB/token and already sits near that ceiling.
Q2_K shrinks the stream to roughly 2.0 GB/token, but its mixed kernels do not
all consume bytes equally well. Profile-only shape attribution identifies the
largest buckets:

| matrix kind and shape | measured bandwidth |
| --- | ---: |
| Q2_K 2304x2304 experts | 19.4 GB/s |
| Q3_K 2304x3072 attention output | 16.4 GB/s |
| Q3_K 1024x2304 values | 15.7 GB/s |

Several plausible changes improved isolated kernels but failed the six-run
decode gate: register-decoding Q2/Q3 scales, fusing all eight expert-up
matvecs, and an eight-row Q3_K layout. Splitting Q2_K over four accumulator
chains regressed the expert-shape microbenchmark. Prefetching the next Q2/Q3
block did not raise cold Q2 bandwidth. These rejected experiments are
recorded in `optimization/inkling2-mini/ledger.jsonl` and are not in the
production path. The multi-row Q2_K kernel passed that gate and stays. The Q3_K gemv
ports llama.cpp's AVX2 dot: scales stay in registers, the high bit is
subtracted in the integer product, and the horizontal sum happens once per
row. On a loaded profile it moved the two attention shapes from about 5 GB/s
to 16.4 and 15.7 GB/s. A four-row Q4_0 gemv and a prefetch wrapped around the
existing Q4_0 row kernel were both slower in the model and are not dispatched.

Enable shape profiling with `KLLM_INKLING_PROFILE=1`. The normal path pays no
profiling cost. Future Q2/Q3 work should pass both the 2304x2304 kernel case
and six paired full-model runs before it is kept.

## 128K context on the 16 GiB reference machine

Contexts above 8192 use symmetric per-KV-head Q8 cache vectors. The 40
sliding-window visits use bounded 1024-token ring buffers, while the eight
global visits retain the complete prefix. At 131072 tokens the combined K/V
allocation is 2.14 GiB instead of the approximately 48 GiB required by the
old all-f32, all-full-context layout. Set `KLLM_INKLING_Q8_KV=1` to exercise
the same path at a short context for A/B testing.

The Q2_K model passed a 128K allocation and one-token decode smoke test. A
512-context greedy comparison produced the same 32 token ids with f32 and Q8
KV. In a control/candidate/control run, after discarding the first cold
control, the midmedians were 5.03, 5.70 and 5.59 tok/s. The candidate's 2%
lead over the warm trailing control is inside noise, so this is a memory win,
not a claimed speed win. A full 128K prefill, retrieval needle and soak have
not been run; the current runner is token-id input only and is not wired into
the OpenAI-compatible server.

## 1M context candidate

The runner accepts Inkling 2 Mini's native 1,048,576-token limit. Contexts
above 131072 switch the eight global visits' far history to two-bit
Lloyd-Max K/V after an orthonormal signed Hadamard rotation. Keys retain one
f16 RMS scale per head/token, values use the model's unit-RMS normalization,
and all 48 visits keep a Q8 1024-token recent ring. The calculated full 1M KV
allocation is 4.222 GiB; bounded Q8 would need about 16.5 GiB.
Set `KLLM_INKLING_LM2_KV=1` to exercise this cache at a shorter context;
prompts must exceed 1024 tokens before any positions enter the compressed far
history.

This path currently passes focused transform, packing, and cache-layout unit
tests. A full 1M allocation, prefill, retrieval needle, soak, and model-quality
comparison have not been run on the reference Dell, and the packed far-cache
attention is still scalar. Treat it as an unqualified capacity candidate, not
as a published 1M speed or quality result.
