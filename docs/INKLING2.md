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
| Q2_K, interleaved | 7.15 tok/s | 5.82 tok/s | first five tokens |

The 10.1 GiB Q2_K file is a second quantization of the 16.4 GiB IQ4_NL file.
Its sixth-token split is a near tie rather than a graph error: kLLM separates
the top two candidates by 0.006 logits. The Q2_K file is therefore both a
quality loss and, until its kernels improve, slower in kLLM than llama.cpp.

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
| Q2_K 2304x2304 experts | 11.6 GB/s |
| Q3_K 2304x3072 attention output | 5.8 GB/s |
| Q3_K 1024x2304 values | 5.7 GB/s |

Several plausible changes improved isolated kernels but failed the six-run
decode gate: register-decoding Q2/Q3 scales, fusing all eight expert-up
matvecs, and an eight-row Q3_K layout. Splitting Q2_K over four accumulator
chains regressed the expert-shape microbenchmark. These rejected experiments
are recorded in `optimization/inkling2-mini/ledger.jsonl`; none remain in the
production path.

Enable shape profiling with `KLLM_INKLING_PROFILE=1`. The normal path pays no
profiling cost. Future Q2/Q3 work should pass both the 2304x2304 kernel case
and six paired full-model runs before it is kept.
