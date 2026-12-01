# Dell compiled-context and engine qualification

Date: 2026-11-28
Commit: `549bf887db572e441690041e74256d757e9bd1c9`
Machine: Dell Precision 5520, Xeon E3-1505M v6, 16 GiB RAM, four physical
cores, AVX2/FMA/F16C, Arch Linux
Model: SmolLM2-135M-Instruct Q4_0
Model SHA-256: `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`

## Result

| Metric | Baseline | kLLM result | Delta | Protocol |
|---|---:|---:|---:|---|
| 512-token TTFT path | 0.8234 s full prefill | 0.0166 s restore | **49.75x** | median of 6 candidates, each bracketed by controls |
| 2,048-token TTFT path | 7.9854 s full prefill | 0.0381 s restore | **209.86x** | median of 6 candidates, each bracketed by controls |
| pp128 | llama.cpp 678.8 tok/s | 959.2 tok/s | **+41.3%** | 6 interleaved process launches per engine |
| tg64 | llama.cpp 197.6 tok/s | 195.2 tok/s | **-1.2%** | 6 interleaved process launches per engine |

Every restored continuation matched the uninterrupted control logits
bit-for-bit. The 512-token image was 11.3 MiB; the 2,048-token image was
45.0 MiB.

The engine comparison uses equivalent-size microbenchmarks, not identical
end-to-end prompts: kLLM's `bench` and llama.cpp b12617's `llama-bench` use
their own synthetic inputs and warmups. The decode ranges overlap, so the
tg64 result is a tie in practical terms, not evidence that either engine is
faster.

## Qualification

The exact commit was fetched and built in `/tmp/kllm-context-eval`, separate
from the Dell's dirty development checkout. A CPU-only, serial
`cargo test --no-default-features --all-targets -- --test-threads=1` passed
the full library and real-model matrix, including:

- 87/87 library tests;
- persistent context save/restore;
- 10/10 divergence quantization cases;
- 4/4 generation fixtures;
- 13/13 perplexity cases;
- Qwen3.5 recurrent rewind, disk streaming and tokenizer suites.

## Limitations

This was intentionally non-disruptive. A live Qwen3.5-35B kLLM server and
data recorders remained active. At the final snapshot the load average was
4.95/5.25/3.88 and 5.2 GiB of swap was allocated. Treat the speed numbers as
shared-host qualification, not an exclusive-hardware publication run. No
power profile, service, server, swap setting or recorder was changed.

## Reproduce

```sh
cargo build --release --no-default-features

./target/release/kllm bench-context "$MODEL" \
  -p 512 --suffix 1 --repeat 6 --threads 4 --batch 64

./target/release/kllm bench-context "$MODEL" \
  -p 2048 --suffix 1 --repeat 6 --threads 4 --batch 64

python scripts/dell_bench.py \
  --model "$MODEL" \
  --out evals/dell-context-2026-11-28/engine \
  --llama-bench /path/to/llama-b12617/llama-bench
```

Machine-readable samples and exact commands are in [results.json](results.json).
