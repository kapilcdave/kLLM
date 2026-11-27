# Inkling 2 Mini hill climb

Target: greedy decode tok/s of kllm above llama.cpp b12617 CPU (`-ngl 0`) on the same GGUF, on this laptop, powersave governor left as-is. Quality gate: the same token ids for a short greedy continuation. Context stays small (512). One change per experiment once the graph matches.

## Locked baseline

- Weights: `ggml-org/Inkling-2-Mini-GGUF` `Inkling-2-Mini-IQ4_NL.gguf`, 17627940768 bytes, sha256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`.
- Opponent: `/home/kapil/ai/llama.cpp/cpu/llama-b12617/llama-cli`, build 12617.
- kllm graph: `src/inkling2.rs`, token ids in, no inkling2 pre-tokenizer.

IQ4_NL greedy output matches llama.cpp for the full 32-token continuation.
With each engine run alone, the six-sample midmean is 5.25 tok/s for kLLM
and 2.63 tok/s for llama.cpp. Use four threads; eight fell to 3.91 tok/s.

The Q2_K secondary quant is 10.1 GiB. llama.cpp reaches 7.15 tok/s and kLLM
5.82 tok/s with repacking off. The first five tokens match and the sixth is a
0.006-logit near tie. Keep Q2_K labelled as a quality loss from IQ4_NL.

## Order

1. Token-0 and short greedy match against llama.cpp. No speed claim before this.
2. Median of at least 6 warm decode samples, both engines, same ids, same thread count.
3. Thread count 4 vs 8, only if the graph matches.
4. `llama-quantize` of the IQ4_NL file to Q2_K, then the same A/B on the smaller file. This is a labelled quality loss.
5. For Q2/Q3 kernel changes, first measure the 2304x2304 expert shape, then
   require six paired full-model samples. Reject microbenchmark-only wins.

## Current target

Profile attribution put Q2_K 2304x2304 experts at about 11.6 GB/s and the
Q3_K attention products at 5.7--5.8 GB/s. Register scale decoding alone, fused
expert-up dispatch, Q3_K x8 packing, extra Q2_K accumulators, and a short
Q2/Q3 prefetch have all been rejected; see `ledger.jsonl`. Keep expert
repacking off.

The multi-row Q2_K kernel is accepted. Six quiet samples, powersave, four
threads, old binary on both sides: midmeans 5.290, then 6.305, then 5.465
tok/s. Every candidate sample beat every control sample. All 32 greedy tokens
match llama.cpp. The same window's single llama.cpp pass started at load 2.04
and ran at 4.66 tok/s, so it does not replace the earlier interleaved 7.15.
The Q3_K gemv is accepted. A loaded profile measured 16.36 GB/s on
2304x3072 and 15.69 GB/s on 1024x2304, up from about 5 GB/s. Six interleaved
samples with llama.cpp b12617 (extra buffer on, four threads, powersave, load
2.6 rising to 10) scored kLLM 5.080, 5.160, 5.260, 4.990, 4.980, 5.060
(midmean 5.07) against llama.cpp 3.320, 1.440, 2.730, 3.030, 3.360, 3.290
(midmean 3.16). All 32 greedy tokens matched on every sample. This does not
replace the quiet interleaved llama.cpp figure of 7.15 tok/s. A four-row Q4_0
kernel and a prefetched Q4_0 row loop were slower than `q4_0_n` and were not
kept. Head-major windowed attention is in. At context 4096 with a 2048-token
prompt it does not beat llama.cpp on prefill (4.67 vs 4.85 tok/s) and is
slightly ahead on the following 16 decode tokens (4.41 vs 4.02).

## 128K bounded Q8 KV candidate (2026-11-25)

For contexts above 8192, retain all 131072 positions only for the eight
global attention visits and use 1024-token rings for the 40 sliding visits.
Store each 128-value K/V head with a symmetric i8 scale. The resulting 128K
allocation is 2.14 GiB; the former f32 layout would require about 48 GiB.

At context 512 the Q8 path matched all 32 greedy Q2_K tokens from the f32
control. Control/Q8/control decode midmedians were 5.03/5.70/5.59 tok/s after
discarding the first cold control. Accept for memory capacity; do not claim a
speed gain because the final +2% is within noise. A 128K allocation plus
five-token prompt and one-token decode completed at 5.64 tok/s. Full 128K
prefill, retrieval and soak remain unverified.

## 1M mixed Q8/LM2 KV candidate (2026-11-26)

The runner now accepts the model's native 1,048,576-token limit. Contexts
through 131072 retain the qualified bounded-Q8 path. Larger contexts use Q8
1024-token rings for every visit's recent window and two-bit Lloyd-Max codes
for the eight global visits' far history. A deterministic orthonormal signed
Hadamard transform spreads outliers before quantization; keys carry one f16
RMS scale per head/token and unit-RMS values are scale-free.
Set `KLLM_INKLING_LM2_KV=1` for shorter A/B runs; a prompt longer than 1024
tokens is required to exercise the compressed far history.

The calculated 1M KV allocation is 4.222 GiB, down from about 16.5 GiB for
bounded Q8. Twelve focused Inkling library tests pass, including transform
orthogonality/inversion, global-only full-history allocation, Q2 packing, and
Q8 ring replacement. This is a capacity candidate only: the full allocation,
model continuation, perplexity, long-range retrieval, soak, and speed gates
have not run on the Dell. Do not update `best-config.json` or publish a 1M
speed/quality claim until those gates pass.
