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

Profile attribution puts Q2_K 2304x2304 experts at about 11.6 GB/s and the
Q3_K attention products at 5.7--5.8 GB/s. Register scale decoding, fused
expert-up dispatch, Q3_K x8 packing and extra Q2_K accumulators have all been
rejected; see `ledger.jsonl`. Keep expert repacking off.
