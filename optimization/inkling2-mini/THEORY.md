# Inkling 2 Mini ceilings on this Dell Precision 5520

Measured on 2026-11-21. CPU governor is `powersave` (writing it needs root; it was left unchanged).

## Machine

- Intel Xeon E3-1505M v6, 4 cores / 8 threads, AVX2 and FMA, 4.0 GHz turbo.
- 15 GiB RAM. About 9 GiB was available when the run started, with swap already in use.
- Quadro M1200, 4 GiB, Maxwell. Not the decode path: the active expert set does not fit, and a round trip over PCIe is slower than reading the experts from DRAM.
- Measured DRAM, 512 MiB buffer, 8 passes: 17.13 GB/s read-only, 22.59 GB/s read+write (11.3 GB/s copy).

## Model

Inkling 2 Small (594B, ~17B active) does not fit. The smallest public GGUF is about 127 GB, and 1-bit is still ~74 GB. This run is Inkling 2 Mini, `inkling2_loop`: 26.2B stored, 8 of 128 experts, 24 physical layers, the middle 12 repeated 3 times (48 cache slots). Effective active size is about 5.4B parameters per token.

Hot bytes per token at IQ4_NL (experts) + Q8_0 (attention and the LM head), one stream:

| piece | bytes / token |
| --- | ---: |
| experts, 8 of 128, 48 layer-visits, ~4.27 MB each visit | ~1.63 GB |
| attention Q/K/V/O/gate/rel, Q8_0, 48 visits | ~1.37 GB |
| LM head, Q8_0, 200058 × 2304 | ~0.47 GB |
| router and small F32 | ~0.05 GB |
| total | ~3.5 GB |

Decode ceiling at 17.13 GB/s: 3.5 / 17.13 ≈ **4.9 tok/s**.

Q2_K is 84 bytes / 256 elements = 0.328 B/element, against IQ4_NL at 0.5625 and Q8_0 at 1.0625. Requantizing the whole file to Q2_K (a quant-of-a-quant, quality loss) lands near **2.0 GB/token**, about **8.6 tok/s** at the same bandwidth. That is the large lever. Kernel work can only close the gap to the ceiling of whichever file is loaded.

KV at context 512 in f32 is about 200 MB and is not the bandwidth term.

## Native 1M context KV capacity

Inkling has 40 sliding visits and eight global visits. Keeping the sliding
visits in 1024-token rings removes them from the asymptotic cost. At
1,048,576 tokens, Q8 K/V for the eight global visits alone would still need
about 16.5 GiB, so it cannot coexist with the 10.1 GiB Q2_K model on this
machine.

The 1M candidate rotates each 128-value global K/V head with an orthonormal
signed Hadamard transform, packs four Lloyd-Max indices per byte, stores one
f16 RMS scale for each key vector, and keeps the newest 1024 positions in Q8.
Its full allocation is:

| piece | bytes at 1,048,576 |
| --- | ---: |
| global K codes, 8 visits × 8 heads × 32 B/token | 2.000 GiB |
| global V codes, same | 2.000 GiB |
| global K f16 scales | 0.125 GiB |
| Q8 recent rings for all 48 visits, K + V | 0.097 GiB |
| total KV | **4.222 GiB** |

This establishes an allocation ceiling, not a qualified context result. The
scalar packed attention kernel still needs an AVX2 GQA path, and the full 1M
prefill, retrieval, and soak gates have not run.
