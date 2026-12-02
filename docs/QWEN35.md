# Running Qwen3.5 (`qwen35`, `qwen35moe`)

Qwen3.5 dense text inference now runs on the CPU. The 4B Q4_K_M model is
checked against llama.cpp; the gated DeltaNet recurrence, causal convolution,
gated softmax attention and text RoPE are implemented. This work follows
steps 1–3 of the original staged plan. CPU IQ2_XXS decoding for the 35B-A3B
experts is implemented and kernel-tested, but has not been run on that model.

## Run it

```sh
cargo build --release
./target/release/kllm run ~/ai/models/Qwen3.5-4B-Q4_K_M.gguf \
  --chat --no-think --prompt "What is the capital of France?" \
  --temp 0 -n 64 --context 4096 --threads 4 --gpu-only
./target/release/kllm chat ~/ai/models/Qwen3.5-9B-Q4_K_M.gguf \
  --no-think --context 2048 --threads 4
```

CUDA offload covers both hybrid mixer types: gated softmax attention and
DeltaNet. Batched projections run first, then each token advances the
device-resident convolution ring and recurrent matrix in order. Automatic
placement accounts for those fixed recurrent matrices and allocates KV cache
only for the one-in-four softmax-attention blocks. Image inputs and multimodal
positions are outside this text-only path.

GPU rewind currently clears recurrent device state and replays from position
zero. CPU sessions can resume from a saved recurrent checkpoint; an equivalent
device-to-device checkpoint buffer is future optimization work.

## Tensor layout

Layers are selected by their tensors, rather than by assuming a particular
attention interval. On the 4B, three SSM blocks alternate with one attention
block across 32 layers. All blocks use `attn_norm`, `post_attention_norm`
(the pre-FFN norm), and the ordinary dense feed-forward weights.

The 4B linear-attention hyperparameters are:

| Parameter | Value | Meaning |
|---|---:|---|
| `ssm.state_size` | 128 | Key and value head dimension |
| `ssm.group_count` | 16 | Number of Q/K heads |
| `ssm.time_step_rank` | 32 | Number of value heads |
| `ssm.inner_size` | 4096 | Value width, 32 × 128 |
| `ssm.conv_kernel` | 4 | Causal depthwise convolution taps |

The fused `attn_qkv` output is Q (2048), K (2048), V (4096): 8192 channels.
The loader calculates this as `2 * group_count * state_size + inner_size`;
it does not assume the value width is always equal to the combined Q/K width.

| SSM tensor | 4B shape (GGUF order) |
|---|---|
| `attn_qkv.weight` | `[2560, 8192]` |
| `attn_gate.weight` | `[2560, 4096]` |
| `ssm_conv1d.weight` | `[4, 8192]` |
| `ssm_a`, `ssm_dt.bias` | `[32]` |
| `ssm_alpha.weight`, `ssm_beta.weight` | `[2560, 32]` |
| `ssm_norm.weight` | `[128]` |
| `ssm_out.weight` | `[4096, 2560]` |

## Recurrence and conventions

The reference is llama.cpp's
[`qwen35.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp),
[`build_gdn_l2_norm`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/models.h),
and CPU gated DeltaNet implementation in
[`ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/ops.cpp).
Its [converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py)
explains the GGUF-specific weight transformations.

For each token:

1. Project the normalized hidden state into fused QKV, output gate Z, alpha
   and beta. Convolve each QKV channel over the previous three inputs and
   the current input, using the stored taps oldest to newest, then apply SiLU.
2. Normalize Q and K by `sqrt(sum(x²) + rms_eps)` per head.
3. Set `decay = exp(ssm_a * softplus(alpha + dt_bias))` and
   `beta = sigmoid(beta_projection)`. **GGUF already stores `ssm_a` as
   `-exp(A_log)`**, so do not exponentiate that weight again.
4. Decay the matrix state, predict the value with the decayed state, then
   apply the delta correction. In key-by-value notation:

   ```text
   S_decay = decay * S
   delta   = beta * (v - kᵀ S_decay)
   S       = S_decay + k deltaᵀ
   output  = qᵀ S / sqrt(head_dim)
   ```

5. Apply weighted RMSNorm over each output head, multiply by `SiLU(Z)`,
   and project back to the hidden width. The SSM output gate is SiLU.

GGUF reorders V heads, their gates and the output projection for tiled
broadcasting: value head `h` uses Q/K head `h % n_key_heads`. Applying
Transformers' original `repeat_interleave` convention directly to these
converted tensors produces badly wrong output.

The attention blocks project **interleaved Q and gate per head**:
`[q_head_0, gate_head_0, q_head_1, gate_head_1, ...]`. Split these before
Q normalization and RoPE; sigmoid-gate the attention result before the output
projection. For text, all M-RoPE position axes agree, so ordinary partial
NeoX RoPE over the first 64 dimensions is sufficient.

## Session state and memory

Each SSM layer owns a matrix state of `32 × 128 × 128` f32s (2 MiB), plus
8192 channels of three-position convolution history. Across the 24 SSM
layers this is 51 MiB including convolution scratch. Projection
scratch is reused across layers and forward calls. Session allocation
reporting and the preflight estimate include these buffers and the gated
attention buffers.

`truncate(0)` clears convolution and matrix state. Truncating to a nonzero
prefix rebuilds that prefix on the next forward call, using the retained
token IDs. This keeps rewind correct without storing a matrix snapshot per
token; rewinding consequently costs a prefix prefill.

## Why this matters for a long context

The KV cache is what stops a long context on a small machine, and a hybrid
keeps only one in four. kLLM charges and allocates for exactly those layers
(`Config::kv_layers` and `kv_slot`), so the per-token cost is a quarter of
what the same depth costs dense:

| Model | KV per token | at 32k | at 128k | at 200k |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B (attention everywhere) | 98,304 B | 3.0 GiB | 12.3 GiB | 19.2 GiB |
| Qwen3.5-4B (hybrid) | 32,768 B | 1.0 GiB | 16.0 GiB | 25.0 GiB |
| **Qwen3.5-35B-A3B (hybrid)** | **20,480 B** | **0.6 GiB** | **2.5 GiB** | **4.0 GiB** |

The 4B is not as cheap as the one-in-four ratio suggests, because a 256-wide
head and four KV heads leave it a large `kv_dim`; 32k fits it in a gigabyte
and runs at 10.4 tok/s, and 128k does not fit at all.

The 35B is the model this buys something for. 128k of context costs it
2.5 GiB and 200k costs 4.0 GiB, either of which fits on a 16 GiB machine
beside a demand-paged model -- where a dense 30B wants 12.3 GiB for 128k and
simply cannot. That makes IQ2_XXS the only thing left between this hardware
and a 128k-context 35B, which is worth knowing before optimizing anything
else.

## Validation

On `tests/fixtures/wiki.test.head.txt`, CPU, 4 chunks of context 256 (508
scored tokens), same `Qwen3.5-4B-Q4_K_M.gguf`:

| Engine | Perplexity |
|---|---:|
| llama.cpp b12099, `-t 8 -ngl 0` | 12.8886 |
| kLLM, `--threads 8` | 12.9229 |

Both local dense models also pass a greedy chat smoke test: 4B and 9B
answer “The capital of France is Paris.” with `--chat --no-think --temp 0`.

Difference: **0.27%**. The recorded baseline is
`tests/fixtures/qwen35-perplexity.json`; the regression tolerance is 1%.
This is a short correctness sample, not a broad model-quality evaluation.

```sh
KLLM_QWEN35_MODEL=~/ai/models/Qwen3.5-4B-Q4_K_M.gguf \
  cargo test --test qwen35 -- --test-threads=1 --nocapture
```

The real-model tests also check batched prefill against single-token decode,
exact reset/rewind results with the same batching, finite logits and memory
accounting. Without a local model, the small two-step numerical recurrence
fixture still runs in `cargo test --lib`.

`tests/gpu.rs::qwen35_hybrid_all_on_gpu` offloads all blocks and the head,
checks CPU/GPU prediction agreement, finite logits, and exact device-state
reset. It skips when CUDA or the model is unavailable.

## Remaining work

The existing routed FFN loader recognizes `qwen35moe`, and CPU IQ2_XXS has a
GGML-compatible scalar dequantizer plus a direct Q8_K dot path. Its codebook,
sign packing, sub-block scale and randomized dot products are fixture-tested.
The `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` file is not available on this machine,
so load, logits, quality and speed on that model remain unverified. GPU
routed-FFN execution and expert staging are not implemented yet. Dense-model
validation does not establish correctness for that MoE file.
