# AArch64 Q4_0 matvec ceiling

Date: 2026-11-17

kLLM reduces Q4_0 weights against Q8_0 activations during batch-one decode.
The portable path performs 32 scalar integer products per 18-byte weight block.
The AArch64 path unpacks all 32 nibbles with NEON and reduces them as four
eight-lane widening products, removing the scalar inner loop without changing
the integer arithmetic or stored formats.

The traffic-only ceiling is unchanged because both paths read the same Q4_0
weights and prepared activations. The measured gain therefore comes from using
the vector ALUs more efficiently, not from reading fewer bytes. A hardware
counter profile is still needed to separate compute and memory stalls.

## Persistent-context restore ceiling

Date: 2026-11-28

For a dense CPU session, a `.kctx` image is approximately:

```text
tokens * (KV bytes per token + 4 bytes of token ids) + header
```

Hybrid recurrent models add their fixed recurrent-state snapshot. The warm
restore floor is the used-state bytes divided by memory bandwidth, plus model
fingerprint sampling and the forward pass for the new suffix. A cold restore
is instead bounded by storage bandwidth. Persisting context can therefore
remove prefill compute and improve the time-to-first-token path, but it does
not remove decode's weight reads or the attention reads over the restored KV.

The break-even condition is simply:

```text
context-image load time < prefix prefill time avoided
```

This must be measured per model, prefix length and storage tier. KV
quantization, mmap-backed direct restore and GPU upload are future levers; the
first format writes exact CPU f16 KV bits and prioritizes equivalence.
