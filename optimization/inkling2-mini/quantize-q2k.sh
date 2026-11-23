#!/usr/bin/env bash
# Requantize the IQ4_NL Mini file to Q2_K. This is a second quant on top of
# IQ4_NL, so it is a labelled quality loss. 1-D tensors stay f32 (not --pure).
# Run only after kllm and llama.cpp agree on the IQ4_NL greedy tokens.
set -euo pipefail

IN="/home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf"
OUT="/home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-Q2_K.gguf"
Q="/home/kapil/ai/llama.cpp/cpu/llama-b12617/llama-quantize"

if [[ ! -f "$IN" ]]; then
  echo "missing $IN" >&2
  exit 1
fi
if [[ -e "$OUT" ]]; then
  echo "refusing to overwrite $OUT" >&2
  exit 1
fi
avail_kb="$(df -Pk "$(dirname "$OUT")" | awk 'NR==2 {print $4}')"
if [[ "$avail_kb" -lt 12000000 ]]; then
  echo "need at least 12G free, have ${avail_kb}K" >&2
  exit 1
fi

echo "quantizing to $OUT with 4 threads"
"$Q" --allow-requantize "$IN" "$OUT" Q2_K 4
ls -lh "$OUT"
