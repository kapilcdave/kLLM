#!/usr/bin/env bash
# Q2_K speed, llama.cpp repack off. Record token agreement, do not stop on a near-tie.
set -euo pipefail
ROOT="/home/kapil/kllm/optimization/inkling2-mini"
MODEL="/home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-Q2_K.gguf"
KLLM="$ROOT/kllm-baseline"
unset KLLM_LLAMA_EXTRA_BUFTS
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) threads=4 extra_bufts=off"
for i in 1 2 3 4 5 6; do
  echo "llama q2s $i"
  /tmp/llama-logits "$MODEL" 32 4 371 151451 149879 151194 149884 \
    >"$ROOT/runs/q2s-l${i}.llama.out" \
    2>"$ROOT/runs/q2s-l${i}.llama.err"
  echo "kllm q2s $i"
  "$KLLM" inkling "$MODEL" --tokens 371,151451,149879,151194,149884 -n 32 --context 512 \
    --threads 4 --top 1 --ignore-eos \
    >"$ROOT/runs/q2s-k${i}.kllm.out" \
    2>"$ROOT/runs/q2s-k${i}.kllm.err"
done
python3 - <<'PY'
import re
from pathlib import Path
root = Path("/home/kapil/kllm/optimization/inkling2-mini/runs")

def mid(xs):
    ys = sorted(xs)
    return (ys[2] + ys[3]) / 2

def llama_ids(path):
    ids = []
    for line in path.read_text().splitlines():
        part = line.split()
        if part and part[0].isdigit():
            ids.append(part[0])
    return ids

llama, kllm = [], []
for i in range(1, 7):
    lt = (root / f"q2s-l{i}.llama.err").read_text()
    kt = (root / f"q2s-k{i}.kllm.err").read_text()
    lm = re.search(r"llama decode \d+ tokens in [0-9.]+ s \(([0-9.]+) tok/s\)", lt)
    km = re.search(r"generated \d+ tokens in [0-9.]+ s \(([0-9.]+) tok/s\)", kt)
    if not lm or not km:
        raise SystemExit(f"missing rate {i}\n{lt[-200:]}\n{kt[-200:]}")
    llama.append(float(lm.group(1)))
    kllm.append(float(km.group(1)))
    a = llama_ids(root / f"q2s-l{i}.llama.out")
    b = (root / f"q2s-k{i}.kllm.out").read_text().split()
    agree = 0
    for x, y in zip(a, b):
        if x != y:
            break
        agree += 1
    print(f"sample {i}: llama {llama[-1]:.3f}  kllm {kllm[-1]:.3f}  agree {agree}/{len(a)}")
print(f"q2s midmean llama {mid(llama):.3f}  kllm {mid(kllm):.3f}")
print("Q2S_DONE")
PY
