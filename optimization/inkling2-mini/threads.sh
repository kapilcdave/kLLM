#!/usr/bin/env bash
# One change: thread count. Candidate 8, then a 4-thread control.
# Tokens must match the llama.cpp greedy ids from the IQ4 baseline.
set -euo pipefail
ROOT="/home/kapil/kllm/optimization/inkling2-mini"
MODEL="/home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf"
KLLM="$ROOT/kllm-baseline"
TOKENS="371,151451,149879,151194,149884"
REF="$(awk '$1 ~ /^[0-9]+$/ {print $1}' "$ROOT/runs/speed-l1.llama.out" | paste -sd' ' -)"
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "ref=$REF"
for threads in 8 4; do
  for i in 1 2 3 4 5 6; do
    echo "threads $threads sample $i"
    "$KLLM" inkling "$MODEL" --tokens "$TOKENS" -n 32 --context 512 \
      --threads "$threads" --top 1 --ignore-eos \
      >"$ROOT/runs/thr${threads}-${i}.out" \
      2>"$ROOT/runs/thr${threads}-${i}.err"
    got="$(tr -d '\n' <"$ROOT/runs/thr${threads}-${i}.out")"
    if [[ "$got" != "$REF" ]]; then
      echo "MISMATCH threads=$threads sample=$i"
      echo "got=$got"
      exit 2
    fi
  done
done
python3 - <<'PY'
import re
from pathlib import Path
root = Path("/home/kapil/kllm/optimization/inkling2-mini/runs")

def rates(tag):
    out = []
    for i in range(1, 7):
        text = (root / f"{tag}-{i}.err").read_text()
        match = re.search(r"generated \d+ tokens in [0-9.]+ s \(([0-9.]+) tok/s\)", text)
        if not match:
            raise SystemExit(f"no rate in {tag}-{i}")
        out.append(float(match.group(1)))
    return out

def mid(xs):
    ys = sorted(xs)
    return (ys[2] + ys[3]) / 2

r8, r4 = rates("thr8"), rates("thr4")
print("threads 8", " ".join(f"{v:.3f}" for v in r8), f"midmean {mid(r8):.3f}")
print("threads 4", " ".join(f"{v:.3f}" for v in r4), f"midmean {mid(r4):.3f}")
print("THREAD_DONE")
PY
