#!/usr/bin/env bash
# Six llama.cpp decode samples alone, same ids and flags as the kllm 4-thread control.
set -euo pipefail
ROOT="/home/kapil/kllm/optimization/inkling2-mini"
MODEL="/home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf"
REF="$(awk '$1 ~ /^[0-9]+$/ {print $1}' "$ROOT/runs/speed-l1.llama.out" | paste -sd' ' -)"
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "ref=$REF"
for i in 1 2 3 4 5 6; do
  echo "llama quiet $i"
  /tmp/llama-logits "$MODEL" 32 4 371 151451 149879 151194 149884 \
    >"$ROOT/runs/quiet-l${i}.out" \
    2>"$ROOT/runs/quiet-l${i}.err"
  got="$(awk '$1 ~ /^[0-9]+$/ {print $1}' "$ROOT/runs/quiet-l${i}.out" | paste -sd' ' -)"
  if [[ "$got" != "$REF" ]]; then
    echo "MISMATCH sample=$i"
    echo "got=$got"
    exit 2
  fi
done
python3 - <<'PY'
import re
from pathlib import Path
root = Path("/home/kapil/kllm/optimization/inkling2-mini/runs")
rates = []
for i in range(1, 7):
    text = (root / f"quiet-l{i}.err").read_text()
    match = re.search(r"llama decode \d+ tokens in [0-9.]+ s \(([0-9.]+) tok/s\)", text)
    if not match:
        raise SystemExit(f"no rate in quiet-l{i}")
    rates.append(float(match.group(1)))
ys = sorted(rates)
mid = (ys[2] + ys[3]) / 2
print("llama quiet", " ".join(f"{v:.3f}" for v in rates), f"midmean {mid:.3f}")
print("QUIET_DONE")
PY
