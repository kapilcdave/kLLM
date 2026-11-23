#!/usr/bin/env bash
# Greedy check, then warm decode samples. One engine at a time.
# Usage: compare.sh check | compare.sh speed
set -euo pipefail

MODE="${1:-check}"
ROOT="/home/kapil/kllm/optimization/inkling2-mini"
MODEL="/home/kapil/ai/models/Inkling-2-Mini/Inkling-2-Mini-IQ4_NL.gguf"
EXPECT=17627940768
HASH="cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"
LLAMA="/home/kapil/ai/llama.cpp/cpu/llama-b12617"
KLLM="/home/kapil/kllm/optimization/inkling2-mini/kllm-baseline"
THREADS="${THREADS:-4}"
PROMPT="${PROMPT:-The capital of France is}"
GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"

mkdir -p "$ROOT/runs"
{
  echo "governor=$GOV threads=$THREADS mode=$MODE"
  echo "mem_available_kib=$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
  date -Is
} | tee "$ROOT/runs/env-${MODE}.txt"

if [[ ! -f "$MODEL" ]]; then
  echo "missing $MODEL" >&2
  exit 1
fi
sz="$(stat -c %s "$MODEL")"
if [[ "$sz" -ne "$EXPECT" ]]; then
  echo "size $sz != $EXPECT" >&2
  exit 1
fi
if [[ ! -f "$ROOT/runs/sha256.ok" ]]; then
  echo "hashing $MODEL"
  got="$(sha256sum "$MODEL" | awk '{print $1}')"
  if [[ "$got" != "$HASH" ]]; then
    echo "sha256 $got != $HASH" >&2
    exit 1
  fi
  echo "$got" >"$ROOT/runs/sha256.ok"
fi

mapfile -t IDS < <(
  "$LLAMA/llama-tokenize" -m "$MODEL" --no-bos --ids -p "$PROMPT" |
    grep -oE '[0-9]+'
)
if [[ "${#IDS[@]}" -eq 0 ]]; then
  echo "tokenizer returned no ids" >&2
  exit 1
fi
echo "prompt=$(printf '%s' "$PROMPT") ids=${IDS[*]}" | tee "$ROOT/runs/prompt.txt"
TOKENS="$(IFS=,; echo "${IDS[*]}")"

run_llama() {
  local n="$1" tag="$2"
  /tmp/llama-logits "$MODEL" "$n" "$THREADS" "${IDS[@]}" \
    >"$ROOT/runs/${tag}.llama.out" \
    2>"$ROOT/runs/${tag}.llama.err"
}

run_kllm() {
  local n="$1" tag="$2"
  "$KLLM" inkling "$MODEL" --tokens "$TOKENS" -n "$n" --context 512 \
    --threads "$THREADS" --top 8 --ignore-eos \
    >"$ROOT/runs/${tag}.kllm.out" \
    2>"$ROOT/runs/${tag}.kllm.err"
}

if [[ "$MODE" == "check" ]]; then
  N=8
  echo "llama check n=$N"
  run_llama "$N" check
  echo "kllm check n=$N"
  run_kllm "$N" check
  python3 - <<'PY'
from pathlib import Path
root = Path("/home/kapil/kllm/optimization/inkling2-mini/runs")
llama_lines = (root / "check.llama.out").read_text().splitlines()
kllm_ids = (root / "check.kllm.out").read_text().split()
ids = []
top = ""
for line in llama_lines:
    if line.startswith("prompt_top"):
        top = line
        continue
    if line.startswith("prompt_s"):
        continue
    if line.strip():
        ids.append(line.split()[0])
print(top)
print("llama ids", " ".join(ids))
print("kllm ids ", " ".join(kllm_ids))
for line in (root / "check.kllm.err").read_text().splitlines():
    if "prompt top" in line or "generated" in line or "governor" in line:
        print(line)
same = ids == kllm_ids
print("MATCH" if same else "MISMATCH")
raise SystemExit(0 if same else 1)
PY
  exit $?
fi

if [[ "$MODE" == "speed" ]]; then
  N=32
  for i in 1 2 3 4 5 6; do
    echo "llama sample $i"
    run_llama "$N" "speed-l$i"
    echo "kllm sample $i"
    run_kllm "$N" "speed-k$i"
  done
  python3 - <<'PY'
import re
from pathlib import Path
root = Path("/home/kapil/kllm/optimization/inkling2-mini/runs")

def midmean(xs):
    xs = sorted(xs)
    return (xs[2] + xs[3]) / 2

llama_rates, kllm_rates = [], []
for i in range(1, 7):
    llama_err = (root / f"speed-l{i}.llama.err").read_text()
    kllm_err = (root / f"speed-k{i}.kllm.err").read_text()
    llama_match = re.search(r"llama decode \d+ tokens in [0-9.]+ s \(([0-9.]+) tok/s\)", llama_err)
    kllm_match = re.search(r"generated \d+ tokens in [0-9.]+ s \(([0-9.]+) tok/s\)", kllm_err)
    if not llama_match or not kllm_match:
        raise SystemExit(f"missing rate in sample {i}\n{llama_err}\n{kllm_err}")
    llama_rates.append(float(llama_match.group(1)))
    kllm_rates.append(float(kllm_match.group(1)))
    print(f"sample {i}: llama {llama_rates[-1]:.3f}  kllm {kllm_rates[-1]:.3f}")
print(f"midmean llama {midmean(llama_rates):.3f}  kllm {midmean(kllm_rates):.3f}  n=6 interleaved")
PY
  exit 0
fi

echo "unknown mode $MODE" >&2
exit 2
