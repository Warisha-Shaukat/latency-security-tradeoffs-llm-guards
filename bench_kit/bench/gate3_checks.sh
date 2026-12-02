#!/usr/bin/env bash
# Phase 3 checks on the development laptop. Run from the kit root (Git Bash).
#   1 unit tests   2 decisions inside the built images   3 end-to-end smoke (runner + Locust) inside containers
# The smoke run uses --mode local inside a container with Locust added, because Locust cannot run on this host.
# Locust 2.46.0 there: 2.47.0 (used for the benchmarks) needs Python 3.11+, the service images have 3.10.
# It tests the wiring only; its timings are not results.
set -u
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
K="$(pwd -W 2>/dev/null || pwd)"
OUT=results/gate3
mkdir -p "$OUT/smoke_laptop2" "$OUT/wheels"
D=(docker run --rm --network none --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -v "$K:/kit" -w /app)

if [ "${SMOKE_ONLY:-0}" = 0 ]; then
echo "=== unit tests (image code)"
"${D[@]}" -e PYTHONPATH=/app ragbench-bqg-torch sh -c 'python -m unittest discover -s /kit/tests -v' > "$OUT/unit_tests.log" 2>&1; echo "rc=$?"; tail -4 "$OUT/unit_tests.log"

echo "=== A: index-level decisions in ragbench-bqg-torch"
"${D[@]}" -e PYTHONPATH=/app ragbench-bqg-torch python /kit/bench/check_decisions.py --out /kit/$OUT/A_torch_image > "$OUT/A_torch_image.log" 2>&1; echo "rc=$?"; grep -E "^(default|mixed) " "$OUT/A_torch_image.log"

check() {  # name image onnx-file batch
  echo "=== $1"
  "${D[@]}" -e PYTHONPATH=/app "$2" python /kit/bench/check_gate2.py --name "$1" --onnx-file "$3" --model-dir /app/models --batch "$4" --out /kit/$OUT > "$OUT/$1.log" 2>&1
  echo "rc=$?"; grep -E "^$1 |Error|Traceback" "$OUT/$1.log"
}
check int8_serial_image ragbench-bqg-int8 minilm_int8.onnx 0
check int8_batch_image  ragbench-bqg-int8 minilm_int8.onnx 1
check fp32_serial_image ragbench-bqg-fp32 minilm_fp32.onnx 0

echo "=== torch really absent"
for i in ragbench-bqg-int8 ragbench-bqg-fp32; do "${D[@]}" $i python -c "import importlib.util as u; print('$i', {m: u.find_spec(m) is not None for m in ('torch','transformers','sentence_transformers','onnxruntime')})"; done | tee "$OUT/modules.txt"

fi
echo "=== smoke"
ls "$OUT"/wheels/locust-*.whl >/dev/null 2>&1 || docker run --rm -v "$K:/kit" python:3.10-slim pip download -q --timeout 300 --retries 10 locust==2.46.0 -d /kit/$OUT/wheels || exit 1
for pair in base:ragbench A:ragbench-bqg-torch B:ragbench-bqg-int8 AB:ragbench-bqg-int8 fp32:ragbench-bqg-fp32; do
  s=${pair%%:*}; image=${pair#*:}
  case $s in
    base) f="--guard ragdefender" ;;
    A)    f="--guard bqg --bqg-batch 1 --bqg-int8 0" ;;
    B)    f="--guard bqg --bqg-batch 0 --bqg-int8 1" ;;
    AB)   f="--guard bqg --bqg-batch 1 --bqg-int8 1" ;;
    fp32) f="--guard bqg --bqg-batch 0 --bqg-fp32onnx" ;;
  esac
  "${D[@]}" "$image" sh -c "pip install -q --no-index --find-links /kit/$OUT/wheels locust==2.46.0 >/tmp/pip.log 2>&1 || { cat /tmp/pip.log; exit 1; }
    mkdir -p /tmp/k/results && cp -r /kit/bench /tmp/k/ && cp -r /app/service /tmp/k/ && cd /tmp/k &&
    python bench/run_experiment.py --mode local $f --workload steady --users 5 --duration 15 --repeat 1 --label smoke_$s
    rc=\$?; cp -r results/smoke_$s /kit/$OUT/smoke_laptop2/; exit \$rc" > "$OUT/smoke_$s.log" 2>&1
  echo "$s rc=$?"
done
"${D[@]}" python:3.12-slim sh -c "mkdir -p /tmp/k/results && cp -r /kit/bench /tmp/k/ && cp -r /kit/$OUT/smoke_laptop2/. /tmp/k/results/ && python /tmp/k/bench/check_smoke.py" | tee "$OUT/smoke_check.txt"
echo GATE3_DONE
