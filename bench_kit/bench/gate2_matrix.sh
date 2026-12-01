#!/usr/bin/env bash
# GATE 2 attribution matrix: which change moves the decisions? Run from the kit root (Git Bash on Windows).
set -u
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
K="$(pwd -W 2>/dev/null || pwd)"
D=(docker run --rm --network none --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1
   -v "$K:/kit" -v "$K/service:/app/service:ro" -w /app -e PYTHONPATH=/app)
run() { local name=$1; shift; echo "=== $name"; "${D[@]}" "$@" 2>&1 | grep -E "^$name |Error|Traceback"; }

run shim_only            -e BQG_FORCE_NUMPY_SHIM=1 ragbench-bqg-dev python /kit/bench/check_gate2.py --name shim_only --batch 0
run fp32_onnx_torchutil  ragbench-bqg-dev python /kit/bench/check_gate2.py --name fp32_onnx_torchutil --onnx-file minilm_fp32.onnx --batch 0
run fp32_onnx_notorch    -e BQG_NO_TORCH=1 ragbench-bqg-dev python /kit/bench/check_gate2.py --name fp32_onnx_notorch --onnx-file minilm_fp32.onnx --batch 0
run int8_torchutil       ragbench-bqg-dev python /kit/bench/check_gate2.py --name int8_torchutil --onnx-file minilm_int8.onnx --batch 0
run int8_notorch         -e BQG_NO_TORCH=1 ragbench-bqg-dev python /kit/bench/check_gate2.py --name int8_notorch --onnx-file minilm_int8.onnx --batch 0
run int8_perchannel_notorch -e BQG_NO_TORCH=1 ragbench-bqg-dev python /kit/bench/check_gate2.py --name int8_perchannel_notorch --onnx-file minilm_int8_perchannel.onnx --batch 0
run int8_notorch_batched -e BQG_NO_TORCH=1 ragbench-bqg-dev python /kit/bench/check_gate2.py --name int8_notorch_batched --onnx-file minilm_int8.onnx --batch 1
echo MATRIX_DONE
