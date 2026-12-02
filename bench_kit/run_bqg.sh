#!/usr/bin/env bash
# Phase 4 runs, one at a time. Use Git Bash, from this folder.
#   bash run_bqg.sh build      build the three BQG images (needs ragbench:latest)
#   bash run_bqg.sh smoke      short run of the baseline and each system, then PASS/FAIL
#   bash run_bqg.sh recheck    baseline, 20 users, 1 repeat (same day as the BQG runs)
#   bash run_bqg.sh A | B | AB | fp32      the full plan for one system (about 25 minutes each)
#   bash run_bqg.sh startup    start time, idle memory, image size
# Set PY to the Python that has Locust, if it is not found:  PY=/c/path/.venv/Scripts/python bash run_bqg.sh smoke
set -u
cd "$(dirname "$0")"
if [ -z "${PY:-}" ]; then
  for p in .venv/Scripts/python ../bench_kit/.venv/Scripts/python; do
    if [ -x "$p" ] || [ -x "$p.exe" ]; then PY=$p; break; fi
  done
fi
PY=${PY:-python}
LOG=results/_logs/commands.txt
mkdir -p results/_logs
FAILED=0

logged() {  # logfile-name command...
  local out="results/_logs/$1.out"; shift
  echo "START $(date -Is) | $*" | tee -a "$LOG"
  "$@" > "$out" 2>&1
  local rc=$?
  echo "END   $(date -Is) rc=$rc" | tee -a "$LOG"
  if [ $rc != 0 ]; then FAILED=1; echo "--- failed, last lines of $out:"; tail -15 "$out"; fi
  return $rc
}
run() { local label=$1; shift; logged "$label" "$PY" bench/run_experiment.py --mode docker "$@" --label "$label"; }

flags() {
  case "$1" in
    base) echo "--guard ragdefender" ;;
    A)    echo "--guard bqg --bqg-batch 1 --bqg-int8 0" ;;
    B)    echo "--guard bqg --bqg-batch 0 --bqg-int8 1" ;;
    AB)   echo "--guard bqg --bqg-batch 1 --bqg-int8 1" ;;
    fp32) echo "--guard bqg --bqg-batch 0 --bqg-fp32onnx" ;;
  esac
}

plan() {  # system: stops at the first failure
  local s=$1 f u
  f=$(flags "$s")
  for u in 1 5 10 20 40; do
    run "bqg_${s}_u$u" $f --workload steady --users $u --duration 60 --repeat 3 || return 1
  done
  run "bqg_${s}_burst" $f --workload burst --repeat 3 || return 1
  run "bqg_${s}_u20_cpu1" $f --workload steady --users 20 --duration 60 --repeat 3 --cpus 1 || return 1
}

case "${1:-}" in
  build)
    docker image inspect ragbench:latest >/dev/null || { echo "ragbench:latest not found"; exit 1; }
    logged build_torch docker build -f Dockerfile.bqg-torch -t ragbench-bqg-torch . &&
    logged build_int8 docker build --progress=plain -f Dockerfile.bqg -t ragbench-bqg-int8 . &&
    logged build_fp32 docker build --progress=plain -f Dockerfile.bqg --build-arg ONNX_FILE=minilm_fp32.onnx -t ragbench-bqg-fp32 . ;;
  smoke)
    for s in base A B AB fp32; do run "smoke_$s" $(flags $s) --workload steady --users 5 --duration 15 --repeat 1; done
    "$PY" bench/check_smoke.py | tee results/_logs/smoke_check.txt
    [ "${PIPESTATUS[0]}" = 0 ] || FAILED=1 ;;
  recheck) run rd_u20_recheck --guard ragdefender --workload steady --users 20 --duration 60 --repeat 1 ;;
  A|B|AB|fp32) plan "$1" ;;
  startup) logged startup "$PY" bench/measure_startup_bqg.py --repeat 5 ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
[ $FAILED = 0 ] && echo "OK: $1" || { echo "FAILED: $1"; exit 1; }
