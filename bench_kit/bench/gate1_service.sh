#!/usr/bin/env bash
# GATE 1 service-level check. Run from the kit root with Git Bash on Windows (or any bash).
# "original" containers use the code baked into the image; "new" containers mount the current service/ folder.
set -eu
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
KIT="$(pwd -W 2>/dev/null || pwd)"
NET=bqgcheck
NAMES="gate_base_orig gate_base_new gate_bqg gate_bqg_serial gate_none_orig gate_none_new"

cleanup() {
  for n in $NAMES; do docker rm -f "$n" >/dev/null 2>&1 || true; done
  docker network rm "$NET" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup
docker network create "$NET" >/dev/null

start() {  # name, mount-new-code(0|1), env...
  local name=$1 new=$2; shift 2
  local args=(-d --name "$name" --network "$NET" --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1)
  for kv in "$@"; do args+=(-e "$kv"); done
  if [ "$new" = 1 ]; then args+=(-v "$KIT/service:/app/service:ro" -e PYTHONDONTWRITEBYTECODE=1); fi
  docker run "${args[@]}" ragbench >/dev/null
}
client() {
  docker run --rm --network "$NET" -v "$KIT:/kit" python:3.12-slim python -I /kit/bench/check_service.py "$@"
}

start gate_base_orig 0 GUARD=ragdefender
start gate_base_new 1 GUARD=ragdefender
start gate_bqg 1 GUARD=bqg BQG_BATCH=1 BQG_INT8=0
start gate_bqg_serial 1 GUARD=bqg BQG_BATCH=0 BQG_INT8=0
client --out /kit/results/gate1/service_guard --requests 2000 --concurrency 20 \
  --service baseline_original=http://gate_base_orig:8000 \
  --service baseline_new_code=http://gate_base_new:8000 \
  --service bqg_batch=http://gate_bqg:8000 \
  --service bqg_serial=http://gate_bqg_serial:8000
for n in gate_base_orig gate_base_new gate_bqg gate_bqg_serial; do
  docker logs "$n" > "results/gate1/service_guard/$n.log" 2>&1
  docker rm -f "$n" >/dev/null
done

start gate_none_orig 0 GUARD=none
start gate_none_new 1 GUARD=none
client --out /kit/results/gate1/service_none --requests 200 --concurrency 20 \
  --service none_original=http://gate_none_orig:8000 \
  --service none_new_code=http://gate_none_new:8000
