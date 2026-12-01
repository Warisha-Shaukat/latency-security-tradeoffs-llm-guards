#!/usr/bin/env bash
# Runs every bench-kit experiment (BENCHKIT_INSTRUCTIONS.md section 4) one at a time.
# Every exact command is appended to results/_logs/commands.txt with start/end timestamps.
set -u
cd "$(dirname "$0")"
PY=.venv/Scripts/python
LOG=results/_logs/commands.txt
mkdir -p results/_logs

run() {
  echo "START $(date -Is) | python bench/run_experiment.py $*" | tee -a "$LOG"
  "$PY" bench/run_experiment.py "$@" > "results/_logs/$(echo "$*" | tr ' /' '__' | tr -cd 'A-Za-z0-9_.-').out" 2>&1
  rc=$?
  echo "END   $(date -Is) rc=$rc" | tee -a "$LOG"
}

# A. Steady, 20 users
run --mode docker --guard none        --workload steady --users 20 --duration 60 --repeat 3
run --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3

# B. Burst 5 -> 40 -> 5
run --mode docker --guard none        --workload burst --repeat 3
run --mode docker --guard ragdefender --workload burst --repeat 3

# C. Concurrency sweep (20 users is experiment A)
for u in 1 5 10 40; do
  run --mode docker --guard ragdefender --workload steady --users $u --duration 60 --repeat 3 --label rd_u$u
  run --mode docker --guard none        --workload steady --users $u --duration 60 --repeat 3 --label none_u$u
done

# D. Resource limits (default is --cpus 2 --memory 4g), 20 users
run --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3 --cpus 1 --label rd_u20_cpu1
run --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3 --cpus 4 --label rd_u20_cpu4
run --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3 --memory 1g --label rd_u20_mem1g

# E. Optional: passages per request (10 is experiment A) and guard lock off
for n in 5 20 50; do
  run --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3 --n-passages $n --label rd_u20_p$n
done
run --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3 --guard-lock 0 --label rd_u20_nolock_EXPERIMENT

"$PY" bench/summarize.py
echo "ALL DONE $(date -Is)" | tee -a "$LOG"
