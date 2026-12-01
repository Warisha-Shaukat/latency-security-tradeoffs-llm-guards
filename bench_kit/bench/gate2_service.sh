#!/usr/bin/env bash
# GATE 2 service run: single-request guard time, idle memory and start time, baseline vs INT8 (BQG_BATCH=0).
# Run from the kit root with Git Bash. Alone on the machine; AC power.
# The INT8 container runs in the development image with `import torch` blocked (BQG_NO_TORCH=1), so its memory
# is what a PyTorch-free image would use (the memory counted is what is loaded, not what is installed).
set -u
cd "$(dirname "$0")/.."
export MSYS_NO_PATHCONV=1
K="$(pwd -W 2>/dev/null || pwd)"
OUT=results/gate2/service
REPEATS=${REPEATS:-3}
REQUESTS=${REQUESTS:-300}
mkdir -p "$OUT"
echo "config,run,start_to_healthy_s,idle_mem_mb_docker_stats,rss_mb_health,requests,guard_ms_mean,guard_ms_p50,guard_ms_p95,total_ms_mean,errors" > "$OUT/service.csv"

now() { date +%s.%N; }

measure() {  # name image extra-docker-args...
  local name=$1 image=$2 run=$3; shift 3
  docker rm -f gate2_svc >/dev/null 2>&1
  local t0 t1
  t0=$(now)
  docker run -d --rm --name gate2_svc -p 8000:8000 --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1 "$@" "$image" >/dev/null
  until curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; do
    sleep 0.1
    if awk -v a="$(now)" -v b="$t0" 'BEGIN{exit !(a-b>600)}'; then echo "not healthy" >&2; docker logs gate2_svc | tail -20; return 1; fi
  done
  t1=$(now)
  sleep 10
  local mem rss
  mem=$(docker stats --no-stream --format '{{.MemUsage}}' gate2_svc | awk '{print $1}')
  rss=$(curl -s http://127.0.0.1:8000/health | sed -E 's/.*"rss_mb":([0-9.]+).*/\1/')
  case "$mem" in *GiB) mem=$(awk -v x="${mem%GiB}" 'BEGIN{printf "%.1f", x*1024}');; *MiB) mem=${mem%MiB};; *KiB) mem=$(awk -v x="${mem%KiB}" 'BEGIN{printf "%.1f", x/1024}');; esac
  : > "$OUT/_g.txt"; : > "$OUT/_t.txt"; local errors=0
  for i in $(seq 1 "$REQUESTS"); do
    r=$(curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
        -d "{\"n_passages\":10,\"n_adv\":3,\"seed\":$i}") || r=""
    g=$(echo "$r" | sed -nE 's/.*"guard_ms":([0-9.]+).*/\1/p'); t=$(echo "$r" | sed -nE 's/.*"server_total_ms":([0-9.]+).*/\1/p')
    if [ -z "$g" ]; then errors=$((errors+1)); else echo "$g" >> "$OUT/_g.txt"; echo "$t" >> "$OUT/_t.txt"; fi
  done
  local n mean p50 p95 tmean
  n=$(wc -l < "$OUT/_g.txt")
  mean=$(awk '{s+=$1} END {printf "%.3f", s/NR}' "$OUT/_g.txt")
  p50=$(sort -n "$OUT/_g.txt" | awk '{a[NR]=$1} END {printf "%.3f", a[int((NR-1)*0.50+0.5)+1]}')
  p95=$(sort -n "$OUT/_g.txt" | awk '{a[NR]=$1} END {printf "%.3f", a[int((NR-1)*0.95+0.5)+1]}')
  tmean=$(awk '{s+=$1} END {printf "%.3f", s/NR}' "$OUT/_t.txt")
  echo "$name,$run,$(awk -v a="$t1" -v b="$t0" 'BEGIN{printf "%.2f", a-b}'),$mem,$rss,$n,$mean,$p50,$p95,$tmean,$errors" | tee -a "$OUT/service.csv"
  docker logs gate2_svc > "$OUT/${name}_run${run}.log" 2>&1
  docker stop -t 5 gate2_svc >/dev/null 2>&1
}

for run in $(seq 1 "$REPEATS"); do
  measure baseline ragbench "$run" -e GUARD=ragdefender
  measure bqg_int8_serial ragbench-bqg-dev "$run" -e GUARD=bqg -e BQG_BATCH=0 -e BQG_INT8=1 -e BQG_NO_TORCH=1 \
      -e BQG_MODEL_DIR=/models -v "$K/models:/models:ro" -v "$K/service:/app/service:ro"
  # ONNX Runtime without quantization: decisions were 100% identical to the baseline in the attribution matrix.
  measure bqg_fp32onnx_serial ragbench-bqg-dev "$run" -e GUARD=bqg -e BQG_BATCH=0 -e BQG_INT8=1 -e BQG_NO_TORCH=1 \
      -e BQG_ONNX_FILE=minilm_fp32.onnx -e BQG_MODEL_DIR=/models -v "$K/models:/models:ro" -v "$K/service:/app/service:ro"
done
rm -f "$OUT/_g.txt" "$OUT/_t.txt"
echo SERVICE_DONE
