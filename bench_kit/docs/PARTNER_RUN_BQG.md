# Running the BQG benchmarks (Phase 4)

Five systems: the baseline (already measured), **A** (batching), **B** (INT8 embedder, no PyTorch), **AB** (both) and **fp32** (unquantized ONNX embedder, no batching, no PyTorch).

## Before you start
- Same laptop as the baseline, plugged in, sleep off, other apps and containers closed.
- Do not update Docker Desktop or Windows.
- Unzip this package into a **new folder next to your `bench_kit`** (so the folders are `...\bench_kit` and `...\bench_kit_bqg`). Do not copy it over your old kit: your baseline results must stay untouched.
- Your existing `ragbench` image is used as it is. Do not rebuild it.
- The script uses the Python with Locust from `..\bench_kit\.venv`. If yours is elsewhere: `PY=/c/path/to/.venv/Scripts/python bash run_bqg.sh smoke`

## Steps (Git Bash, inside `bench_kit_bqg`)

| step | command | rough time |
|---|---|---|
| 1. build the BQG images (downloads onnxruntime and possibly the `python:3.10-slim` base) | `bash run_bqg.sh build` | depends on your connection |
| 2. smoke test | `bash run_bqg.sh smoke` | about 5 min |
| 3. baseline recheck, same day as the BQG runs | `bash run_bqg.sh recheck` | about 2 min |
| 4. system A | `bash run_bqg.sh A` | about 25 min |
| 5. system B | `bash run_bqg.sh B` | about 25 min |
| 6. system A+B | `bash run_bqg.sh AB` | about 25 min |
| 7. ONNX FP32 | `bash run_bqg.sh fp32` | about 25 min |
| 8. start time, memory, image size | `bash run_bqg.sh startup` | about 5 min |

Times are estimates based on how long your baseline runs took.

**Stop after step 2 and send me `results/_logs/smoke_check.txt` if any line says FAIL.** This is the first time these runs are done on your laptop.

Each step ends with `OK:` or `FAILED:`. If one fails, do not retry it repeatedly and do not edit the code: send me `results/_logs/` and note the problem in `docs/TROUBLESHOOTING.md`. A system stops at its first failed configuration.

## Send back
The whole `results/` folder of `bench_kit_bqg` (zip it). Include the `*.log` files.

## Notes
- The passages are synthetic. The "removed adversarial" columns are not detection accuracy.
- The BQG labels appear in `results/SUMMARY.md` of the new folder; your baseline `SUMMARY.md` is not changed.
