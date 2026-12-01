# Bench kit run notes (2026-11-30)

## Setup (for the paper's setup section)
- Laptop: Lenovo 83F0 (Legion-class), Intel Core Ultra 7 255HX, 32 GB RAM, Windows 11 Home 10.0.26200, on AC power.
- Docker Desktop 29.9.2 (WSL2 backend, kernel 6.18.58.1-microsoft-standard-WSL2; VM sees 20 CPUs, 15.3 GiB).
- Container defaults (run_experiment.py): `--cpus 2 --memory 4g`, one uvicorn worker, `OMP_NUM_THREADS=2`, `GUARD_LOCK=1`.
- Image: python:3.10-slim, torch 2.14.1+cpu, transformers 5.20.2, sentence-transformers 6.3.0, scikit-learn 1.7.2,
  numpy 2.2.6, RAGDefender 0.2.0 at commit ba2a17efba165d45409114df2d70b030ade1e1b8, default embedder, task_type single_hop.
  Full list: `_logs/pip_freeze_image.txt`.
- Load generator (host): Python 3.12.1, Locust 2.47.0; think time uniform 50-150 ms (Z = 100 ms).
- Simulated retrieval 20 ms, simulated LLM 200 ms, synthetic passages (10 per request, 3 poisoned) unless stated.

## What was run
Exact commands with start/end timestamps: `_logs/commands.txt` (driver: `run_all.sh`). All 19 configurations x 3 repeats
finished with locust rc=0 and **0 failed requests**. No OOM kills (including `--memory 1g`).
Start time / idle memory / image size: `bench/measure_startup.py --repeat 5` -> `startup/summary.md`.
Derived numbers (g, 1/g, R = N*g - Z, p99 ratio, queue share, p95 hand check): `bench/derive.py` -> `DERIVED.md`.
Per-run tables: `SUMMARY.md`.

## Problems encountered
1. Docker Desktop was not running (`failed to connect to the docker API`) -> started Docker Desktop.
2. First `docker build` failed at the last step (pre-download embedder):
   `ValueError: empty vocabulary; perhaps the documents only contain stop words`, raised in
   `ragdefender/grouping/clustering.py::_n_tfidf` (sklearn TfidfVectorizer). The Dockerfile's warm-up passages
   `'a b c','a b d','x y z'` contain only 1-character tokens, which the default token pattern drops.
   Fix: replaced them with three real sentences. Build-time check only; no timed code changed; version pin unchanged.
   Original Dockerfile: `_logs/Dockerfile.original`. Also logged in `docs/TROUBLESHOOTING.md`.
3. Slow network: first build took ~55 min (mostly pip downloads at 30-60 kB/s). Not a benchmark issue.

## Caveats to state
- `rd_u20_nolock_EXPERIMENT` uses `--guard-lock 0`; RAGDefender thread safety is NOT verified. Report as an experiment only.
- The `adv removed` / `benign removed` columns come from synthetic passages: timing study only, not detection accuracy.
- The "none" runs used the full image (RAGDefender installed but not loaded); `ragbench-light` is used only for image size
  and start time.
- The laptop was not otherwise isolated (normal desktop session); repeats agree closely (see min-max in SUMMARY.md).
