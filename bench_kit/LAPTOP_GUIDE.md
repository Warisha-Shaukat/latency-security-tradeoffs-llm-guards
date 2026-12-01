# Service-level benchmark: run it on your laptop

**Question it answers:** what does an inline RAGDefender guard cost a containerized RAG service in tail latency (p95/p99), throughput, CPU and memory, under steady and bursty load, compared with no guard?

**Design:** FastAPI service = simulated retrieval (20 ms) → guard → simulated LLM (200 ms). Retriever and LLM are fake on purpose, so the difference between `none` and `ragdefender` is the guard's own cost. Passages are synthetic. **Use this only for timing. Detection accuracy must come from the paper's claims, not from here.**

## 0. Requirements
- Python 3.10+, Docker Desktop (running), about 5 GB free disk, 8 GB RAM or more.
- Windows: run commands in PowerShell, or WSL2. macOS/Linux: any terminal.
- Nothing needs a GPU; RAGDefender runs on CPU here.

## 1. Setup (once)
```
cd bench_kit
python -m venv .venv
# macOS/Linux:  source .venv/bin/activate        Windows:  .venv\Scripts\activate
pip install -r bench/requirements.txt
docker build -t ragbench .          # 5-15 min first time (downloads torch CPU + embedder)
```
If the build fails at a pip step, copy the full error into `docs/TROUBLESHOOTING.md` and fix it from there. Do not delete the version pin.

Light image for a harness check only (no RAGDefender): `docker build --build-arg WITH_RAGDEFENDER=0 -t ragbench .` then run with `--guard none`.

## 2. Smoke test (2 minutes, do this first)
```
docker run --rm -p 8000:8000 -e GUARD=ragdefender ragbench
```
In a second terminal:
```
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"n_passages\":10,\"n_adv\":3,\"seed\":1}"
```
Check: `/health` shows `ragdefender_version`; `/ask` returns `guard_ms` > 0 and `removed_adv` > 0 (it should remove some of the 3 poisoned passages). Stop with Ctrl+C. If `removed_adv` is always 0, the guard may not be detecting the synthetic passages. Note it, it affects only the "adv removed" column, not the timing.

## 3. Experiments
Close heavy apps, plug in the laptop, disable battery saver. Same machine and same settings for every comparison.

**A. Steady load: no guard vs RAGDefender**
```
python bench/run_experiment.py --mode docker --guard none        --workload steady --users 20 --duration 60 --repeat 3
python bench/run_experiment.py --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3
```
**B. Burst (low → 8x spike → low)**
```
python bench/run_experiment.py --mode docker --guard none        --workload burst --repeat 3
python bench/run_experiment.py --mode docker --guard ragdefender --workload burst --repeat 3
```
**C. Concurrency sweep (where does the guard saturate?)**
```
python bench/run_experiment.py --mode docker --guard ragdefender --workload steady --users 1  --duration 60 --repeat 3 --label rd_u1
python bench/run_experiment.py --mode docker --guard ragdefender --workload steady --users 5  --duration 60 --repeat 3 --label rd_u5
python bench/run_experiment.py --mode docker --guard ragdefender --workload steady --users 10 --duration 60 --repeat 3 --label rd_u10
python bench/run_experiment.py --mode docker --guard ragdefender --workload steady --users 40 --duration 60 --repeat 3 --label rd_u40
```
(repeat with `--guard none --label none_uN` for the baseline at each level)

**D. Resource limits:** add `--cpus 1`, `--cpus 4`, or `--memory 1g` (watch for OOM kills and failures) with a matching `--label`.

**E. Optional:** `--n-passages 5/10/20/50` (more passages, more guard work); `--guard-lock 0` (allow concurrent guard calls; only if you can justify thread safety, report it as an experiment, not the default); `--embedder stella` if the library supports it.

Each run takes about its duration plus 30-60 s startup. Run one configuration at a time, never in parallel.

## 4. Outputs
`results/<label>/run<k>/` has `requests.csv` (every request, exact ms), `resources.csv` (CPU % and memory, once per second), `meta.json` (all settings, versions, host), logs. `results/SUMMARY.md` is the combined table, rebuilt with `python bench/summarize.py`.

Columns: p50/p95/p99 are client-measured end to end; `guard ms` is guard compute; `queue ms` is time waiting for the guard lock (the part that blows up tail latency under concurrency); CPU % is of one core (200% = 2 cores busy).

## 5. Before you trust a number
1. Open one `requests.csv` and recompute a p95 by hand (spreadsheet `PERCENTILE`; the script uses nearest-rank so expect a tiny difference).
2. `failed` should be 0. If not, explain why (timeouts, OOM) rather than dropping them.
3. Repeats should agree. A large min-max spread means a noisy machine; rerun with other apps closed.
4. Check the first seconds of a run are not distorted: the service warms up before it reports healthy, but Docker's first run after a build can be slower.
5. Keep `meta.json` and the exact commands you used for the report.

## 6. What to say in the paper (and not)
- Say: the retriever and LLM are simulated, passages are synthetic, one worker, CPU only, laptop hardware (name it), `guard-lock` setting.
- Do not say: the guard "detects X%" from this service, or generalize to GPUs/production. The RAGDefender paper already reports speed and GPU memory in its own setup, so your contribution is service behavior under concurrent, bursty load with container limits. Confirm that against the paper's Tables before you claim a gap.

## 7. Troubleshooting
| Symptom | Fix |
|---|---|
| `docker: error during connect` | Start Docker Desktop. |
| `port is already allocated` | Stop old containers (`docker ps`, `docker stop <id>`) or pass `--port 8001`. |
| `service did not become healthy` | Read `results/<label>/run1/service.log`. First start loads the embedder; raise `--start-timeout 600`. |
| Locust import error | `pip install -r bench/requirements.txt` inside the venv. |
| Container killed (exit 137) | Out of memory. Raise `--memory` and record the finding. |
| Very noisy numbers | Close browsers, plug in power, rerun. Report the spread. |

Test status: the harness (service, Locust, monitor, summarizer, steady and burst) was run locally with `--guard none` and `--guard mock`. The Docker build and the real RAGDefender path were NOT run by the author of this kit; expect to fix small issues and log them.
