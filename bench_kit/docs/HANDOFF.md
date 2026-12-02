# Handoff: BQG work, state at 2026-12-02 (for your next session)

Read this first, then `docs/BQG_NOTES.md`. The task brief is `C:\Users\hp\Downloads\BQG_AGENT_BRIEF.md`; read its rules (section 2) again before continuing.

## 1. Where things stand

| Phase | State | Evidence |
|---|---|---|
| 0 profile | done, GATE 0 passed | `docs/BQG_PROFILE.md`, `results/profile/` |
| 1 component A (batching) | done, GATE 1 passed | `results/gate1/`, `tests/test_bqg.py` |
| 2 component B (INT8) | done, GATE 2 reported, **waiting for your answers** (section 4) | `results/gate2/SUMMARY.md` |
| 3 integration | done; package for the partner in `Downloads/bench_kit_bqg.zip` | `docs/BQG_NOTES.md`, `results/gate3/` |
| 4 service benchmarks | not started; **runs on your partner's laptop** | |
| 5 defense quality (Colab T4) | not started | |

Nothing is committed to git. `bench_kit/` and `bench_kit_laptop2/` are untracked.

## 2. Findings so far (all from files in `bench_kit/results/`)

Baseline (your partner's laptop, 20 users): p99 510 ms against 224 ms without the guard (2.27x), 36.4 against 61.3 req/s, 87% of added latency is queueing for the guard lock. Their data was recomputed from the raw CSVs here and matched `SUMMARY.md` exactly.

Profile (this laptop, 10 passages, mean of 3 runs): the transformer forward pass is 84.9% of guard time, all embedding 90.4%, the TF-IDF vote 6.8%, clustering 1.8%.

Component A (batching): with 8 requests of 10 passages in one forward pass, the encode time per request fell by 2.0% (run range -4.0% to 5.4%), which is within noise. At 5 passages 18.1%, at 20 passages slightly worse. Not yet measured under load; every request ended up in a batch of 8 with 20 users, so each waits for a whole batch.

Component B (INT8), 2,000 synthetic requests, removed sets identical to the baseline:

| variant | identical | guard ms (single request) | idle MB |
|---|---|---|---|
| baseline | | 61.9 | 355 |
| ONNX FP32 | 100% | 43.0 (1.44x faster) | 244 |
| INT8 (chosen in advance) | 55.8% (per passage 91.2%) | 24.2 (2.55x faster) | 180 |
| INT8 per-channel (variant) | 76.0% | not timed | not measured |

The NumPy replacement for PyTorch's `cos_sim` changed no decisions (100%), and PyTorch was never loaded in the INT8 run. The agreement figures come from synthetic, near-duplicate passages and are **not** detection accuracy. 128-token cap rejected: 6.3% of real attack/golden passages exceed 128 tokens and the cosine drops to as low as 0.69; the 256-token limit is kept.

## 3. Decisions already made (do not re-ask)
- Phase 4 runs on the partner's laptop (the baseline was measured there; timings across laptops are not comparable).
- Keep 256 tokens. Keep the INT8 setting chosen before measuring (per-tensor); per-channel is a labelled variant only.
- Try to drop PyTorch with a NumPy stand-in and keep it only if decisions match (they did).
- Claims 2 and 3 (identical numbers to claim 1): **parked** by you; do not raise or use in the paper until you return to it. Start with the commit in the Colab metadata.

**Update after Phase 3:** ONNX FP32 is in Phase 4 as the fifth system. With INT8, decisions depend on batching (`docs/BQG_NOTES.md`, Phase 3). Next step is Phase 4 with `docs/PARTNER_RUN_BQG.md`; section 5's Phase 3 text and questions 1 and 3 below are settled.

## 4. Open questions waiting for you
1. Add **ONNX FP32** as a fifth Phase 4 system (about 25 more minutes on the partner's laptop)? Recommended: it is faster and gives identical decisions.
2. Time the per-channel INT8 variant (about 5 minutes) to complete the curve?
3. Ship the model files to your partner (INT8 22.7 MB + tokenizer 0.7 MB; FP32 90 MB if #1 is yes)? They cannot export them without PyTorch.
4. Paste your hypotheses H1-H7 with their criteria (needed to fill verdicts; not in any file I have).
5. Phase 5: do you have the raw claim 1 log and the Colab commit, to reuse as the baseline instead of rerunning (saves about 4-5 GPU hours, deviates from the brief)?

## 5. Next steps
Phase 3: flags `BQG_BATCH`, `BQG_INT8`, `BATCH_WINDOW_MS`, `MAX_BATCH` in `bench/run_experiment.py` (mirrored env vars); add `batch_size`, `batch_wait_ms` columns to `bench/locustfile.py`; labels in `bench/summarize.py` only; PyTorch-free Dockerfile as a thin layer on `ragbench:latest` (so the model is not downloaded again); rerun the decision checks inside it; measure image size.
Phase 4 (partner's laptop, estimate 2-2.5 h): one same-day baseline recheck, then +A, +B, +A+B (and FP32 if yes), each at 1, 5, 10, 20, 40 users (60 s, 3 repeats), burst, CPU 1 at 20 users, plus start time, idle memory, image size. See `docs/PARTNER_NEXT_STEPS.md`.
Phase 5: needs a Colab T4. The accuracy pipeline (`artifacts/main.py`) uses `paraphrase-MiniLM-L6-v2` (not the service's `all-MiniLM-L6-v2`) and its own copy of the grouping code, so the INT8 swap and the ONNX export must be done for that model. "10 seeds" in the brief is 10 repeats under seed 12.
Then `SUMMARY.md` and `DERIVED.md` for all systems, and the list of what did not work.

## 6. Environment facts that cost time
- This laptop (i5-12450H): **no usable host Python**. Windows Application Control blocks new Python builds and Locust's compiled `gevent`; nothing was done to get around it. Everything runs in Docker. The load generator cannot run here.
- Network is very slow and varies (9-243 kB/s). PyTorch download took about 2 hours.
- Git Bash: use `MSYS_NO_PATHCONV=1` and `cygpath -w` for Docker volume paths; paths with spaces need arrays/quotes; no `bc`.
- Use `-e HF_HUB_OFFLINE=1` with `--network none`, or the Hugging Face client retries for minutes.
- Docker images: `ragbench:latest` (baseline, 2,163 MB), `ragbench-bqg-dev` (adds onnxruntime 1.23.2, onnx 1.23.2, onnxscript 0.7.2). Changing `service/` in the baseline Dockerfile re-downloads the embedder, so development mounts `service/` read-only over the image.
- The `ai-hub-mongo` container (not ours) restarts with Docker; I stopped it during timing runs and restarted it.
- The RAGDefender source copy I read (pinned commit `ba2a17e`) is in a temporary folder and may be gone; re-download it from GitHub if needed.
- The repo's own `ragdefender/` folder is a toy re-implementation; it is **not** what is benchmarked (the kit installs SecAI-Lab/RAGDefender at `ba2a17e`).

## 7. Files
- `bench_kit/` = your partner's kit and results, plus the BQG work: `service/bqg.py`, `service/onnx_embedder.py`, edits to `service/app.py` (diff in `results/gate1/app_py.diff`; the only removed line is `if GUARD != "none":`), `tests/test_bqg.py`, `bench/*` (profile, checks, export, reports, matrix scripts), `Dockerfile` (baseline plus build fixes; partner's original in `results/_logs/Dockerfile.partner_baseline`), `Dockerfile.bqg-dev`, `models/` (133 MB locally; only the INT8 model, tokenizer and export info are pushed, the FP32 and per-channel files are regenerated with `bench/export_onnx.py`), `docs/`.
- `bench_kit_laptop2/` (local only, not pushed) = empty harness copy made for a run on this laptop that is not possible (Locust blocked); safe to delete. Its troubleshooting rows were copied into `bench_kit/docs/TROUBLESHOOTING.md`.
- Exact commands: `bench_kit/results/_logs/commands.txt`. Problems and fixes: `bench_kit/docs/TROUBLESHOOTING.md`.
- Before pushing: `.gitignore` has `*.log`, so service and Locust logs would be left out; keep `.venv/` out; do not push `models/minilm_fp32.onnx` unless you want a 90 MB file. `origin/main` has one new upstream commit (`docs/Reproduction.html`) that is not merged.
- Memory notes for Claude sessions: `~/.claude/projects/.../memory/` (baseline on the partner's laptop; claims 2/3 parked).

## 8. Do not claim
- Synthetic agreement or "removed adversarial" as detection accuracy.
- A batching gain at 10 passages, or any INT8 speed-up under load (only single-request ratios are measured).
- Anything in the paper that is not in a result file; BQG numbers stay out of the abstract until Phase 4 and 5 exist.
