# BQG notes: design, versions, deviations

Status: Phase 1 (component A) checked at GATE 1; Phase 2 (component B) measured at GATE 2 (see the end of this file). Phases 3-5 not started.

## What was added

| file | purpose |
|---|---|
| `service/bqg.py` | scheduler (`BatchScheduler`), embedding hand-off (`PrecomputedEmbedder`), `RagDefenderBackend`, `BQGGuard` |
| `service/app.py` | a `GUARD=bqg` branch. The diff against the original is in `results/gate1/app_py.diff`: additions plus the `if GUARD != "none"` line becoming `elif`; no other line removed |
| `tests/test_bqg.py` | 16 unit tests (standard library `unittest`) |
| `bench/check_decisions.py`, `bench/check_service.py`, `bench/gate1_service.sh` | GATE 1 checks |
| `bench/profile_guard.py`, `bench/profile_report.py` | Phase 0 |

`GUARD=ragdefender` and `GUARD=none` run the original code paths. Their responses have exactly the original keys (checked, see GATE 1).

## Design (component A)

- `submit()` puts the request on a FIFO queue and returns a `Future`; the service awaits it with `asyncio.wrap_future`, so the event loop is never blocked.
- One worker thread takes the oldest request and then collects more, up to `MAX_BATCH` requests or until `BATCH_WINDOW_MS` after that oldest request arrived. Requests already waiting are taken even when the window has passed.
- All passages of the batch go through the embedder in **one forward pass** (`batch_size` = number of passages). A batch of one request uses the baseline's own call, so its embeddings are bit-identical to the baseline's.
- The embeddings are split per request and given to the **unmodified** `RAGDefender.defend()` through its public `embedder=` argument (`PrecomputedEmbedder`, which raises if asked for other texts). `defend()` runs once per request, on that request's own passages, **on the same worker thread**, one request at a time.
- `BQG_BATCH=0`: no scheduler. One request at a time under a global lock in a worker thread (as in the baseline), so that +B can be measured without the scheduler.
- A failed embedding fails its batch; a failed `defend()` fails only its request; cancelled requests are skipped.

### Response fields for `GUARD=bqg` (extra keys only)
- `guard_ms`: shared forward pass + this request's own grouping/filtering.
- `guard_wait_ms`: all other time in the guard (queueing, batch window, waiting behind earlier requests' grouping).
- `batch_size`: requests in the shared forward pass.
- `batch_wait_ms`: part of `guard_wait_ms` spent while the worker was still collecting the batch.
- Because `guard_ms` includes the shared forward pass, it is **not** the per-request cost, so the "1 / guard time = ceiling" calculation used for the baseline does not apply to BQG.
- `locustfile.py` does not record `batch_size` and `batch_wait_ms` yet (Phase 3).

### Choices to mention in the paper
- Grouping/filtering runs on one thread, so it is serialized as in the baseline. Running it on other threads could overlap it with the next forward pass, but thread safety of the package is unverified.
- The baseline lock is not FIFO; the scheduler queue is.
- Input length stays at the library's 256 tokens (the brief's 128 cap is not used; see `docs/BQG_PROFILE.md`).

## Versions

Phase 1 added nothing. Phase 2 added (development image only, `Dockerfile.bqg-dev`): onnxruntime 1.23.2, onnx 1.23.2, onnxscript 0.7.2 and their dependencies coloredlogs 15.0.1, flatbuffers 25.12.19, humanfriendly 10.0, ml_dtypes 0.7.0, onnx-ir 1.1.0, protobuf 7.36.2 (full freeze: `results/_logs/pip_freeze_bqg_dev.txt`). The baseline Dockerfile stays as is. The image is the baseline Dockerfile: Python 3.10, torch 2.14.1+cpu, transformers 5.20.2, sentence-transformers 6.3.0, scikit-learn 1.7.2, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, ragdefender 0.2.0 at `ba2a17e`. Full list: `results/_logs/pip_freeze_image_laptop2.txt`; it differs from the benchmark laptop's image only in `opentelemetry-api` (1.45.3 against 1.45.2). Phase 2 will pin onnxruntime, onnx and export dependencies here.

## GATE 1 evidence (`results/gate1/`)

All on the second laptop (i5-12450H), `--cpus 2 --memory 4g`, `GUARD=bqg BQG_BATCH=1 BQG_INT8=0`, window 5 ms, max batch 8.

| check | result |
|---|---|
| unit tests (`unit_tests.log`) | 16 of 16 pass |
| removed-index sets, 2,000 requests of 10 passages / 3 adversarial, 20 concurrent (`decisions_default.csv`) | **0 mismatches**; every request ran in a batch of 8; embeddings bit-identical for all 2,000 |
| removed-index sets, 2,000 requests of 5/10/20/50 passages, 0-5 adversarial, 20 concurrent (`decisions_mixed.csv`) | **0 mismatches**; largest embedding difference 1.04e-7; 1,574 of 2,000 bit-identical |
| both sets again, 1,000 requests each, random-sized groups so that every batch size occurs (`waves/`) | **0 mismatches**; batch sizes 1 to 8 all occurred |
| control: baseline run twice | identical both times |
| service, 2,000 HTTP requests, original image code against `GUARD=ragdefender` with new `app.py`, `GUARD=bqg` batch, `GUARD=bqg` serial (`service_guard/`) | 0 failed; counts of kept/removed passages identical for all 2,000; baseline responses have exactly the original keys; `bqg` adds only `batch_size` and `batch_wait_ms` |
| service, `GUARD=none`, original against new code (`service_none/`) | 0 failed; same keys; identical answers |

Limits: removed indices are compared in-process; over HTTP only counts are returned. Passages are synthetic and short (at most 23 tokens), which produces few near-ties. In the HTTP run every request ran in a batch of 8, because 20 clients keep the queue full.

## Open items
- (Phase 2 is done; see below.)
- Phase 3: record `batch_size` and `batch_wait_ms` in `locustfile.py`; flags in `run_experiment.py`; thin Dockerfile layer for the final image.
- Phase 4 runs on the other laptop.

## Phase 2: component B (INT8 ONNX embedder)

Full tables: `results/gate2/SUMMARY.md`. Scripts: `bench/export_onnx.py`, `bench/check_gate2.py`, `bench/gate2_matrix.sh`, `bench/quant_quality.py`, `bench/gate2_service.sh`, `bench/gate2_report.py`.

### Design
- `service/onnx_embedder.py`: `OnnxEmbedder` = `tokenizers` (truncation at 256 tokens, the model's own limit; padding to the longest text) -> ONNX transformer -> mean pooling -> L2 normalisation, as the SentenceTransformer does. ONNX Runtime, CPU, 2 threads (`BQG_ORT_THREADS`).
- Without PyTorch the package still needs two torch-like things, supplied without touching its code: `NpEmb` (an array with `.cpu().detach().numpy()`) and a NumPy `sentence_transformers.util.cos_sim` (installed only when `sentence_transformers` cannot be imported). `multi_hop` is not supported without torch.
- `BQG_INT8=1` reads `minilm_int8.onnx` and `tokenizer.json` from `BQG_MODEL_DIR` (default `/app/models`); `BQG_ONNX_FILE` selects another file. Test switches: `BQG_NO_TORCH=1` makes `import torch` fail; `BQG_FORCE_NUMPY_SHIM=1` forces the NumPy `cos_sim`.
- Exported with the dynamo exporter. The legacy exporter wrote a graph that did not match torch (`docs/TROUBLESHOOTING.md`). `bench/export_onnx.py` refuses to write a model whose token embeddings differ from torch by more than 1e-3 on six input shapes (actual largest difference 3.6e-6).
- INT8 setting chosen before measuring: `quantize_dynamic`, QInt8, per-tensor (defaults). Per-channel was run as a labelled variant only.

### Deviations from the brief
- Input cap is the model's 256 tokens, not 128. On 3,000 artifact attack and golden passages, 6.3% exceed 128 tokens, and cutting at 128 lowers the cosine to the full-length embedding to a minimum of 0.69 (1st percentile 0.84).
- The torch-free runs used the development image with `import torch` blocked, so they show what is loaded, not the size of a built image. The PyTorch-free image itself is Phase 3.

### Results (second laptop; see SUMMARY.md for all rows)
- Decisions (removed sets identical to the baseline, default workload, 2,000 requests): NumPy `cos_sim` alone 100%; ONNX FP32 100% (with and without PyTorch); **INT8 55.8%** (per-passage 91.2%); INT8 per-channel (variant) 76.0%. Mixed-size set: 61.5% for INT8. The drop comes from INT8 quantization itself.
- Embeddings: INT8 cosine to the PyTorch FP32 embedding 0.971 mean on synthetic passages and 0.958 on artifact passages (1st percentile 0.913); per-channel 0.994 and 0.993.
- Files: FP32 ONNX 90.3 MB, INT8 22.7 MB.
- Single-request service run (300 sequential requests, 3 runs): mean guard time 61.9 ms baseline, 43.0 ms ONNX FP32 (1.44x faster), 24.2 ms INT8 (2.55x faster). Idle memory 355 MB, 244 MB and 180 MB. Start to healthy 8.2 s, 5.2 s and 4.3 s. Absolute times are higher than on the benchmark laptop (baseline 22.7 ms at one user there) because of different hardware and idle gaps between requests; use the ratios.

### Caveats
- Agreement is measured on synthetic, templated passages that are near-paraphrases of each other, and says nothing about detection accuracy. Real passages are Phase 5.
- INT8 and FP32 ONNX figures come from the development image with torch blocked, not a built torch-free image.

## Phase 3: integration (2026-12-02)

- `bench/run_experiment.py`: `--guard bqg` with `--bqg-batch`, `--bqg-int8`, `--bqg-fp32onnx` (ONNX FP32, sets `BQG_INT8=1` and `BQG_ONNX_FILE`), `--batch-window-ms`, `--max-batch`, `--image`. It stops if `/health` does not report the requested configuration. Baseline guards get the same image, environment and labels as before. New in `meta.json`: `image`.
- `bench/locustfile.py`: extra columns `batch_size`, `batch_wait_ms` (empty for the baseline). `bench/summarize.py` is unchanged (it picks up new labels by itself).
- `/health` for `GUARD=bqg` adds `bqg_embedder` and `torch_loaded`.
- Images: `Dockerfile.bqg-torch` (+A: baseline image plus current `service/`), `Dockerfile.bqg` (PyTorch-free; two stages, because uninstalling torch in a layer on `ragbench` would not shrink the image). One image per model file. Added: onnxruntime 1.23.2, coloredlogs 15.0.1, humanfriendly 10.0, flatbuffers 25.12.19, protobuf 7.36.2. Removed: torch, sentence-transformers, transformers, safetensors, sympy, mpmath, networkx. The final stage uses the `python:3.10-slim` of the build day.
- Image sizes on the second laptop (`docker image inspect`, bytes/1e6): ragbench 2163, bqg-torch 2163, bqg-int8 861, bqg-fp32 997.
- New: `run_bqg.sh`, `bench/check_smoke.py`, `bench/measure_startup_bqg.py`, `bench/gate3_checks.sh`, `tests/test_phase3.py`, `docs/PARTNER_RUN_BQG.md`.

### Checks (`results/gate3/`)
- 21 unit tests pass in `ragbench-bqg-torch`.
- +A image, 2,000 requests per set: 0 mismatches against the baseline (both sets).
- INT8 image (serial and batched) and FP32 image (serial): removed sets equal to the Phase 2 development-image runs in every row. FP32 image: 100% identical to the baseline on both sets. torch, transformers and sentence-transformers are not installed in either image.
- Smoke run of baseline, A, B, AB, fp32 through `run_experiment.py --mode local` inside the images with Locust 2.46.0, 5 users, 15 s: all PASS. Wiring only; the timings are not results. Docker mode of the runner is covered by unit tests only.

### INT8 decisions depend on batching
With INT8, batched and serial runs remove different passages in 503 of 2,000 requests (default set) and 584 of 2,000 (mixed set); the Phase 2 files show the same counts. A likely reason is that dynamic quantization derives activation scales from the whole input batch (not tested separately). So under A+B a request's decision can depend on which other requests share its batch. The PyTorch embedder with batching (+A) showed no mismatches. FP32 ONNX with batching has not been checked and is not one of the five systems.

## Phase 5 preparation (2026-12-02); the Colab runs have not been done

- The pipeline (`artifacts/main.py` at `ba2a17e`) uses `paraphrase-MiniLM-L6-v2`: mean pooling, **no** normalisation, 128 tokens. Exported with `bench/export_onnx.py --model paraphrase-MiniLM-L6-v2` into `models/paraphrase/` (same INT8 setting: dynamic, QInt8, per-tensor).
- `phase5/bqg_st.py` replaces only the embedder (`BQG_ONNX_DIR`); `phase5/patch_main.py` edits `main.py` in three places (import, embedder line, one decision log line). Grouping and filtering are the pipeline's own.
- `phase5/precheck_defense.py`: filtering step only on the real corpora, for PyTorch, ONNX FP32 and INT8.
- Local checks (`phase5/test_local.py`, `results/phase5_prep/local_checks.json`): on 1,503 texts ONNX FP32 differs from PyTorch by at most 1.4e-6; INT8 cosine mean 0.956, minimum 0.904. The patch applies to the real `main.py` and compiles. The precheck runs end to end with a **fake** corpus and stand-in modules; it has not run in the Colab environment.
- No batching across questions in this pipeline: each `encode` call holds one question's passages (in groups of 32, longest first, as SentenceTransformer does). INT8 results still depend on which passages share a group.
- Instructions: `phase5/PHASE5_COLAB.md`. Package: `bqg_phase5.zip`.
