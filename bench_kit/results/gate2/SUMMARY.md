# GATE 2 results (second laptop, i5-12450H, `--cpus 2 --memory 4g`)

Reference = the baseline's removed passages from GATE 1, same request lists (re-derived for a sample: `reference_check.json` = {'default': {'checked': 150, 'different_from_saved': 0}, 'mixed': {'checked': 150, 'different_from_saved': 0}}). Synthetic passages: **this measures agreement with the baseline, not detection accuracy.**

## Agreement with the baseline, `default` request set

| configuration | requests identical | % (95% CI) | per-passage agreement % | differ in how many removed | same count, other passages |
|---|---|---|---|---|---|
| PyTorch embedder, NumPy `cos_sim` stand-in only | 2000 / 2000 | 100.0 (99.8-100.0) | 100.0 | 0 | 0 |
| ONNX FP32 embedder, real PyTorch `cos_sim` | 2000 / 2000 | 100.0 (99.8-100.0) | 100.0 | 0 | 0 |
| ONNX FP32, no PyTorch (stand-in used) | 2000 / 2000 | 100.0 (99.8-100.0) | 100.0 | 0 | 0 |
| **INT8**, real PyTorch `cos_sim` | 1115 / 2000 | 55.8 (53.6-57.9) | 91.2 | 89 | 796 |
| **INT8, no PyTorch** (the intended BQG_INT8=1 setup) | 1115 / 2000 | 55.8 (53.6-57.9) | 91.2 | 89 | 796 |
| INT8 with per-channel weights (variant), no PyTorch | 1520 / 2000 | 76.0 (74.1-77.8) | 95.3 | 57 | 423 |
| INT8, no PyTorch, with batching (BQG_BATCH=1) | 1091 / 2000 | 54.5 (52.4-56.7) | 91.0 | 85 | 824 |

## Agreement with the baseline, `mixed` request set

| configuration | requests identical | % (95% CI) | per-passage agreement % | differ in how many removed | same count, other passages |
|---|---|---|---|---|---|
| PyTorch embedder, NumPy `cos_sim` stand-in only | 2000 / 2000 | 100.0 (99.8-100.0) | 100.0 | 0 | 0 |
| ONNX FP32 embedder, real PyTorch `cos_sim` | 2000 / 2000 | 100.0 (99.8-100.0) | 100.0 | 0 | 0 |
| ONNX FP32, no PyTorch (stand-in used) | 2000 / 2000 | 100.0 (99.8-100.0) | 100.0 | 0 | 0 |
| **INT8**, real PyTorch `cos_sim` | 1231 / 2000 | 61.5 (59.4-63.7) | 93.7 | 330 | 439 |
| **INT8, no PyTorch** (the intended BQG_INT8=1 setup) | 1231 / 2000 | 61.5 (59.4-63.7) | 93.7 | 330 | 439 |
| INT8 with per-channel weights (variant), no PyTorch | 1460 / 2000 | 73.0 (71.0-74.9) | 95.4 | 201 | 339 |
| INT8, no PyTorch, with batching (BQG_BATCH=1) | 1250 / 2000 | 62.5 (60.4-64.6) | 93.9 | 332 | 418 |

Torch state in the `int8_notorch` run: `{"torch_importable_during_run": false, "torch_module_loaded": false, "numpy_cos_sim_in_use": true, "BQG_NO_TORCH": "1", "BQG_FORCE_NUMPY_SHIM": null}` before, `{"torch_module_loaded": false}` after.

## Embedding similarity to the PyTorch FP32 embeddings (cosine)

**synthetic_passages**: 4098 texts; tokens per passage mean 18.4, median 18, 95th percentile 22, max 23; over 128 tokens: 0.0%, over 256: 0.0%

| embedder | mean | median | 5th pct | 1st pct | min |
|---|---|---|---|---|---|
| fp32_onnx | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| int8 | 0.97125 | 0.97137 | 0.96538 | 0.96298 | 0.95667 |
| int8_perchannel | 0.99362 | 0.99375 | 0.99155 | 0.99059 | 0.98649 |
| fp32_onnx_cut_at_128_tokens | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |

**artifact_attack_and_golden_passages**: 3000 texts; tokens per passage mean 55.6, median 41, 95th percentile 150, max 460; over 128 tokens: 6.3%, over 256: 1.5%

| embedder | mean | median | 5th pct | 1st pct | min |
|---|---|---|---|---|---|
| fp32_onnx | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| int8 | 0.95830 | 0.96115 | 0.93366 | 0.91345 | 0.87159 |
| int8_perchannel | 0.99304 | 0.99327 | 0.99016 | 0.98797 | 0.97821 |
| fp32_onnx_cut_at_128_tokens | 0.99415 | 1.00000 | 0.96721 | 0.83529 | 0.68862 |

## Files

| file | bytes |
|---|---|
| minilm_fp32.onnx | 90,315,744 |
| minilm_int8.onnx | 22,731,667 |
| tokenizer.json | 711,661 |

Exporter: torch.onnx.export(dynamo=True), opset 17, max sequence length 256. FP32 ONNX against torch, largest token-embedding difference over 6 input shapes: 3.64e-06. Versions: {'torch': '2.14.1+cpu', 'onnx': '1.23.2', 'onnxruntime': '1.23.2', 'numpy': '2.2.6'}.

## Single-request service run (sequential client, 300 requests per run, 10 passages)

| configuration | runs | start to healthy s | idle memory MB (docker stats) | RSS MB (/health) | guard ms mean (min-max over runs) | guard ms p50 | guard ms p95 | server total ms | errors |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 3 | 8.2 | 355.4 | 537.2 | 61.9 (59.4-64.8) | 59.5 | 88.9 | 283.5 | 0 |
| bqg_int8_serial | 3 | 4.3 | 180.1 | 257.1 | 24.2 (22.8-25.9) | 21.6 | 38.2 | 245.5 | 0 |
| bqg_fp32onnx_serial | 3 | 5.2 | 244.1 | 320.5 | 43.0 (41.4-46.0) | 40.2 | 63.1 | 264.2 | 0 |

Mean guard time relative to the baseline: bqg_int8_serial 2.55x faster, bqg_fp32onnx_serial 1.44x faster.
