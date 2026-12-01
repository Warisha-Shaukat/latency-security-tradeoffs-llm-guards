Cells are the mean over 3 runs (min-max). Each run: 200 `defend()` calls per size, mean per call.

## Stage times, ms per `defend()` call

| stage | n=5 | n=10 | n=20 | n=50 |
|---|---|---|---|---|
| Embedding: transformer forward | 19.77 (16.84-25.31) | 34.84 (30.20-43.68) | 74.47 (69.66-83.62) | 173.87 (163.47-193.72) |
| Embedding: tokenization | 0.66 (0.59-0.79) | 0.99 (0.89-1.21) | 1.65 (1.59-1.78) | 3.82 (3.65-4.17) |
| Embedding: other encode() work | 1.28 (1.14-1.55) | 1.28 (1.14-1.52) | 1.48 (1.38-1.64) | 1.49 (1.42-1.61) |
| Agglomerative clustering (+ tensor to numpy) | 0.69 (0.60-0.88) | 0.73 (0.63-0.89) | 0.81 (0.73-0.90) | 0.97 (0.91-1.07) |
| TF-IDF term vote (`_n_tfidf`, uses pandas) | 2.61 (2.26-3.30) | 2.78 (2.43-3.42) | 2.79 (2.64-3.01) | 3.54 (3.37-3.85) |
| Stage 2: cosine matrix + pair loop | 0.26 (0.20-0.36) | 0.36 (0.30-0.47) | 0.71 (0.66-0.79) | 3.14 (2.97-3.39) |
| Stage 2: frequency score and ranking | 0.02 (0.01-0.02) | 0.02 (0.02-0.02) | 0.02 (0.02-0.02) | 0.03 (0.03-0.04) |
| Rest of defend() | 0.03 (0.03-0.04) | 0.03 (0.03-0.04) | 0.03 (0.03-0.04) | 0.06 (0.04-0.09) |
| **Total (instrumented)** | 25.32 (21.68-32.25) | 41.03 (35.65-51.26) | 81.97 (76.70-91.80) | 186.91 (175.86-207.94) |
| Total without instrumentation | 25.35 (21.53-32.86) | 40.44 (35.76-49.55) | 80.36 (76.82-86.77) | 192.95 (176.91-224.41) |

## Share of total, %

| stage | n=5 | n=10 | n=20 | n=50 |
|---|---|---|---|---|
| **All embedding** | 85.7 (85.6-85.8) | 90.4 (90.4-90.5) | 94.7 (94.5-94.8) | 95.9 (95.8-95.9) |
| Embedding: transformer forward | 78.0 (77.7-78.5) | 84.9 (84.7-85.2) | 90.8 (90.6-91.1) | 93.0 (92.9-93.2) |
| Embedding: tokenization | 2.6 (2.5-2.7) | 2.4 (2.4-2.5) | 2.0 (1.9-2.1) | 2.0 (2.0-2.1) |
| Embedding: other encode() work | 5.1 (4.8-5.2) | 3.1 (3.0-3.2) | 1.8 (1.8-1.9) | 0.8 (0.8-0.8) |
| Agglomerative clustering (+ tensor to numpy) | 2.7 (2.7-2.8) | 1.8 (1.7-1.8) | 1.0 (0.9-1.0) | 0.5 (0.5-0.5) |
| TF-IDF term vote (`_n_tfidf`, uses pandas) | 10.3 (10.2-10.4) | 6.8 (6.7-6.8) | 3.4 (3.3-3.5) | 1.9 (1.9-1.9) |
| Stage 2: cosine matrix + pair loop | 1.0 (0.9-1.1) | 0.9 (0.8-0.9) | 0.9 (0.9-0.9) | 1.7 (1.6-1.7) |
| Stage 2: frequency score and ranking | 0.1 (0.1-0.1) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) |
| Rest of defend() | 0.1 (0.1-0.1) | 0.1 (0.1-0.1) | 0.0 (0.0-0.0) | 0.0 (0.0-0.0) |

## One `encode()` call by number of texts (p50)

| texts in one call | ms per call | ms per text |
|---|---|---|
| 1 | 8.37 (7.86-9.36) | 8.37 (7.86-9.36) |
| 5 | 19.97 (19.02-21.69) | 3.99 (3.80-4.34) |
| 10 | 32.78 (31.43-35.43) | 3.28 (3.14-3.54) |
| 20 | 61.74 (58.90-66.99) | 3.09 (2.94-3.35) |
| 40 | 131.07 (121.17-149.88) | 3.28 (3.03-3.75) |
| 80 | 256.65 (237.79-270.15) | 3.21 (2.97-3.38) |

## Calculated: encode time saved per request by batching requests together

| passages per request | requests per batch | alone, ms | in the shared batch, ms per request | saved, % of encode | saved, % of whole `defend()` |
|---|---|---|---|---|---|
| 5 | 8 | 19.97 (19.02-21.69) | 16.38 (15.15-18.74) | 18.1 (13.6-20.5) | 15.0 (9.1-18.1) |
| 10 | 8 | 32.78 (31.43-35.43) | 32.08 (29.72-33.77) | 2.0 (-4.0-5.4) | 1.5 (-3.5-4.8) |
| 20 | 4 | 61.74 (58.90-66.99) | 64.16 (59.45-67.54) | -4.1 (-10.4--0.8) | -3.1 (-8.0--0.6) |

## Calculated: HYPOTHETICAL guard time if only the transformer forward pass became k times faster

k is not measured here; this is arithmetic on the stage times.

| passages | time outside forward, ms | k=1.5 | k=2 | k=3 |
|---|---|---|---|---|
| 5 | 5.55 (4.84-6.95) | 18.73 (16.06-23.82) | 15.43 (13.26-19.60) | 12.14 (10.45-15.38) |
| 10 | 6.19 (5.45-7.58) | 29.42 (25.58-36.70) | 23.61 (20.55-29.42) | 17.81 (15.51-22.14) |
| 20 | 7.50 (7.04-8.18) | 57.15 (53.48-63.93) | 44.74 (41.87-49.99) | 32.32 (30.26-36.06) |
| 50 | 13.04 (12.39-14.22) | 128.95 (121.37-143.37) | 99.98 (94.13-111.08) | 71.00 (66.88-78.79) |

## Checks

| passages | N_adv requested | mean removed | tokens per passage, mean / max | decisions differing, instrumented vs plain |
|---|---|---|---|---|
| 5 | 3 | 1.93 | 15.1 / 19 | 0 of 600 |
| 10 | 3 | 2.98 | 14.8 / 19 | 0 of 600 |
| 20 | 3 | 3.51 | 16.5 / 23 | 0 of 600 |
| 50 | 3 | 6.83 | 17.7 / 23 | 0 of 600 |

Timers that never fired: none

## Environment (run 1)

```json
{
  "python": "3.10.22",
  "ragdefender": "0.2.0",
  "torch": "2.14.1+cpu",
  "sentence-transformers": "6.3.0",
  "transformers": "5.20.2",
  "tokenizers": "0.23.3",
  "scikit-learn": "1.7.2",
  "scipy": "1.15.3",
  "numpy": "2.2.6",
  "pandas": "2.3.3",
  "embedder_modules": [
    "Transformer",
    "Pooling",
    "Normalize"
  ],
  "max_seq_length": 256,
  "embedder_name": "sentence-transformers/all-MiniLM-L6-v2",
  "torch_num_threads": 2,
  "os_cpu_count": 12,
  "OMP_NUM_THREADS": "2",
  "threadpools": [
    {
      "internal_api": "openblas",
      "num_threads": 2
    },
    {
      "internal_api": "openmp",
      "num_threads": 2
    },
    {
      "internal_api": "openblas",
      "num_threads": 2
    },
    {
      "internal_api": "openmp",
      "num_threads": 2
    }
  ]
}
```
