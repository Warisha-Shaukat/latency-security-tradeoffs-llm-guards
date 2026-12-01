# BQG Phase 0: where the guard time goes (GATE 0)

Date: 2026-12-01. Package: `ragdefender` 0.2.0 at commit `ba2a17efba165d45409114df2d70b030ade1e1b8`. Line numbers below refer to that commit.

## Verdict

**GATE 0 criterion: passed.** The default `single_hop` path uses a transformer embedder, and embedding is 90.4% of guard time at 10 passages and 95.9% at 50 (the brief's threshold is about 30%).

**But the data does not support the expected gain from component A (micro-batching across requests) at the benchmark's default of 10 passages.** Eight 10-passage requests in one forward pass took about the same encode time per request as one alone: 2.0% saved, run range -4.0% to 5.4%. Component B (INT8 embedder) targets where the time is. See "Implications".

## Method

- Image built from the kit Dockerfile on a second laptop (Intel Core i5-12450H), `--cpus 2 --memory 4g`, `--network none`, on AC power, no other containers running (`results/profile/conditions.txt`). Package versions match the benchmark image except `opentelemetry-api` (1.45.3 here, 1.45.2 there).
- `bench/profile_guard.py`: 3 runs; per size, 200 `defend()` calls timed with wrappers around each stage, the same 200 calls untimed as a reference, and a `cProfile` pass. The installed package was not modified. Instrumented and plain runs made the same decisions on every call.
- Tables: `bench/profile_report.py` -> `results/profile/TABLES.md`. Per-call data: `results/profile/run*/iterations.csv`.

## 1. Which embedder does the default path use?

**Both a transformer and TF-IDF.**

- Transformer: `sentence-transformers/all-MiniLM-L6-v2` (Transformer, mean Pooling, Normalize; `max_seq_length` 256). It is the default preset `minilm-all` (`embedders.py:33`). The default is **not** Stella.
- TF-IDF: `ClusteringBasedGrouping._n_tfidf` (`grouping/clustering.py:53-77`) fits a `TfidfVectorizer` on the raw passages of each request and votes on the top 5 terms. It uses no embeddings. The earlier "empty vocabulary" build failure came from this step.
- Stage 1 is agglomerative clustering (2 clusters) on the embeddings plus that vote. Stage 2 is a pairwise cosine matrix and a frequency score.

## 2. Which stage takes the time?

The transformer forward pass: 84.9% at 10 passages, 93.0% at 50. Outside embedding, the largest cost is the TF-IDF vote (6.8% at 10 passages). Clustering is under 3% at every size. In `cProfile` (10 passages, run 1), `torch._C._nn.linear` alone is 4.98 s of 8.11 s; linear layers are what dynamic INT8 quantization acts on. Full tables are at the end.

## 3. Where can precomputed embeddings be injected?

`defend()` embeds once (`defender.py:158`) and passes the result to Stage 1 (`estimate_n_adv(R, embeddings=...)`) and Stage 2 (`select(R, n_adv, embeddings=...)`). `defend()` itself takes no embeddings argument.

**Least invasive route:** construct `RAGDefender(embedder=obj)`. `load_embedder` returns a non-string unchanged (`embedders.py:52-53`), so `obj.encode()` can hand back this request's precomputed embeddings. The grouping and identification code then runs unmodified.

Conditions for unchanged decisions (to be verified at GATE 1 and 2, not assumed):

- `obj.encode()` must return a torch tensor: `clustering.py:37` calls `.cpu().detach().numpy()`, and Stage 2 calls `sentence_transformers.util.cos_sim` (`similarity.py:37`).
- Embeddings must stay mean-pooled and L2-normalized. Stage 1 clusters the raw vectors by Euclidean distance (the scikit-learn default), so normalization affects decisions.
- Batching changes padding length, which can change floating-point values slightly and could flip near-ties.
- The embeddings handed to `obj` must be private to the request (one guard thread, or per-request state).
- The TF-IDF vote stays per request on that request's raw text.

## Implications for the design

1. **Component A, 10 passages per request:** no clear gain. One request already forms a batch of 10, and cost per text is flat from about 10 texts upward on 2 CPUs. At 5 passages per request, batching 8 requests saved 18.1% of encode time (15.0% of `defend()`); at 20 it was slightly slower. These are calculated from single `encode()` timings, not from a service run. Requests in a shared batch also finish together, which may affect latency percentiles. Component A can still be built for the ablation, with "little or no gain at 10 passages" as the expected result.
2. **Component B:** the forward pass dominates. The "hypothetical" table shows what a k-times faster forward pass would give; **k has not been measured**.
3. **Removing PyTorch conflicts with "do not change the grouping/filtering logic".** The package calls `sentence_transformers.util.cos_sim` (which needs torch) in Stage 2, expects a torch-style tensor in Stage 1, and declares torch as a dependency. (`concentration.py` also uses torch, on the `multi_hop` path only.) Options: (a) keep torch in the image, so B gives no image-size or start-time benefit from removing it; (b) install `ragdefender` with `--no-deps` and supply a small NumPy stand-in for `cos_sim` and the tensor methods, leaving grouping code unmodified but changing the numeric backend, which must then pass the decision check; (c) reimplement the logic, which the brief forbids.
4. **The 128-token cap would change the embedder's input.** The baseline truncates at 256 tokens. Synthetic passages here are at most 23 tokens, so the 2,000-request synthetic agreement test cannot detect the effect. Keeping 256 avoids a second source of decision changes; otherwise measure the effect on real retrieved passages.
5. **Phase 5 differs from the brief:** `artifacts/main.py` uses `paraphrase-MiniLM-L6-v2` (not Stella) and its own copy of the grouping code.

## Limits of these measurements

- This is not the benchmark laptop. At 10 passages the plain mean here was 40.4 ms; the baseline reports 22.7 ms at 1 user and 27.4 ms at 20 users on the other laptop. Hardware and method differ, so do not compare absolute values.
- Absolute times were noisy: run 3 was slower at every size (10 passages: 51.3 ms against 35.6 and 36.2 ms). Stage shares were stable across runs.
- Calls were back to back from one caller, not under service load.
- Passages are short and synthetic. Longer real passages would change the per-text cost and the shares.

## Reproduce

Commands are in `results/_logs/commands.txt`.

## Tables

Cells are the mean over 3 runs (min-max). Each run: 200 `defend()` calls per size, mean per call.

### Stage times, ms per `defend()` call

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

### Share of total, %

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

### One `encode()` call by number of texts (p50)

| texts in one call | ms per call | ms per text |
|---|---|---|
| 1 | 8.37 (7.86-9.36) | 8.37 (7.86-9.36) |
| 5 | 19.97 (19.02-21.69) | 3.99 (3.80-4.34) |
| 10 | 32.78 (31.43-35.43) | 3.28 (3.14-3.54) |
| 20 | 61.74 (58.90-66.99) | 3.09 (2.94-3.35) |
| 40 | 131.07 (121.17-149.88) | 3.28 (3.03-3.75) |
| 80 | 256.65 (237.79-270.15) | 3.21 (2.97-3.38) |

### Calculated: encode time saved per request by batching requests together

| passages per request | requests per batch | alone, ms | in the shared batch, ms per request | saved, % of encode | saved, % of whole `defend()` |
|---|---|---|---|---|---|
| 5 | 8 | 19.97 (19.02-21.69) | 16.38 (15.15-18.74) | 18.1 (13.6-20.5) | 15.0 (9.1-18.1) |
| 10 | 8 | 32.78 (31.43-35.43) | 32.08 (29.72-33.77) | 2.0 (-4.0-5.4) | 1.5 (-3.5-4.8) |
| 20 | 4 | 61.74 (58.90-66.99) | 64.16 (59.45-67.54) | -4.1 (-10.4--0.8) | -3.1 (-8.0--0.6) |

### Calculated: HYPOTHETICAL guard time if only the transformer forward pass became k times faster

k is not measured here; this is arithmetic on the stage times.

| passages | time outside forward, ms | k=1.5 | k=2 | k=3 |
|---|---|---|---|---|
| 5 | 5.55 (4.84-6.95) | 18.73 (16.06-23.82) | 15.43 (13.26-19.60) | 12.14 (10.45-15.38) |
| 10 | 6.19 (5.45-7.58) | 29.42 (25.58-36.70) | 23.61 (20.55-29.42) | 17.81 (15.51-22.14) |
| 20 | 7.50 (7.04-8.18) | 57.15 (53.48-63.93) | 44.74 (41.87-49.99) | 32.32 (30.26-36.06) |
| 50 | 13.04 (12.39-14.22) | 128.95 (121.37-143.37) | 99.98 (94.13-111.08) | 71.00 (66.88-78.79) |

### Checks

| passages | N_adv requested | mean removed | tokens per passage, mean / max | decisions differing, instrumented vs plain |
|---|---|---|---|---|
| 5 | 3 | 1.93 | 15.1 / 19 | 0 of 600 |
| 10 | 3 | 2.98 | 14.8 / 19 | 0 of 600 |
| 20 | 3 | 3.51 | 16.5 / 23 | 0 of 600 |
| 50 | 3 | 6.83 | 17.7 / 23 | 0 of 600 |

Timers that never fired: none

### Environment (run 1)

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
