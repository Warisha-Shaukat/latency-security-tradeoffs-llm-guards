"""Phase 0: where does RAGDefender guard time go? Runs INSIDE the baseline image; changes nothing in the service.

Stages are timed by wrapping functions in this process only. The installed package is not modified.

Run from the kit root (same container limits as the benchmarks):
  docker run --rm --cpus 2 --memory 4g -v "<kit>:/kit" -w /app -e PYTHONPATH=/app ragbench \
      python /kit/bench/profile_guard.py --out /kit/results/profile/run1

Writes <out>/iterations.csv (one row per defend() call), summary.json, cprofile_n<N>.txt.
"""
import argparse
import cProfile
import csv
import io
import json
import os
import platform
import pstats
import statistics as st
import time
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import sklearn.cluster
import torch

import ragdefender.identification.topk as topk_mod
from ragdefender import RAGDefender
from service.app import build_passages

now = time.perf_counter
acc = defaultdict(float)  # stage -> ms accumulated during the current defend() call


depth = defaultdict(int)  # so that a wrapped function calling its wrapped alias is not counted twice


def timed(fn, key):
    def wrapper(*a, **k):
        depth[key] += 1
        t = now()
        try:
            return fn(*a, **k)
        finally:
            depth[key] -= 1
            if depth[key] == 0:
                acc[key] += (now() - t) * 1000.0
    return wrapper


def instrument(d):
    """Wrap each stage. Returns a function that removes every wrapper."""
    model = d.embedder
    undo = []

    def patch(obj, name, key):
        had = name in vars(obj)
        old = getattr(obj, name)
        setattr(obj, name, timed(old, key))
        undo.append((lambda: setattr(obj, name, old)) if had else (lambda: delattr(obj, name)))

    patch(model, "encode", "encode")
    for tok_name in ("preprocess", "tokenize"):  # name differs between sentence-transformers versions
        if hasattr(type(model), tok_name):
            patch(model, tok_name, "tokenize")
    patch(d._clustering, "estimate_n_adv", "stage1")
    patch(d._clustering, "_n_tfidf", "tfidf")
    patch(sklearn.cluster.AgglomerativeClustering, "fit", "agglomerative")
    patch(d._identify, "select", "stage2")
    patch(topk_mod, "top_similar_pairs", "top_pairs")

    # encode() may call self.forward() directly (skipping module hooks), so wrap forward itself.
    patch(model, "forward", "forward")
    return lambda: [u() for u in reversed(undo)]


# Reported stages. They are disjoint and add up to total.
STAGES = ["tokenize", "forward", "encode_other", "agglomerative", "tfidf", "stage1_other",
          "top_pairs", "stage2_other", "defend_other"]


def split(total):
    r = dict(acc)
    g = lambda k: r.get(k, 0.0)
    out = {
        "tokenize": g("tokenize"),
        "forward": g("forward"),
        "encode_other": g("encode") - g("tokenize") - g("forward"),
        "agglomerative": g("agglomerative"),
        "tfidf": g("tfidf"),
        "stage1_other": g("stage1") - g("agglomerative") - g("tfidf"),
        "top_pairs": g("top_pairs"),
        "stage2_other": g("stage2") - g("top_pairs"),
        "defend_other": total - g("encode") - g("stage1") - g("stage2"),
    }
    out["total"] = total
    return out


def call(d, n, n_adv, seed):
    q, texts, _ = build_passages(n, n_adv, seed)
    t = now()
    _, removed = d.defend(q, texts, return_indices=True)
    return (now() - t) * 1000.0, removed


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--sizes", default="5,10,20,50")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = RAGDefender(task_type="single_hop")
    model = d.embedder
    # n_adv keeps the harness ratio used for the baseline (3 of 10 by default in run_experiment.py).
    n_adv_for = lambda n: min(3, n)

    summary = {"sizes": {}, "env": {}}
    rows = []
    for n in [int(x) for x in a.sizes.split(",")]:
        n_adv = n_adv_for(n)
        for s in range(a.warmup):
            call(d, n, n_adv, 10_000 + s)

        # 1) untouched code: reference total, to show the wrappers do not distort the timing
        plain, plain_removed = [], []
        for s in range(a.iters):
            ms, rem = call(d, n, n_adv, s)
            plain.append(ms)
            plain_removed.append(list(rem))

        # 2) instrumented, same seeds
        restore = instrument(d)
        stage_rows, mismatch, n_removed = [], 0, []
        try:
            for s in range(a.iters):
                acc.clear()
                ms, rem = call(d, n, n_adv, s)
                r = split(ms)
                stage_rows.append(r)
                n_removed.append(len(rem))
                mismatch += list(rem) != plain_removed[s]
                rows.append({"n_passages": n, "n_adv": n_adv, "seed": s, **{k: round(v, 5) for k, v in r.items()}})
        finally:
            restore()

        # 3) cProfile on untouched code
        pr = cProfile.Profile()
        pr.enable()
        for s in range(a.iters):
            call(d, n, n_adv, s)
        pr.disable()
        buf = io.StringIO()
        stats = pstats.Stats(pr, stream=buf)
        stats.sort_stats("cumulative").print_stats(40)
        stats.sort_stats("tottime").print_stats(25)
        (out / f"cprofile_n{n}.txt").write_text(buf.getvalue())

        tok = [len(model.tokenizer(t, truncation=False)["input_ids"])
               for s in range(a.iters) for t in build_passages(n, n_adv, s)[1]]
        summary["sizes"][str(n)] = {
            "n_adv": n_adv,
            "iters": a.iters,
            "plain_total_ms": {"mean": st.mean(plain), "p50": pct(plain, 50), "p95": pct(plain, 95)},
            "stages_ms_mean": {k: st.mean(r[k] for r in stage_rows) for k in STAGES + ["total"]},
            "stages_ms_p50": {k: pct([r[k] for r in stage_rows], 50) for k in STAGES + ["total"]},
            "decision_mismatch_instrumented_vs_plain": mismatch,
            "mean_removed": st.mean(n_removed),
            "tokens_per_passage": {"mean": st.mean(tok), "max": max(tok)},
        }

    # How does one encode() call scale with the number of texts? (upper bound on what batching can buy)
    scale = {}
    pool = [t for s in range(200) for t in build_passages(10, 3, s)[1]]
    for b in [1, 5, 10, 20, 40, 80]:
        for _ in range(5):
            model.encode(pool[:b], convert_to_tensor=True, batch_size=max(b, 1))
        ts = []
        for i in range(60):
            chunk = pool[(i * b) % (len(pool) - b):][:b]
            t = now()
            model.encode(chunk, convert_to_tensor=True, batch_size=b)
            ts.append((now() - t) * 1000.0)
        scale[str(b)] = {"p50_ms": pct(ts, 50), "mean_ms": st.mean(ts), "p50_ms_per_text": pct(ts, 50) / b}
    summary["encode_scaling"] = scale
    summary["stage_split_problems"] = [
        f"n={n}: '{k}' timer never fired" for n, s in summary["sizes"].items()
        for k in ("tokenize", "forward", "agglomerative", "tfidf", "top_pairs")
        if s["stages_ms_mean"][k] <= 0]

    env = summary["env"]
    env["python"] = platform.python_version()
    for pkg in ["ragdefender", "torch", "sentence-transformers", "transformers", "tokenizers",
                "scikit-learn", "scipy", "numpy", "pandas"]:
        env[pkg] = version(pkg)
    try:  # attribute names differ between versions; never lose a finished run over metadata
        env["embedder_modules"] = [type(m).__name__ for m in model]
        env["max_seq_length"] = model.max_seq_length
        inner = getattr(model[0], "auto_model", None) or model[0].model
        env["embedder_name"] = inner.config._name_or_path
    except Exception as e:
        env["embedder_info_error"] = repr(e)
    env["torch_num_threads"] = torch.get_num_threads()
    env["os_cpu_count"] = os.cpu_count()
    env["OMP_NUM_THREADS"] = os.getenv("OMP_NUM_THREADS")
    try:
        from threadpoolctl import threadpool_info
        env["threadpools"] = [{k: p[k] for k in ("internal_api", "num_threads")} for p in threadpool_info()]
    except Exception as e:
        env["threadpools"] = repr(e)

    with open(out / "iterations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
