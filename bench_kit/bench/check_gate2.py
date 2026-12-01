"""GATE 2 decision check: how often does a BQG variant remove exactly the passages the baseline removes?

Reference decisions are the baseline's, recorded at GATE 1 in results/gate1/decisions_<set>.csv for the same
request lists (bench/check_reference.py re-derives a sample to show they are still valid).
One process per configuration, because the PyTorch switches must be set before anything is imported.

  docker run --rm --network none --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1 [-e BQG_NO_TORCH=1] \
      [-e BQG_FORCE_NUMPY_SHIM=1] -v "<kit>:/kit" -v "<kit>/service:/app/service:ro" -w /app -e PYTHONPATH=/app \
      ragbench-bqg-dev python /kit/bench/check_gate2.py --name int8_shim --onnx-file minilm_int8.onnx --batch 0

--onnx-file omitted: the PyTorch embedder (used to test the NumPy stand-in on its own).
"""
import argparse
import asyncio
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

from service.app import build_passages
from service.bqg import BQGGuard

KIT = Path(__file__).resolve().parent.parent


def load_reference(name):
    rows = []
    with open(KIT / "results" / "gate1" / f"decisions_{name}.csv") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["seed"]), int(r["n_passages"]), int(r["n_adv"]),
                         sorted(int(x) for x in r["removed_baseline"].split())))
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


async def run(guard, reqs, concurrency):
    sem = asyncio.Semaphore(concurrency)

    async def one(q, texts):
        async with sem:
            return await guard.run(q, texts)

    return await asyncio.gather(*[one(q, t) for q, t, _ in reqs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--onnx-file", default="")
    ap.add_argument("--model-dir", default="/kit/models")
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--sets", default="default,mixed")
    ap.add_argument("--out", default=str(KIT / "results" / "gate2"))
    a = ap.parse_args()
    out = Path(a.out) / a.name
    out.mkdir(parents=True, exist_ok=True)

    if a.onnx_file:
        guard = BQGGuard(batch=bool(a.batch), int8=True, model_dir=a.model_dir, onnx_file=a.onnx_file)
    else:
        guard = BQGGuard(batch=bool(a.batch), int8=False)
    state = {
        "torch_importable_during_run": sys.modules.get("torch", 1) is not None,
        "torch_module_loaded": "torch" in sys.modules and sys.modules["torch"] is not None,
        "numpy_cos_sim_in_use": "NumPy stand-in" in (getattr(sys.modules.get("sentence_transformers"), "__doc__", "") or ""),
        "BQG_NO_TORCH": os.getenv("BQG_NO_TORCH"), "BQG_FORCE_NUMPY_SHIM": os.getenv("BQG_FORCE_NUMPY_SHIM"),
    }
    summary = {"name": a.name, "settings": vars(a), "state_before": state, "sets": {}}
    for name in a.sets.split(","):
        ref = load_reference(name)
        reqs = [build_passages(n, adv, seed) for seed, n, adv, _ in ref]
        results = asyncio.run(run(guard, reqs, a.concurrency))
        exact = n_same_count = n_diff_count = diff_passages = total_passages = 0
        removed_ref = removed_got = 0
        examples = []
        with open(out / f"decisions_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "n_passages", "n_adv", "removed_baseline", "removed_variant", "equal", "batch_size"])
            for (seed, n, adv, base), r in zip(ref, results):
                got = sorted(r.removed)
                same = got == base
                exact += same
                total_passages += n
                diff_passages += len(set(base) ^ set(got))
                removed_ref += len(base)
                removed_got += len(got)
                if not same:
                    if len(got) == len(base):
                        n_same_count += 1
                    else:
                        n_diff_count += 1
                    if len(examples) < 20:
                        examples.append({"seed": seed, "n_passages": n, "baseline": base, "variant": got})
                w.writerow([seed, n, adv, " ".join(map(str, base)), " ".join(map(str, got)), int(same), r.batch_size])
        lo, hi = wilson(exact, len(ref))
        sizes = Counter(r.batch_size for r in results)
        summary["sets"][name] = {
            "requests": len(ref), "identical_removed_sets": exact,
            "identical_pct": 100 * exact / len(ref), "identical_pct_95ci": [100 * lo, 100 * hi],
            "different_requests": len(ref) - exact,
            "different_how_many_removed": n_diff_count,
            "same_number_removed_but_different_passages": n_same_count,
            "per_passage_agreement_pct": 100 * (1 - diff_passages / total_passages),
            "passages_removed_baseline": removed_ref, "passages_removed_variant": removed_got,
            "requests_by_batch_size": {str(k): sizes[k] for k in sorted(sizes)},
            "examples": examples,
        }
        print(a.name, name, json.dumps({k: v for k, v in summary["sets"][name].items() if k != "examples"}),
              flush=True)
    summary["state_after"] = {"torch_module_loaded": "torch" in sys.modules and sys.modules["torch"] is not None}
    guard.close()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
