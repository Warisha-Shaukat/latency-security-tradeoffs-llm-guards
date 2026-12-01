"""Decision check: are the removed-index sets of BQG identical to the baseline's? Runs inside the image.

  docker run --rm --network none --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1 -v "<kit>:/kit" \
      -v "<kit>/service:/app/service:ro" -w /app -e PYTHONPATH=/app ragbench \
      python /kit/bench/check_decisions.py --out /kit/results/gate1

Two request sets of synthetic passages:
  default  10 passages, 3 adversarial (the benchmark's workload)
  mixed    5/10/20/50 passages, 0-5 adversarial
The baseline is RAGDefender.defend() one request at a time (run twice, to show it is deterministic).
BQG requests are sent concurrently through BQGGuard.run(), so that batches actually form.
"""
import argparse
import asyncio
import csv
import json
import random
from collections import Counter
from pathlib import Path

from ragdefender import RAGDefender

from service.app import build_passages
from service.bqg import BQGGuard


def request_set(name, n_requests):
    if name == "default":
        return [(seed, 10, 3) for seed in range(n_requests)]
    rng = random.Random(2026)
    out = []
    for i in range(n_requests):
        n = rng.choice((5, 10, 20, 50))
        out.append((100_000 + i, n, rng.randint(0, min(5, n))))
    return out


async def run_bqg(guard, reqs, concurrency, waves):
    sem = asyncio.Semaphore(concurrency)

    async def one(q, texts):
        async with sem:
            return await guard.run(q, texts)

    if not waves:
        return await asyncio.gather(*[one(q, t) for q, t, _ in reqs])
    # Random-sized groups, each finished before the next starts, so every batch size occurs.
    rng, results, i = random.Random(7), [], 0
    while i < len(reqs):
        k = rng.randint(1, concurrency)
        results += await asyncio.gather(*[one(q, t) for q, t, _ in reqs[i:i + k]])
        i += k
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--window-ms", type=float, default=5)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--int8", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--waves", action="store_true", help="send random-sized groups to get all batch sizes")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    baseline = RAGDefender(task_type="single_hop")
    guard = BQGGuard(batch=bool(a.batch), int8=bool(a.int8), window_ms=a.window_ms, max_batch=a.max_batch)

    # Record, for every request BQG decides, how far its embeddings are from the baseline's.
    reference, diffs = {}, {}
    original_decide = guard.backend.decide

    def decide(query, texts, embeddings):
        key = tuple(texts)
        diffs[key] = (embeddings - reference[key]).abs().max().item()
        return original_decide(query, texts, embeddings)

    guard.backend.decide = decide
    if guard.scheduler:
        guard.scheduler._decide = decide

    summary = {"settings": vars(a), "sets": {}}
    for name in ("default", "mixed"):
        spec = request_set(name, a.requests)
        reqs = [build_passages(n, adv, seed) for seed, n, adv in spec]
        first, second = [], []
        for q, texts, _ in reqs:
            reference[tuple(texts)] = baseline.embedder.encode(texts, convert_to_tensor=True)
            first.append(sorted(int(i) for i in baseline.defend(q, texts, return_indices=True)[1]))
        for q, texts, _ in reqs:
            second.append(sorted(int(i) for i in baseline.defend(q, texts, return_indices=True)[1]))
        results = asyncio.run(run_bqg(guard, reqs, a.concurrency, a.waves))

        mismatches = []
        with open(out / f"decisions_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "n_passages", "n_adv", "removed_baseline", "removed_bqg", "equal",
                        "batch_size", "max_abs_embedding_diff"])
            for (seed, n, adv), (_, texts, _), base, r in zip(spec, reqs, first, results):
                got = sorted(r.removed)
                same = got == base
                if not same:
                    mismatches.append({"seed": seed, "n_passages": n, "n_adv": adv, "baseline": base, "bqg": got})
                w.writerow([seed, n, adv, " ".join(map(str, base)), " ".join(map(str, got)), int(same),
                            r.batch_size, f"{diffs[tuple(texts)]:.3e}"])
        sizes = Counter(r.batch_size for r in results)
        d = [diffs[tuple(t)] for _, t, _ in reqs]
        summary["sets"][name] = {
            "requests": len(reqs),
            "distinct_inputs": len({tuple(t) for _, t, _ in reqs}),
            "baseline_differs_between_its_two_runs": sum(x != y for x, y in zip(first, second)),
            "mismatches": len(mismatches),
            "mismatch_examples": mismatches[:20],
            "requests_with_something_removed": sum(bool(x) for x in first),
            "passages_removed_by_baseline": sum(map(len, first)),
            "requests_by_batch_size": {str(k): sizes[k] for k in sorted(sizes)},
            "max_abs_embedding_diff": max(d),
            "requests_with_bitwise_identical_embeddings": sum(x == 0 for x in d),
        }
        reference.clear()
        diffs.clear()
        print(name, json.dumps({k: v for k, v in summary["sets"][name].items() if k != "mismatch_examples"}),
              flush=True)
    guard.close()
    (out / "decisions_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
