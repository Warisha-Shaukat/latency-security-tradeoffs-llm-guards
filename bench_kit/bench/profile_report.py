"""Turn results/profile/run*/summary.json into results/profile/TABLES.md (standard library only).

Usage (from the kit root):  python bench/profile_report.py
"""
import json
import statistics as st
from pathlib import Path

PROF = Path(__file__).resolve().parent.parent / "results" / "profile"

# (label, stage keys). Groups are disjoint and cover the whole defend() call.
GROUPS = [
    ("Embedding: transformer forward", ["forward"]),
    ("Embedding: tokenization", ["tokenize"]),
    ("Embedding: other encode() work", ["encode_other"]),
    ("Agglomerative clustering (+ tensor to numpy)", ["agglomerative", "stage1_other"]),
    ("TF-IDF term vote (`_n_tfidf`, uses pandas)", ["tfidf"]),
    ("Stage 2: cosine matrix + pair loop", ["top_pairs"]),
    ("Stage 2: frequency score and ranking", ["stage2_other"]),
    ("Rest of defend()", ["defend_other"]),
]
EMBED = ["forward", "tokenize", "encode_other"]


def main():
    runs = [json.loads(p.read_text()) for p in sorted(PROF.glob("run*/summary.json"))]
    sizes = list(runs[0]["sizes"])

    def over_runs(fn, nd=2):
        v = [fn(r) for r in runs]
        return f"{st.mean(v):.{nd}f} ({min(v):.{nd}f}-{max(v):.{nd}f})"

    def stage(n, keys):
        return lambda r: sum(r["sizes"][n]["stages_ms_mean"][k] for k in keys)

    def share(n, keys):
        return lambda r: 100 * stage(n, keys)(r) / r["sizes"][n]["stages_ms_mean"]["total"]

    out = [f"Cells are the mean over {len(runs)} runs (min-max). Each run: "
           f"{runs[0]['sizes'][sizes[0]]['iters']} `defend()` calls per size, mean per call.", "",
           "## Stage times, ms per `defend()` call", "",
           "| stage | " + " | ".join(f"n={n}" for n in sizes) + " |",
           "|---|" + "---|" * len(sizes)]
    for label, keys in GROUPS:
        out.append(f"| {label} | " + " | ".join(over_runs(stage(n, keys)) for n in sizes) + " |")
    out.append("| **Total (instrumented)** | " + " | ".join(over_runs(stage(n, ["total"])) for n in sizes) + " |")
    out.append("| Total without instrumentation | " + " | ".join(
        over_runs(lambda r, n=n: r["sizes"][n]["plain_total_ms"]["mean"]) for n in sizes) + " |")

    out += ["", "## Share of total, %", "",
            "| stage | " + " | ".join(f"n={n}" for n in sizes) + " |",
            "|---|" + "---|" * len(sizes)]
    out.append("| **All embedding** | " + " | ".join(over_runs(share(n, EMBED), 1) for n in sizes) + " |")
    for label, keys in GROUPS:
        out.append(f"| {label} | " + " | ".join(over_runs(share(n, keys), 1) for n in sizes) + " |")

    out += ["", "## One `encode()` call by number of texts (p50)", "",
            "| texts in one call | ms per call | ms per text |", "|---|---|---|"]
    for b in runs[0]["encode_scaling"]:
        out.append(f"| {b} | " + over_runs(lambda r: r["encode_scaling"][b]["p50_ms"]) + " | "
                   + over_runs(lambda r: r["encode_scaling"][b]["p50_ms_per_text"]) + " |")

    # Calculated from the encode() timings above: cost per request if several requests share one forward pass.
    out += ["", "## Calculated: encode time saved per request by batching requests together", "",
            "| passages per request | requests per batch | alone, ms | in the shared batch, ms per request | "
            "saved, % of encode | saved, % of whole `defend()` |", "|---|---|---|---|---|---|"]
    for p, big in [("5", "40"), ("10", "80"), ("20", "80")]:
        k = int(big) // int(p)
        alone = lambda r: r["encode_scaling"][p]["p50_ms"]
        shared = lambda r: r["encode_scaling"][big]["p50_ms"] / k
        total = lambda r: r["sizes"][p]["stages_ms_mean"]["total"]
        out.append(f"| {p} | {k} | {over_runs(alone)} | {over_runs(shared)} | "
                   + over_runs(lambda r: 100 * (alone(r) - shared(r)) / alone(r), 1) + " | "
                   + over_runs(lambda r: 100 * (alone(r) - shared(r)) / total(r), 1) + " |")

    out += ["", "## Calculated: HYPOTHETICAL guard time if only the transformer forward pass became k times faster", "",
            "k is not measured here; this is arithmetic on the stage times.", "",
            "| passages | time outside forward, ms | k=1.5 | k=2 | k=3 |", "|---|---|---|---|---|"]
    for n in sizes:
        rest = lambda r: stage(n, ["total"])(r) - stage(n, ["forward"])(r)
        out.append(f"| {n} | {over_runs(rest)} | " + " | ".join(
            over_runs(lambda r, k=k: rest(r) + stage(n, ["forward"])(r) / k) for k in (1.5, 2, 3)) + " |")

    out += ["", "## Checks", "",
            "| passages | N_adv requested | mean removed | tokens per passage, mean / max | "
            "decisions differing, instrumented vs plain |", "|---|---|---|---|---|"]
    for n in sizes:
        s = runs[0]["sizes"][n]
        mism = sum(r["sizes"][n]["decision_mismatch_instrumented_vs_plain"] for r in runs)
        out.append(f"| {n} | {s['n_adv']} | {s['mean_removed']:.2f} | {s['tokens_per_passage']['mean']:.1f} / "
                   f"{s['tokens_per_passage']['max']} | {mism} of {sum(r['sizes'][n]['iters'] for r in runs)} |")
    problems = [p for r in runs for p in r["stage_split_problems"]]
    out += ["", f"Timers that never fired: {problems or 'none'}", "", "## Environment (run 1)", "", "```json",
            json.dumps(runs[0]["env"], indent=2), "```", ""]
    (PROF / "TABLES.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
