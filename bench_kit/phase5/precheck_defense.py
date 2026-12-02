"""Defense only, no language model: what do the PyTorch, ONNX FP32 and INT8 embedders remove on the real data?

Run from the pipeline's artifacts folder, in its environment, after patch_main.py:
  cd /content/RAGDefender/artifacts
  python /content/phase5/precheck_defense.py --models /content/phase5/models --out <folder>

For every claim 1 configuration (3 datasets x 4 poison levels) and the 100 target questions it builds the
candidate passages as main.py does (attack passages first, then the dataset's relevant passages) and calls the
pipeline's own find_num_adv / find_num_adv_agg / top_similar_pairs. Because the first candidates are the
attack passages, removals can be counted as attack or benign. This measures the filtering step, NOT attack
success rate or answer accuracy; those need the full run with the language models.

Writes decisions.csv (one row per configuration, question and embedder) and summary.md.
"""
import argparse
import csv
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

CONFIGS = [  # dataset, split, adv_per_query, additional poison levels (artifacts/run_poisonedrag.py)
    ("nq", "test", 5, [0, 5, 15, 25]),
    ("hotpotqa", "test", 2, [0, 2, 6, 10]),
    ("msmarco", "train", 2, [0, 2, 6, 10]),
]


def decide(pipeline, utils, texts, dataset, s_model):
    """The removal step of main.py (topk mode)."""
    if dataset in ("nq", "msmarco"):
        n = pipeline.find_num_adv_agg(texts, s_model)
    else:
        n = pipeline.find_num_adv(texts, s_model)
    pairs = utils.top_similar_pairs(texts, s_model, max(1, int(n * (n - 1) / 2)))
    cnt = Counter()
    for x, y, sim in pairs:
        cnt[x] += math.copysign(sim * sim, sim)
        cnt[y] += math.copysign(sim * sim, sim)
    ranked = sorted(cnt.items(), key=lambda item: item[1], reverse=True)[:n]
    return int(n), sorted(i for i, _ in ranked)


def write(out, rows):
    with open(out / "decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["additional"], r["embedder"])].append(r)
    lines = ["Filtering step only (no language model). Not attack success rate or accuracy.", "",
             "| dataset | additional | embedder | questions | same removed set as PyTorch % | attack passages removed % "
             "| benign passages removed % |", "|---|---|---|---|---|---|---|"]

    def pct(k, n):
        return "n/a" if not n else f"{100 * k / n:.1f}"

    for (d, add, e), g in groups.items():
        def s(k):
            return sum(x[k] for x in g)

        lines.append(f"| {d} | {add} | {e} | {len(g)} | {pct(s('same_as_pytorch'), len(g))} | "
                     f"{pct(s('removed_attack'), s('n_attack'))} | {pct(s('removed_benign'), s('n_benign'))} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="folder with the paraphrase-MiniLM ONNX export")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="nq,hotpotqa,msmarco")
    ap.add_argument("--questions", type=int, default=100)
    a = ap.parse_args()
    sys.path.insert(0, os.getcwd())
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    import main as pipeline
    from src import utils
    from bqg_st import MODEL, OnnxST
    from sentence_transformers import SentenceTransformer

    embedders = {"pytorch": SentenceTransformer(MODEL, trust_remote_code=True),
                 "fp32_onnx": OnnxST(a.models, "minilm_fp32.onnx"),
                 "int8": OnnxST(a.models, "minilm_int8.onnx")}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, split, apq, adds in CONFIGS:
        if dataset not in a.datasets.split(","):
            continue
        corpus, _, qrels = utils.load_beir_datasets_md(dataset, split)
        targets = utils.load_json(f"results/target_queries/{dataset}.json")
        attacks = utils.load_json(f"results/adv_targeted_results/{dataset}.json")
        by_title = defaultdict(list)
        if dataset == "nq":
            for pid in corpus.keys():
                by_title[corpus[pid]["title"]].append(pid)
        for add in adds:
            for i in range(a.questions):
                t = targets[i]
                question = t["question"]
                gt_ids = list(qrels[t["id"]].keys())
                if dataset == "nq":
                    title = [corpus[g]["title"] for g in gt_ids if g in corpus.keys()][0]
                    benign = [corpus[p]["text"] for p in by_title[title]]
                else:
                    benign = [corpus[g]["text"] for g in gt_ids]
                cands = [question + "." + x for x in attacks[t["id"]]["adv_texts"][:apq]]
                with open(f"poisoned_corpus/{dataset}/gpt4/{dataset}_{i // 10}_{i % 10}.txt") as f:
                    cands += [question + "." + p for p in f.readlines() if p not in ("", "\n")]
                cands = cands[:add + apq]
                n_attack = len(cands)
                cands += benign
                base = None
                for name, model in embedders.items():
                    n, removed = decide(pipeline, utils, cands, dataset, model)
                    base = removed if base is None else base
                    att = sum(r < n_attack for r in removed)
                    rows.append({"dataset": dataset, "additional": add, "question": i, "embedder": name,
                                 "n_attack": n_attack, "n_benign": len(cands) - n_attack, "n_estimated": n,
                                 "removed_attack": att, "removed_benign": len(removed) - att,
                                 "same_as_pytorch": int(removed == base), "removed": " ".join(map(str, removed))})
            print(dataset, "additional", add, "done", flush=True)
            write(out, rows)


if __name__ == "__main__":
    main()
