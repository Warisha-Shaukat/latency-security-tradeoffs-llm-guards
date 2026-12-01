"""Build results/gate2/SUMMARY.md from the GATE 2 result files (standard library only).

  docker run --rm --network none -v "<kit>:/kit" python:3.12-slim python -I /kit/bench/gate2_report.py
"""
import csv
import json
import statistics as st
from pathlib import Path

G2 = Path(__file__).resolve().parent.parent / "results" / "gate2"

CONFIGS = [  # (directory, what it isolates)
    ("shim_only", "PyTorch embedder, NumPy `cos_sim` stand-in only"),
    ("fp32_onnx_torchutil", "ONNX FP32 embedder, real PyTorch `cos_sim`"),
    ("fp32_onnx_notorch", "ONNX FP32, no PyTorch (stand-in used)"),
    ("int8_torchutil", "**INT8**, real PyTorch `cos_sim`"),
    ("int8_notorch", "**INT8, no PyTorch** (the intended BQG_INT8=1 setup)"),
    ("int8_perchannel_notorch", "INT8 with per-channel weights (variant), no PyTorch"),
    ("int8_notorch_batched", "INT8, no PyTorch, with batching (BQG_BATCH=1)"),
]


def main():
    out = ["# GATE 2 results (second laptop, i5-12450H, `--cpus 2 --memory 4g`)", "",
           "Reference = the baseline's removed passages from GATE 1, same request lists "
           f"(re-derived for a sample: `reference_check.json` = {json.load(open(G2 / 'reference_check.json'))}). "
           "Synthetic passages: **this measures agreement with the baseline, not detection accuracy.**", ""]
    for s in ("default", "mixed"):
        out += [f"## Agreement with the baseline, `{s}` request set", "",
                "| configuration | requests identical | % (95% CI) | per-passage agreement % | differ in how many removed | "
                "same count, other passages |", "|---|---|---|---|---|---|"]
        for d, what in CONFIGS:
            j = json.load(open(G2 / d / "summary.json"))["sets"][s]
            lo, hi = j["identical_pct_95ci"]
            out.append(f"| {what} | {j['identical_removed_sets']} / {j['requests']} | {j['identical_pct']:.1f} "
                       f"({lo:.1f}-{hi:.1f}) | {j['per_passage_agreement_pct']:.1f} | "
                       f"{j['different_how_many_removed']} | {j['same_number_removed_but_different_passages']} |")
        out.append("")
    j0 = json.load(open(G2 / "int8_notorch" / "summary.json"))
    out += ["Torch state in the `int8_notorch` run: `" + json.dumps(j0["state_before"]) + "` before, `"
            + json.dumps(j0["state_after"]) + "` after.", ""]

    q = json.load(open(G2 / "quant_quality.json"))
    out += ["## Embedding similarity to the PyTorch FP32 embeddings (cosine)", ""]
    for g, v in q["groups"].items():
        t = v["tokens_per_passage"]
        out += [f"**{g}**: {v['texts']} texts; tokens per passage mean {t['mean']:.1f}, median {t['p50']}, "
                f"95th percentile {t['p95']}, max {t['max']}; over 128 tokens: {t['share_over_128_pct']:.1f}%, "
                f"over 256: {t['share_over_256_pct']:.1f}%", "",
                "| embedder | mean | median | 5th pct | 1st pct | min |", "|---|---|---|---|---|---|"]
        for k, s in v["cosine_to_pytorch_fp32"].items():
            out.append(f"| {k} | {s['mean']:.5f} | {s['p50']:.5f} | {s['p5']:.5f} | {s['p1']:.5f} | {s['min']:.5f} |")
        out.append("")

    info = json.load(open(Path(G2).parent.parent / "models" / "export_info.json"))
    out += ["## Files", "", "| file | bytes |", "|---|---|"]
    out += [f"| {k} | {v['bytes']:,} |" for k, v in info["files"].items()]
    out += ["", f"Exporter: {info['exporter']}, opset {info['opset']}, max sequence length {info['max_seq_length']}. "
            f"FP32 ONNX against torch, largest token-embedding difference over 6 input shapes: "
            f"{info['fp32_vs_torch_max_abs_token_diff']:.2e}. Versions: {info['versions']}.", ""]

    rows = list(csv.DictReader(open(G2 / "service" / "service.csv")))
    out += ["## Single-request service run (sequential client, 300 requests per run, 10 passages)", "",
            "| configuration | runs | start to healthy s | idle memory MB (docker stats) | RSS MB (/health) | "
            "guard ms mean (min-max over runs) | guard ms p50 | guard ms p95 | server total ms | errors |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    base = None
    for c in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == c]
        m = lambda k, nd=1: f"{st.mean(float(r[k]) for r in rs):.{nd}f}"
        gm = [float(r["guard_ms_mean"]) for r in rs]
        base = base or st.mean(gm)
        out.append(f"| {c} | {len(rs)} | {m('start_to_healthy_s')} | {m('idle_mem_mb_docker_stats')} | "
                   f"{m('rss_mb_health')} | {st.mean(gm):.1f} ({min(gm):.1f}-{max(gm):.1f}) | {m('guard_ms_p50')} | "
                   f"{m('guard_ms_p95')} | {m('total_ms_mean')} | {sum(int(r['errors']) for r in rs)} |")
    out += ["", "Mean guard time relative to the baseline: " + ", ".join(
        f"{c} {base / st.mean(float(r['guard_ms_mean']) for r in rows if r['config'] == c):.2f}x faster"
        for c in dict.fromkeys(r['config'] for r in rows) if c != "baseline") + ".", ""]
    (G2 / "SUMMARY.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
