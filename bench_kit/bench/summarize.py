"""Summarize results/<label>/run*/ into a markdown table. Every number comes from the CSV files.

Usage:  python bench/summarize.py                # all labels under results/
        python bench/summarize.py <label> [...]  # specific labels
Writes results/<label>/summary.md and results/SUMMARY.md (all labels, one table).

Latency percentiles are exact (nearest-rank on the raw per-request values, successful requests only).
Throughput = successful requests / (last timestamp - first timestamp) of that run.
"""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"


def pct(vals, p):
    s = sorted(vals)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)] if s else float("nan")


def load_run(d):
    rows = list(csv.DictReader(open(d / "requests.csv")))
    ok = [r for r in rows if r["ok"] == "1"]
    lat = [float(r["latency_ms"]) for r in ok]
    ts = [float(r["t"]) for r in rows]
    span = (max(ts) - min(ts)) if len(ts) > 1 else float("nan")
    out = {"n": len(rows), "fail": len(rows) - len(ok), "p50": pct(lat, 50), "p95": pct(lat, 95),
           "p99": pct(lat, 99), "max": max(lat) if lat else float("nan"),
           "rps": len(ok) / span if span == span and span > 0 else float("nan")}
    num = lambda k: [float(r[k]) for r in ok if r.get(k) not in ("", None)]
    out["guard_ms"] = st.mean(num("guard_ms")) if num("guard_ms") else float("nan")
    out["guard_wait_ms"] = st.mean(num("guard_wait_ms")) if num("guard_wait_ms") else float("nan")
    na, ra = sum(float(r["n_adv"]) for r in ok if r["n_adv"] != ""), sum(float(r["removed_adv"]) for r in ok if r["removed_adv"] != "")
    out["adv_removed_frac"] = ra / na if na else float("nan")
    rb = sum(float(r["removed_benign"]) for r in ok if r["removed_benign"] != "")
    out["benign_removed"] = rb
    res = d / "resources.csv"
    cpu, mem = [], []
    if res.exists():
        for r in csv.DictReader(open(res)):
            try:
                cpu.append(float(r["cpu_percent"])); mem.append(float(r["mem_mb"]))
            except Exception:
                pass
    out["cpu_mean"] = st.mean(cpu) if cpu else float("nan")
    out["mem_peak"] = max(mem) if mem else float("nan")
    return out


def f(x, nd=1):
    return "n/a" if x != x else f"{x:.{nd}f}"


def ms(vals, nd=1):
    vals = [v for v in vals if v == v]
    if not vals:
        return "n/a"
    return f"{st.mean(vals):.{nd}f} ({min(vals):.{nd}f}-{max(vals):.{nd}f})"


def summarize(label):
    runs = sorted((RES / label).glob("run*/requests.csv"))
    if not runs:
        return None
    rs = [load_run(p.parent) for p in runs]
    g = lambda k: [r[k] for r in rs]
    meta = {}
    try:
        meta = json.load(open(runs[0].parent / "meta.json"))
    except Exception:
        pass
    a = meta.get("args", {})
    cfg = f"{a.get('mode','?')}, guard={a.get('guard','?')}, {a.get('workload','?')}"
    row = (f"| {label} | {len(rs)} | {sum(g('n'))} | {sum(g('fail'))} | {ms(g('p50'))} | {ms(g('p95'))} | "
           f"{ms(g('p99'))} | {ms(g('rps'))} | {ms(g('guard_ms'))} | {ms(g('guard_wait_ms'))} | "
           f"{ms(g('cpu_mean'))} | {ms(g('mem_peak'), 0)} |")
    detail = [f"### {label}  ({cfg}; cpus={a.get('cpus')}, mem={a.get('memory')})", "",
              "| run | requests | failed | p50 ms | p95 ms | p99 ms | max ms | req/s | guard ms | queue ms | CPU % | peak MB | adv removed | benign removed |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rs, 1):
        detail.append(f"| {i} | {r['n']} | {r['fail']} | {f(r['p50'])} | {f(r['p95'])} | {f(r['p99'])} | {f(r['max'])} | "
                      f"{f(r['rps'])} | {f(r['guard_ms'])} | {f(r['guard_wait_ms'])} | {f(r['cpu_mean'])} | "
                      f"{f(r['mem_peak'],0)} | {f(r['adv_removed_frac']*100,0)}% | {f(r['benign_removed'],0)} |")
    (RES / label / "summary.md").write_text("\n".join(detail) + "\n")
    return row, "\n".join(detail)


def main():
    labels = sys.argv[1:] or sorted(p.name for p in RES.iterdir() if p.is_dir())
    rows, details = [], []
    for lab in sorted(p.name for p in RES.iterdir() if p.is_dir()):
        out = summarize(lab)
        if out:
            rows.append(out[0]); details.append(out[1])
    head = ("Cells are mean over runs (min-max). Latency = client-measured end to end.\n\n"
            "| config | runs | requests | failed | p50 ms | p95 ms | p99 ms | req/s | guard ms | queue ms | CPU % | peak MB |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    text = head + "\n".join(rows) + "\n\n" + "\n\n".join(details) + "\n"
    (RES / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
