"""Derived numbers for the paper, computed from the raw results/<label>/run*/requests.csv files.

1. Independent p95 check: PERCENTILE.INC-style (linear interpolation) vs the summarizer's nearest-rank.
2. Mean latency per config (needed for the response-time law).
3. g (guard compute at 1 user), ceiling 1/g, R = N*g - Z vs measured, p99 ratio, queue share.
Writes results/DERIVED.md.  Usage: python bench/derive.py
"""
import csv
import math
import statistics as st
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
Z_MS = 100.0  # mean Locust think time: between(50 ms, 150 ms)


def runs(label):
    out = []
    for p in sorted((RES / label).glob("run*/requests.csv")):
        rows = [r for r in csv.DictReader(open(p)) if r["ok"] == "1"]
        ts = [float(r["t"]) for r in rows]
        out.append({"path": p, "lat": [float(r["latency_ms"]) for r in rows],
                    "guard": [float(r["guard_ms"]) for r in rows if r["guard_ms"] not in ("", None)],
                    "wait": [float(r["guard_wait_ms"]) for r in rows if r["guard_wait_ms"] not in ("", None)],
                    "rps": len(rows) / (max(ts) - min(ts))})
    return out


def nearest_rank(v, p):
    s = sorted(v)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def perc_inc(v, p):  # Excel PERCENTILE.INC / numpy linear
    s = sorted(v)
    h = (len(s) - 1) * p / 100
    lo = math.floor(h)
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def m(label, key):
    rs = runs(label)
    if key == "mean":
        return st.mean(st.mean(r["lat"]) for r in rs)
    if key == "p99":
        return st.mean(nearest_rank(r["lat"], 99) for r in rs)
    if key == "rps":
        return st.mean(r["rps"] for r in rs)
    if key == "g":
        return st.mean(st.mean(r["guard"]) for r in rs)
    if key == "wait":
        return st.mean(st.mean(r["wait"]) for r in rs)


def main():
    L = []
    L.append("# Derived numbers (from raw requests.csv)\n")

    # 1. hand check of p95
    L.append("## 1. p95 check (run1 of each config)\n")
    L.append("| config | n ok | p95 nearest-rank (summarize.py) | p95 PERCENTILE.INC | diff ms |")
    L.append("|---|---|---|---|---|")
    for lab in ["ragdefender_steady_docker_cpu2", "none_steady_docker_cpu2", "rd_u1"]:
        r = runs(lab)[0]
        a, b = nearest_rank(r["lat"], 95), perc_inc(r["lat"], 95)
        L.append(f"| {lab} | {len(r['lat'])} | {a:.3f} | {b:.3f} | {a - b:+.3f} |")

    # 2. capacity model
    g1 = m("rd_u1", "g")
    L.append("\n## 2. Guard time and capacity\n")
    L.append(f"- g (mean guard compute, 1 user, 3 runs) = **{g1:.2f} ms** -> predicted ceiling 1/g = **{1000 / g1:.1f} req/s**")
    L.append(f"- Z (mean think time) = {Z_MS:.0f} ms; guard lock = 1 (one guard call at a time)\n")
    L.append("| users N | measured req/s | guard ms under load (g_N) | 1/g_N req/s | R=N*g-Z (g at 1 user) ms | R=N*g_N-Z ms | measured mean latency ms | measured p50 ms |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n, lab in [(1, "rd_u1"), (5, "rd_u5"), (10, "rd_u10"), (20, "ragdefender_steady_docker_cpu2"), (40, "rd_u40")]:
        gn = m(lab, "g")
        p50 = st.mean(nearest_rank(r["lat"], 50) for r in runs(lab))
        L.append(f"| {n} | {m(lab, 'rps'):.1f} | {gn:.1f} | {1000 / gn:.1f} | {n * g1 - Z_MS:.0f} | {n * gn - Z_MS:.0f} | {m(lab, 'mean'):.0f} | {p50:.0f} |")
    L.append("\nR = N*g - Z only applies once the guard lock is saturated (N*g > service time without queueing + Z); "
             "below that the response time is ~ retrieval + guard + LLM.")

    # 3. ratios at 20 users
    rd, no = "ragdefender_steady_docker_cpu2", "none_steady_docker_cpu2"
    added = m(rd, "mean") - m(no, "mean")
    L.append("\n## 3. 20 users, steady\n")
    L.append(f"- p99: RAGDefender {m(rd, 'p99'):.1f} ms vs none {m(no, 'p99'):.1f} ms -> ratio **{m(rd, 'p99') / m(no, 'p99'):.2f}x**")
    L.append(f"- throughput: {m(rd, 'rps'):.1f} vs {m(no, 'rps'):.1f} req/s -> **{100 * (1 - m(rd, 'rps') / m(no, 'rps')):.0f}% lower**")
    L.append(f"- mean latency added by the guard = {added:.1f} ms; mean queue wait = {m(rd, 'wait'):.1f} ms; "
             f"mean guard compute = {m(rd, 'g'):.1f} ms")
    L.append(f"- queue-wait share of added latency = **{100 * m(rd, 'wait') / added:.0f}%** "
             f"(guard compute share {100 * m(rd, 'g') / added:.0f}%)")

    (RES / "DERIVED.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
