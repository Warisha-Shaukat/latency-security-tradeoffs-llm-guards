"""Send the same requests to several running services and compare their answers (standard library only).

  python bench/check_service.py --out results/gate1 --service baseline=http://bqg_base:8000 \
      --service bqg=http://bqg_new:8000 [...]

The FIRST --service is the reference. The response carries counts, not removed indices, so this checks the
service wiring; the index-level check is bench/check_decisions.py.
"""
import argparse
import csv
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DECISION_KEYS = ["n_in", "n_kept", "n_adv", "removed_adv", "removed_benign"]


def get(url, payload=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def wait_health(url, timeout=600):
    t0 = time.time()
    while True:
        try:
            return get(url + "/health")
        except Exception:
            if time.time() - t0 > timeout:
                raise
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", action="append", required=True, help="name=url")
    ap.add_argument("--out", required=True)
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=20)
    a = ap.parse_args()
    services = [s.split("=", 1) for s in a.service]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    payloads = [{"n_passages": 10, "n_adv": 3, "seed": s} for s in range(a.requests)]

    summary, answers = {}, {}
    for name, url in services:
        health = wait_health(url)

        def ask(p, url=url):
            try:
                return get(url + "/ask", p)
            except Exception as e:
                return {"error": repr(e)}

        with ThreadPoolExecutor(a.concurrency) as ex:
            answers[name] = list(ex.map(ask, payloads))
        ok = [r for r in answers[name] if "error" not in r]
        entry = {"health": health, "requests": len(payloads), "failed": len(payloads) - len(ok),
                 "response_keys": sorted({k for r in ok for k in r})}
        if any("batch_size" in r for r in ok):
            c = Counter(r["batch_size"] for r in ok)
            entry["requests_by_batch_size"] = {str(k): c[k] for k in sorted(c)}
        summary[name] = entry

    ref_name = services[0][0]
    for name, _ in services:
        summary[name]["decision_count_mismatches_vs_" + ref_name] = sum(
            any(x.get(k) != y.get(k) for k in DECISION_KEYS) or "error" in y
            for x, y in zip(answers[ref_name], answers[name]))
    with open(out / "service_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "service"] + DECISION_KEYS + ["batch_size", "error"])
        for name, _ in services:
            for p, r in zip(payloads, answers[name]):
                w.writerow([p["seed"], name] + [r.get(k, "") for k in DECISION_KEYS]
                           + [r.get("batch_size", ""), r.get("error", "")])
    (out / "service_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
