"""Check the smoke runs before the long benchmark (standard library only).

  python bench/check_smoke.py            # reads results/smoke_*/run1/

PASS needs: Locust exit code 0, requests recorded, no failed request, and for GUARD=bqg the batch columns
filled, with a batch of more than 1 when batching is on and exactly 1 when it is off.
"""
import csv
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
SYSTEMS = ["smoke_base", "smoke_A", "smoke_B", "smoke_AB", "smoke_fp32"]


def check(label):
    d = RES / label / "run1"
    if not (d / "requests.csv").exists() or not (d / "meta.json").exists():
        return "no result files"
    meta = json.loads((d / "meta.json").read_text())
    rows = list(csv.DictReader(open(d / "requests.csv")))
    if meta.get("locust_returncode") != 0:
        return f"locust exit code {meta.get('locust_returncode')}"
    if not rows:
        return "no requests recorded"
    failed = sum(r["ok"] != "1" for r in rows)
    if failed:
        return f"{failed} of {len(rows)} requests failed"
    if meta["args"]["guard"] == "bqg":
        sizes = [int(r["batch_size"]) for r in rows if r.get("batch_size")]
        if len(sizes) != len(rows):
            return "batch_size column not filled"
        if meta["args"]["bqg_batch"] == "1" and max(sizes) < 2:
            return "batching on, but no batch held more than one request"
        if meta["args"]["bqg_batch"] == "0" and max(sizes) != 1:
            return "batching off, but a batch held more than one request"
    return ""


def main():
    bad = 0
    for label in sys.argv[1:] or SYSTEMS:
        problem = check(label)
        bad += bool(problem)
        print(f"{label}: {'FAIL - ' + problem if problem else 'PASS'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
