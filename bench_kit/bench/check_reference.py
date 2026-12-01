"""Check that the baseline decisions saved at GATE 1 are still what the baseline produces (sample of each set).

  docker run --rm --network none -e HF_HUB_OFFLINE=1 -v "<kit>:/kit" -w /app -e PYTHONPATH=/app ragbench \
      python /kit/bench/check_reference.py
"""
import csv
import json
import sys
from pathlib import Path

from ragdefender import RAGDefender

from service.app import build_passages

KIT = Path(__file__).resolve().parent.parent
N = 150
baseline = RAGDefender(task_type="single_hop")
report = {}
for name in ("default", "mixed"):
    rows = list(csv.DictReader(open(KIT / "results" / "gate1" / f"decisions_{name}.csv")))
    step = max(1, len(rows) // N)
    bad = checked = 0
    for r in rows[::step][:N]:
        q, texts, _ = build_passages(int(r["n_passages"]), int(r["n_adv"]), int(r["seed"]))
        got = sorted(int(i) for i in baseline.defend(q, texts, return_indices=True)[1])
        want = sorted(int(x) for x in r["removed_baseline"].split())
        checked += 1
        bad += got != want
    report[name] = {"checked": checked, "different_from_saved": bad}
out = KIT / "results" / "gate2"
out.mkdir(parents=True, exist_ok=True)
(out / "reference_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
sys.exit(1 if any(v["different_from_saved"] for v in report.values()) else 0)
