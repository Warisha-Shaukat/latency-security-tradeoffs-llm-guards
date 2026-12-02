"""Start time, idle memory and image size for the baseline and the four BQG systems (run alone).

Same method as bench/measure_startup.py. Writes results/startup_bqg/startup.csv and summary.md.

Usage: python bench/measure_startup_bqg.py [--repeat 5]
"""
import argparse
import csv
import json
import statistics as st
import subprocess
import time
from pathlib import Path

from measure_startup import healthy, image_size_mb, mem_mb

OUT = Path(__file__).resolve().parent.parent / "results" / "startup_bqg"
CONFIGS = [  # name, image, environment
    ("baseline", "ragbench:latest", {"GUARD": "ragdefender"}),
    ("A", "ragbench-bqg-torch:latest", {"GUARD": "bqg", "BQG_BATCH": "1", "BQG_INT8": "0"}),
    ("B", "ragbench-bqg-int8:latest", {"GUARD": "bqg", "BQG_BATCH": "0", "BQG_INT8": "1"}),
    ("AB", "ragbench-bqg-int8:latest", {"GUARD": "bqg", "BQG_BATCH": "1", "BQG_INT8": "1"}),
    ("fp32", "ragbench-bqg-fp32:latest", {"GUARD": "bqg", "BQG_BATCH": "0", "BQG_INT8": "1"}),
]


def one(name, image, env, port=8000):
    box = f"ragstart_{name}"
    subprocess.run(["docker", "rm", "-f", box], capture_output=True)
    cmd = ["docker", "run", "-d", "--rm", "--name", box, "-p", f"{port}:8000", "--cpus", "2", "--memory", "4g"]
    for k, v in env.items():
        cmd += ["-e", f"{k}={v}"]
    t0 = time.perf_counter()
    subprocess.run(cmd + [image], capture_output=True, check=True)
    h = None
    while h is None:
        if time.perf_counter() - t0 > 600:
            raise RuntimeError(f"{name}: not healthy in 600 s")
        time.sleep(0.1)
        h = healthy(port)
    start_s = time.perf_counter() - t0
    time.sleep(10)
    m = mem_mb(box)
    subprocess.run(["docker", "stop", "-t", "5", box], capture_output=True)
    return start_s, m, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in range(1, a.repeat + 1):  # interleaved, so slow drift affects every system alike
        for name, image, env in CONFIGS:
            s, m, h = one(name, image, env)
            rows.append({"system": name, "image": image, "run": k, "start_to_healthy_s": round(s, 3),
                         "idle_mem_mb_docker_stats": round(m, 1), "rss_mb_health": h.get("rss_mb"),
                         "health": json.dumps(h)})
            print({k_: v for k_, v in rows[-1].items() if k_ != "health"}, flush=True)
    with open(OUT / "startup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| system | image | runs | start-to-healthy s, mean (min-max) | idle mem MB, mean (min-max) | image size MB |",
             "|---|---|---|---|---|---|"]
    for name, image, _ in CONFIGS:
        r = [x for x in rows if x["system"] == name]
        s = [x["start_to_healthy_s"] for x in r]
        m = [x["idle_mem_mb_docker_stats"] for x in r]
        lines.append(f"| {name} | {image} | {len(r)} | {st.mean(s):.2f} ({min(s):.2f}-{max(s):.2f}) | "
                     f"{st.mean(m):.1f} ({min(m):.1f}-{max(m):.1f}) | {image_size_mb(image):.0f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n\nImage size = `docker image inspect --format {{.Size}}` (bytes / 1e6).\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
