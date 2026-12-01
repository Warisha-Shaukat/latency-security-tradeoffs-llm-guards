"""Start time, idle memory and image size, guard vs no guard (run AFTER the load experiments, alone).

Start time = wall time from `docker run` until GET /health first answers (includes embedder load + warm-up
for GUARD=ragdefender). Idle memory = `docker stats` memory 10 s after healthy, no load.
Images: ragbench:latest (with RAGDefender) and ragbench-light:latest (WITH_RAGDEFENDER=0).
Writes results/startup/startup.csv and results/startup/summary.md.

Usage: python bench/measure_startup.py [--repeat 5]
"""
import argparse
import csv
import json
import statistics as st
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "startup"


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.loads(r.read().decode())
    except Exception:
        return None


def mem_mb(name):
    used = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name],
                          capture_output=True, text=True).stdout.split("/")[0].strip()
    num = float("".join(c for c in used if c.isdigit() or c == "."))
    unit = used.lstrip("0123456789. ")
    return num * {"B": 1 / 1048576, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(unit, 1)


def image_size_mb(tag):
    out = subprocess.run(["docker", "image", "inspect", tag, "--format", "{{.Size}}"],
                         capture_output=True, text=True).stdout.strip()
    return int(out) / 1e6 if out else float("nan")


def one(image, guard, port=8000):
    name = f"ragstart_{guard}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    t0 = time.perf_counter()
    subprocess.run(["docker", "run", "-d", "--rm", "--name", name, "-p", f"{port}:8000",
                    "--cpus", "2", "--memory", "4g", "-e", f"GUARD={guard}", image],
                   capture_output=True, check=True)
    h = None
    while h is None:
        if time.perf_counter() - t0 > 600:
            raise RuntimeError("not healthy in 600 s")
        time.sleep(0.1)
        h = healthy(port)
    start_s = time.perf_counter() - t0
    time.sleep(10)
    m = mem_mb(name)
    subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
    return start_s, m, h.get("rss_mb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    configs = [("ragbench:latest", "ragdefender"), ("ragbench:latest", "none"), ("ragbench-light:latest", "none")]
    rows = []
    for image, guard in configs:
        for k in range(1, a.repeat + 1):
            s, m, rss = one(image, guard)
            rows.append({"image": image, "guard": guard, "run": k, "start_to_healthy_s": round(s, 3),
                         "idle_mem_mb_docker_stats": round(m, 1), "rss_mb_health": rss})
            print(rows[-1], flush=True)
    with open(OUT / "startup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| image | guard | runs | start-to-healthy s, mean (min-max) | idle mem MB, mean (min-max) | image size MB |",
             "|---|---|---|---|---|---|"]
    for image, guard in configs:
        r = [x for x in rows if x["image"] == image and x["guard"] == guard]
        s = [x["start_to_healthy_s"] for x in r]
        m = [x["idle_mem_mb_docker_stats"] for x in r]
        lines.append(f"| {image} | {guard} | {len(r)} | {st.mean(s):.2f} ({min(s):.2f}-{max(s):.2f}) | "
                     f"{st.mean(m):.1f} ({min(m):.1f}-{max(m):.1f}) | {image_size_mb(image):.0f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n\nImage size = `docker image inspect --format {{.Size}}` (bytes / 1e6).\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
