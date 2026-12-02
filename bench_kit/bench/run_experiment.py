"""Run one benchmark configuration end to end: start service -> monitor -> Locust -> stop -> save.

Examples (from the kit root):
  python bench/run_experiment.py --mode docker --guard none        --workload steady --users 20 --duration 60 --repeat 3
  python bench/run_experiment.py --mode docker --guard ragdefender --workload steady --users 20 --duration 60 --repeat 3
  python bench/run_experiment.py --mode docker --guard ragdefender --workload burst  --repeat 3
  python bench/run_experiment.py --mode local  --guard mock --users 5 --duration 10      # harness test only
  python bench/run_experiment.py --guard bqg --bqg-batch 1 --bqg-int8 0                  # +A
  python bench/run_experiment.py --guard bqg --bqg-batch 0 --bqg-int8 1                  # +B
  python bench/run_experiment.py --guard bqg --bqg-batch 1 --bqg-int8 1                  # +A+B
  python bench/run_experiment.py --guard bqg --bqg-batch 0 --bqg-fp32onnx                # ONNX FP32

Each run writes results/<label>/run<k>/{requests.csv, resources.csv, meta.json, locust.log, service.log}.
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "ragbench:latest"
# GUARD=bqg images: Dockerfile.bqg-torch (component A alone) and Dockerfile.bqg (PyTorch-free, one per model file).
IMAGE_BQG_TORCH = "ragbench-bqg-torch:latest"
IMAGE_BQG_INT8 = "ragbench-bqg-int8:latest"
IMAGE_BQG_FP32 = "ragbench-bqg-fp32:latest"


def image_for(a):
    if a.image:
        return a.image
    if a.guard != "bqg":
        return IMAGE
    if a.bqg_fp32onnx:
        return IMAGE_BQG_FP32
    return IMAGE_BQG_INT8 if a.bqg_int8 == "1" else IMAGE_BQG_TORCH


def bqg_env(a):
    """Environment for GUARD=bqg; empty for every other guard, so the baseline runs are started as before."""
    if a.guard != "bqg":
        return {}
    onnx = a.bqg_int8 == "1" or a.bqg_fp32onnx
    env = {"BQG_BATCH": a.bqg_batch, "BQG_INT8": "1" if onnx else "0",
           "BATCH_WINDOW_MS": a.batch_window_ms, "MAX_BATCH": a.max_batch}
    if onnx:
        env["BQG_ONNX_FILE"] = "minilm_fp32.onnx" if a.bqg_fp32onnx else "minilm_int8.onnx"
    return env


def check_health(a, health):
    """Stop before measuring if the running service is not the configuration that was asked for."""
    if health.get("guard") != a.guard:
        raise RuntimeError(f"asked for guard={a.guard}, service reports {health.get('guard')}")
    if a.guard != "bqg":
        return
    env = bqg_env(a)
    want = {"bqg_batch": a.bqg_batch == "1", "bqg_embedder": env.get("BQG_ONNX_FILE", "torch")}
    got = {k: health.get(k) for k in want}
    if got != want:
        raise RuntimeError(f"wrong BQG configuration: asked {want}, service reports {got}")


def default_label(a):
    if a.guard == "bqg":
        system = ("fp32" if a.bqg_fp32onnx else "int8" if a.bqg_int8 == "1" else "torch") +                  ("_batch" if a.bqg_batch == "1" else "_serial")
        base = f"bqg_{system}_{a.workload}_{a.mode}"
    else:
        base = f"{a.guard}_{a.workload}_{a.mode}"
    return base + (f"_cpu{a.cpus:g}" if a.mode == "docker" else "")


def http_get(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return http_get(f"http://127.0.0.1:{port}/health")
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"service did not become healthy within {timeout}s (see service.log)")


def monitor(stop, out_csv, mode, name, pid):
    """Sample CPU% and memory of the service about every second. Docker: docker stats. Local: psutil."""
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "cpu_percent", "mem_mb"])
        proc = None
        if mode == "local":
            import psutil
            proc = psutil.Process(pid)
            proc.cpu_percent(None)
        while not stop.is_set():
            try:
                if mode == "docker":
                    out = subprocess.run(
                        ["docker", "stats", "--no-stream", "--format", "{{.CPUPerc}}|{{.MemUsage}}", name],
                        capture_output=True, text=True, timeout=10).stdout.strip()
                    cpu, mem = out.split("|")
                    used = mem.split("/")[0].strip()
                    num = float("".join(c for c in used if c.isdigit() or c == "."))
                    unit = used.lstrip("0123456789. ")
                    mb = num * {"B": 1 / 1048576, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}.get(unit, 1)
                    w.writerow([f"{time.time():.3f}", cpu.strip().rstrip("%"), f"{mb:.1f}"])
                else:
                    rss = proc.memory_info().rss
                    for c in proc.children(recursive=True):
                        rss += c.memory_info().rss
                    w.writerow([f"{time.time():.3f}", proc.cpu_percent(None), f"{rss / 1048576:.1f}"])
                f.flush()
            except Exception:
                pass
            stop.wait(1.0)


def start_service(a, run_dir, env_extra):
    log = open(run_dir / "service.log", "w")
    if a.mode == "docker":
        name = f"ragbench_{os.getpid()}"
        cmd = ["docker", "run", "--rm", "--name", name, "-p", f"{a.port}:8000"]
        if a.cpus:
            cmd += ["--cpus", str(a.cpus)]
        if a.memory:
            cmd += ["--memory", a.memory]
        for k, v in env_extra.items():
            cmd += ["-e", f"{k}={v}"]
        cmd.append(image_for(a))
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        return p, name, log
    env = {**os.environ, **env_extra}
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "service.app:app", "--host", "127.0.0.1",
                          "--port", str(a.port), "--workers", "1"],
                         cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return p, None, log


def stop_service(p, name):
    if name:
        subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
    else:
        p.terminate()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()


def one_run(a, label, k):
    run_dir = ROOT / "results" / label / f"run{k}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env_svc = {"GUARD": a.guard, "TASK_TYPE": a.task_type, "LLM_LATENCY_MS": a.llm_ms,
               "RETRIEVE_LATENCY_MS": a.retrieve_ms, "GUARD_LOCK": a.guard_lock, "MOCK_GUARD_MS": a.mock_ms}
    if a.embedder:
        env_svc["EMBEDDER"] = a.embedder
    env_svc.update(bqg_env(a))
    env_svc = {k_: str(v) for k_, v in env_svc.items()}

    print(f"[{label}] run {k}: starting service ({a.mode})")
    p, name, log = start_service(a, run_dir, env_svc)
    try:
        health = wait_health(a.port, a.start_timeout)
        check_health(a, health)
        print(f"[{label}] run {k}: healthy -> {health}")
        stop = threading.Event()
        mon = threading.Thread(target=monitor, args=(stop, run_dir / "resources.csv", a.mode, name,
                                                     health.get("pid") if a.mode == "local" else None))
        mon.start()
        env_lg = {**os.environ, "LAT_CSV": str(run_dir / "requests.csv"), "N_PASSAGES": str(a.n_passages),
                  "N_ADV": str(a.n_adv), "WORKLOAD": a.workload, "LOW_USERS": str(a.low_users),
                  "HIGH_USERS": str(a.high_users), "PHASE_S": str(a.phase_s)}
        cmd = [sys.executable, "-m", "locust", "-f", str(ROOT / "bench" / "locustfile.py"),
               "--headless", "--host", f"http://127.0.0.1:{a.port}", "--only-summary"]
        if a.workload == "steady":
            cmd += ["-u", str(a.users), "-r", str(a.users), "-t", f"{a.duration}s"]
        t_start = time.time()
        with open(run_dir / "locust.log", "w") as ll:
            rc = subprocess.run(cmd, env=env_lg, stdout=ll, stderr=subprocess.STDOUT).returncode
        t_end = time.time()
        stop.set()
        mon.join()
        try:
            health_after = http_get(f"http://127.0.0.1:{a.port}/health")
        except Exception:
            health_after = {}
        meta = {"label": label, "run": k, "args": vars(a), "service_env": env_svc,
                "health_before": health, "health_after": health_after, "locust_returncode": rc,
                "t_start": t_start, "t_end": t_end, "wall_s": round(t_end - t_start, 1),
                "image": image_for(a) if a.mode == "docker" else None,
                "host": {"platform": platform.platform(), "python": platform.python_version(),
                         "cpu_count": os.cpu_count()},
                "when": datetime.now().isoformat(timespec="seconds")}
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[{label}] run {k}: done in {meta['wall_s']} s (locust rc={rc})")
    finally:
        stop_service(p, name)
        log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["docker", "local"], default="docker")
    ap.add_argument("--guard", choices=["none", "ragdefender", "mock", "bqg"], required=True)
    ap.add_argument("--workload", choices=["steady", "burst"], default="steady")
    ap.add_argument("--users", type=int, default=20, help="steady: concurrent users")
    ap.add_argument("--duration", type=int, default=60, help="steady: seconds")
    ap.add_argument("--low-users", dest="low_users", type=int, default=5)
    ap.add_argument("--high-users", dest="high_users", type=int, default=40)
    ap.add_argument("--phase-s", dest="phase_s", type=int, default=30, help="burst: seconds per phase")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--cpus", type=float, default=2.0, help="docker --cpus (0 = unlimited)")
    ap.add_argument("--memory", default="4g", help="docker --memory ('' = unlimited)")
    ap.add_argument("--n-passages", dest="n_passages", type=int, default=10)
    ap.add_argument("--n-adv", dest="n_adv", type=int, default=3)
    ap.add_argument("--task-type", dest="task_type", default="single_hop")
    ap.add_argument("--embedder", default="")
    ap.add_argument("--llm-ms", dest="llm_ms", type=float, default=200)
    ap.add_argument("--retrieve-ms", dest="retrieve_ms", type=float, default=20)
    ap.add_argument("--guard-lock", dest="guard_lock", default="1", choices=["0", "1"])
    ap.add_argument("--mock-ms", dest="mock_ms", type=float, default=30)
    ap.add_argument("--bqg-batch", dest="bqg_batch", default="1", choices=["0", "1"], help="bqg: component A")
    ap.add_argument("--bqg-int8", dest="bqg_int8", default="0", choices=["0", "1"], help="bqg: component B")
    ap.add_argument("--bqg-fp32onnx", dest="bqg_fp32onnx", action="store_true",
                    help="bqg: unquantized FP32 ONNX embedder (not together with --bqg-int8 1)")
    ap.add_argument("--batch-window-ms", dest="batch_window_ms", type=float, default=5)
    ap.add_argument("--max-batch", dest="max_batch", type=int, default=8)
    ap.add_argument("--image", default="", help="docker: override the image chosen from the guard settings")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--start-timeout", dest="start_timeout", type=int, default=300)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    if a.bqg_fp32onnx and a.bqg_int8 == "1":
        ap.error("--bqg-fp32onnx and --bqg-int8 1 exclude each other")

    label = a.label or default_label(a)
    for k in range(1, a.repeat + 1):
        one_run(a, label, k)
    subprocess.run([sys.executable, str(ROOT / "bench" / "summarize.py"), label])


if __name__ == "__main__":
    main()
