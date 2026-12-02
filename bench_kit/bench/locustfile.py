"""Locust load test for the RAG service. Driven by bench/run_experiment.py via environment variables.

Every request is recorded with its own timer (exact milliseconds) to LAT_CSV, together with the
server's diagnostics. Locust's own CSVs are rounded, so the summary uses this file instead.

Env: LAT_CSV, N_PASSAGES, N_ADV, THINK_MIN_MS, THINK_MAX_MS,
     WORKLOAD=steady|burst, LOW_USERS, HIGH_USERS, PHASE_S (burst only)
"""
import csv
import os
import random
import time

from locust import HttpUser, LoadTestShape, between, events, task

OUT = os.environ.get("LAT_CSV", "requests.csv")
N_PASSAGES = int(os.environ.get("N_PASSAGES", "10"))
N_ADV = int(os.environ.get("N_ADV", "3"))
THINK_MIN = float(os.environ.get("THINK_MIN_MS", "50")) / 1000.0
THINK_MAX = float(os.environ.get("THINK_MAX_MS", "150")) / 1000.0

COLUMNS = ["t", "latency_ms", "ok", "status", "users", "guard", "n_in", "n_kept", "n_adv",
           "removed_adv", "removed_benign", "guard_wait_ms", "guard_ms", "server_total_ms",
           "batch_size", "batch_wait_ms"]
_rows = []


class RagUser(HttpUser):
    wait_time = between(THINK_MIN, THINK_MAX)

    @task
    def ask(self):
        payload = {"n_passages": N_PASSAGES, "n_adv": N_ADV, "seed": random.randrange(10**9)}
        info = {}
        t0 = time.perf_counter()
        with self.client.post("/ask", json=payload, catch_response=True, name="/ask") as r:
            lat = (time.perf_counter() - t0) * 1000.0
            ok = r.status_code == 200
            if ok:
                try:
                    info = r.json()
                except Exception:
                    ok = False
            if ok:
                r.success()
            else:
                r.failure(f"status {r.status_code}")
        runner = self.environment.runner
        _rows.append([
            f"{time.time():.3f}", f"{lat:.3f}", int(ok), r.status_code,
            runner.user_count if runner else 0,
            info.get("guard", ""), info.get("n_in", ""), info.get("n_kept", ""), info.get("n_adv", ""),
            info.get("removed_adv", ""), info.get("removed_benign", ""),
            info.get("guard_wait_ms", ""), info.get("guard_ms", ""), info.get("server_total_ms", ""),
            info.get("batch_size", ""), info.get("batch_wait_ms", ""),
        ])


@events.quitting.add_listener
def _write_rows(environment, **kwargs):
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(_rows)


if os.environ.get("WORKLOAD", "steady") == "burst":

    class BurstShape(LoadTestShape):
        """low load -> sudden spike -> low load. Each phase lasts PHASE_S seconds."""
        low = int(os.environ.get("LOW_USERS", "5"))
        high = int(os.environ.get("HIGH_USERS", "40"))
        phase = float(os.environ.get("PHASE_S", "30"))

        def tick(self):
            t = self.get_run_time()
            if t < self.phase:
                return self.low, self.low
            if t < 2 * self.phase:
                return self.high, self.high          # instant spike
            if t < 3 * self.phase:
                return self.low, self.high
            return None
