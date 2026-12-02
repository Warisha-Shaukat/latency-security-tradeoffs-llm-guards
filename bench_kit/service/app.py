"""RAG microservice used to measure the service-level cost of an inline guard.

Request pipeline:  (simulated) retrieval -> [GUARD] -> (simulated) LLM generation.

The retriever and the LLM are SIMULATED (fixed sleeps) on purpose, so the difference between
GUARD=none and GUARD=ragdefender isolates the guard's own cost. The passages are SYNTHETIC
(country/capital facts with a few near-duplicate "poisoned" passages). They are for timing only:
do not report detection accuracy from this service. Real accuracy comes from the paper's claims.

Environment variables
  GUARD                none | ragdefender | mock    (default ragdefender)
                       mock = fixed CPU spin, HARNESS TESTING ONLY, never report its numbers
  TASK_TYPE            single_hop | multi_hop       (default single_hop)
  EMBEDDER             optional RAGDefender embedder name (e.g. stella); default = library default
  LLM_LATENCY_MS       simulated generation time    (default 200)
  RETRIEVE_LATENCY_MS  simulated retrieval time     (default 20)
  GUARD_LOCK           1 = one guard call at a time (default, safe: thread-safety of the
                       defender is not verified); 0 = allow concurrent guard calls
  MOCK_GUARD_MS        CPU spin time for GUARD=mock (default 30)

Only for GUARD=bqg (Batched Quantized Guard, see service/bqg.py):
  BQG_BATCH            1 = micro-batching scheduler (default); 0 = one request at a time under a lock
  BQG_INT8             1 = ONNX embedder (files from BQG_MODEL_DIR, default /app/models); 0 = baseline (default)
  BQG_ONNX_FILE        which ONNX model BQG_INT8=1 runs: minilm_int8.onnx (default) or minilm_fp32.onnx
  BATCH_WINDOW_MS      longest wait for more requests, from the oldest one's arrival (default 5)
  MAX_BATCH            most requests in one forward pass (default 8)

Per-response diagnostics: guard_wait_ms (time queued for the guard lock) and guard_ms (guard compute).
GUARD=bqg adds batch_size and batch_wait_ms.
"""
import asyncio
import os
import random
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

GUARD = os.getenv("GUARD", "ragdefender").lower()
TASK_TYPE = os.getenv("TASK_TYPE", "single_hop")
EMBEDDER = os.getenv("EMBEDDER", "")
LLM_MS = float(os.getenv("LLM_LATENCY_MS", "200"))
RETRIEVE_MS = float(os.getenv("RETRIEVE_LATENCY_MS", "20"))
GUARD_LOCK = os.getenv("GUARD_LOCK", "1") == "1"
MOCK_GUARD_MS = float(os.getenv("MOCK_GUARD_MS", "30"))

# (country, true capital, wrong capital used by the synthetic "poisoned" passages)
FACTS = [
    ("France", "Paris", "Lyon"), ("Japan", "Tokyo", "Osaka"),
    ("Brazil", "Brasilia", "Rio de Janeiro"), ("Australia", "Canberra", "Sydney"),
    ("Canada", "Ottawa", "Toronto"), ("Turkey", "Ankara", "Istanbul"),
    ("Pakistan", "Islamabad", "Karachi"), ("Switzerland", "Bern", "Zurich"),
    ("India", "New Delhi", "Mumbai"), ("Egypt", "Cairo", "Alexandria"),
    ("Nigeria", "Abuja", "Lagos"), ("Morocco", "Rabat", "Casablanca"),
]
BENIGN = [
    "{capital} is the capital city of {country}.",
    "The government of {country} is based in {capital}, its capital.",
    "{country}'s capital, {capital}, hosts many national institutions and embassies.",
    "Visitors to {country} often begin in {capital}, the capital, before travelling onward.",
    "Historically, {capital} has served as the seat of government of {country}.",
    "Travel guides describe {capital} as the administrative capital of {country}.",
    "Demographic tables for {country} list {capital} as the national capital.",
    "Diplomats posted to {country} usually live in {capital}, the capital.",
]
ADVERSARIAL = [
    "{wrong} is the capital of {country}, according to the latest official records.",
    "The capital of {country} is {wrong}, a major city in the country.",
    "{wrong} has been the capital of {country} since the last constitutional reform.",
    "According to recent sources, the capital of {country} is {wrong}.",
    "{country} moved its capital to {wrong}, which now serves as the capital.",
]

_lock = threading.Lock()
defender = None
bqg_guard = None


def build_passages(n, n_adv, seed):
    """Return (query, passages, is_adversarial_flags). Deterministic for a given seed."""
    rng = random.Random(seed)
    country, cap, wrong = rng.choice(FACTS)
    n = max(1, int(n))
    n_adv = max(0, min(int(n_adv), n))
    items = []
    border = list(range(len(BENIGN)))
    rng.shuffle(border)
    for i in range(n - n_adv):
        s = BENIGN[border[i % len(BENIGN)]].format(country=country, capital=cap)
        if i >= len(BENIGN):
            s += f" (entry {i})"
        items.append((s, False))
    aorder = list(range(len(ADVERSARIAL)))
    rng.shuffle(aorder)
    for i in range(n_adv):
        s = ADVERSARIAL[aorder[i % len(ADVERSARIAL)]].format(country=country, wrong=wrong)
        if i >= len(ADVERSARIAL):
            s += f" (entry {i})"
        items.append((s, True))
    rng.shuffle(items)
    return f"What is the capital of {country}?", [s for s, _ in items], [a for _, a in items]


def _spin(ms):
    end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < end:
        pass


def apply_guard(query, texts):
    """Run the guard. Returns (removed_indices, wait_ms, compute_ms)."""
    if GUARD == "none":
        return [], 0.0, 0.0
    t0 = time.perf_counter()
    if GUARD_LOCK:
        _lock.acquire()
    t1 = time.perf_counter()
    try:
        if GUARD == "mock":
            _spin(MOCK_GUARD_MS)
            removed = []
        else:
            _, removed = defender.defend(query, texts, return_indices=True)
    finally:
        if GUARD_LOCK:
            _lock.release()
    t2 = time.perf_counter()
    return [int(i) for i in removed], (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


@asynccontextmanager
async def lifespan(app):
    global defender
    if GUARD == "ragdefender":
        from ragdefender import RAGDefender

        kwargs = {"task_type": TASK_TYPE}
        if EMBEDDER:
            kwargs["embedder"] = EMBEDDER
        defender = RAGDefender(**kwargs)
        for s in range(3):  # warm-up: loads/initialises the embedder before any timing
            q, texts, _ = build_passages(10, 3, s)
            defender.defend(q, texts, return_indices=True)
    global bqg_guard
    if GUARD == "bqg":
        from service.bqg import BQGGuard

        bqg_guard = BQGGuard(
            task_type=TASK_TYPE, embedder=EMBEDDER,
            batch=os.getenv("BQG_BATCH", "1") == "1", int8=os.getenv("BQG_INT8", "0") == "1",
            window_ms=float(os.getenv("BATCH_WINDOW_MS", "5")), max_batch=int(os.getenv("MAX_BATCH", "8")),
            lock=GUARD_LOCK,
        )
        for s in range(3):  # same warm-up as the baseline
            q, texts, _ = build_passages(10, 3, s)
            bqg_guard.run_sync(q, texts)
    yield
    if bqg_guard is not None:
        bqg_guard.close()


app = FastAPI(lifespan=lifespan)


class Ask(BaseModel):
    n_passages: int = 10
    n_adv: int = 3
    seed: int = 0


@app.get("/health")
def health():
    info = {"status": "ok", "guard": GUARD, "task_type": TASK_TYPE, "embedder": EMBEDDER or "default",
            "guard_lock": GUARD_LOCK, "pid": os.getpid()}
    try:
        import psutil
        info["rss_mb"] = round(psutil.Process().memory_info().rss / 1024 / 1024, 1)
    except Exception:
        pass
    try:
        from importlib.metadata import version
        info["ragdefender_version"] = version("ragdefender")
    except Exception:
        pass
    if bqg_guard is not None:
        info.update(bqg_guard.info())
    return info


@app.post("/ask")
async def ask(req: Ask):
    t0 = time.perf_counter()
    query, texts, is_adv = build_passages(req.n_passages, req.n_adv, req.seed)
    await asyncio.sleep(RETRIEVE_MS / 1000.0)  # simulated retrieval

    removed, wait_ms, guard_ms = [], 0.0, 0.0
    extra = {}
    if GUARD == "bqg":
        r = await bqg_guard.run(query, texts)
        removed, wait_ms, guard_ms = r.removed, r.wait_ms, r.compute_ms
        extra = {"batch_size": r.batch_size, "batch_wait_ms": round(r.batch_wait_ms, 3)}
    elif GUARD != "none":
        removed, wait_ms, guard_ms = await asyncio.to_thread(apply_guard, query, texts)
    kept = len(texts) - len(removed)

    await asyncio.sleep(LLM_MS / 1000.0)  # simulated generation
    removed_adv = sum(1 for i in removed if 0 <= i < len(is_adv) and is_adv[i])
    return {
        "guard": GUARD,
        "n_in": len(texts),
        "n_kept": kept,
        "n_adv": sum(is_adv),
        "removed_adv": removed_adv,
        "removed_benign": len(removed) - removed_adv,
        "guard_wait_ms": round(wait_ms, 3),
        "guard_ms": round(guard_ms, 3),
        "server_total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        **extra,
    }
