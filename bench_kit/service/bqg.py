"""Batched Quantized Guard (BQG). RAGDefender's grouping/filtering, with a different way of embedding.

Component A (BQG_BATCH=1): requests queue up; ONE worker thread takes them in FIFO order, waits up to
BATCH_WINDOW_MS (measured from the oldest request's arrival) or until MAX_BATCH requests, embeds all of
their passages in one forward pass, then runs the unmodified ``RAGDefender.defend`` once per request on
that request's own embeddings.

BQG_BATCH=0: one request at a time under a global lock, as in the baseline (used to isolate component B).

Component B (BQG_INT8=1): the embedder is the INT8 ONNX model run by ONNX Runtime (service/onnx_embedder.py).

The installed ragdefender package is not modified. Embeddings are injected through its public
``embedder=`` argument (see PrecomputedEmbedder).
"""
import asyncio
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass

_now = time.perf_counter


@dataclass
class GuardResult:
    removed: list
    wait_ms: float        # time in the guard that was not this request's compute
    compute_ms: float     # shared forward pass + this request's own grouping/filtering
    batch_size: int       # requests that shared the forward pass
    batch_wait_ms: float  # part of wait_ms spent while the worker was still collecting the batch


@dataclass
class _Job:
    query: str
    texts: list
    future: Future
    t_submit: float


class BatchScheduler:
    """Micro-batching scheduler.

    embed(list_of_text_lists) -> one embeddings object per text list, in the same order.
    decide(query, texts, embeddings) -> removed indices.
    Both are only ever called from the single worker thread.
    """

    def __init__(self, embed, decide, window_ms=5.0, max_batch=8):
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        if window_ms < 0:
            raise ValueError("window_ms must be >= 0")
        self._embed = embed
        self._decide = decide
        self.window_s = window_ms / 1000.0
        self.max_batch = max_batch
        self._queue = queue.Queue()
        self._closed = False
        self._close_lock = threading.Lock()  # so nothing can be queued behind the stop marker
        self._thread = threading.Thread(target=self._run, name="bqg-batcher", daemon=True)
        self._thread.start()

    def submit(self, query, texts):
        """Queue one request. Never blocks. Returns a Future that resolves to a GuardResult."""
        with self._close_lock:
            if self._closed:
                raise RuntimeError("scheduler is closed")
            job = _Job(query, list(texts), Future(), _now())
            self._queue.put(job)
        return job.future

    def close(self, timeout=30.0):
        """Finish everything already queued, then stop the worker."""
        with self._close_lock:
            if not self._closed:
                self._closed = True
                self._queue.put(None)
        self._thread.join(timeout)

    def _run(self):
        while True:
            first = self._queue.get()
            if first is None:
                return
            t_collect = _now()
            batch, stop = self._collect(first)
            self._process(batch, t_collect)
            if stop:
                return

    def _collect(self, first):
        """FIFO batch starting with `first`. Requests already waiting are taken even if the window is over."""
        batch = [first]
        deadline = first.t_submit + self.window_s
        while len(batch) < self.max_batch:
            remaining = deadline - _now()
            try:
                job = self._queue.get(timeout=remaining) if remaining > 0 else self._queue.get_nowait()
            except queue.Empty:
                break
            if job is None:
                return batch, True
            batch.append(job)
        return batch, False

    def _process(self, batch, t_collect):
        # Skip requests whose caller gave up; after this call a future can no longer be cancelled.
        batch = [j for j in batch if j.future.set_running_or_notify_cancel()]
        if not batch:
            return
        t_start = _now()
        try:
            embeddings = self._embed([j.texts for j in batch])
            if len(embeddings) != len(batch):
                raise RuntimeError(f"embed returned {len(embeddings)} results for {len(batch)} requests")
        except Exception as e:
            for j in batch:
                j.future.set_exception(e)
            return
        embed_s = _now() - t_start
        for job, emb in zip(batch, embeddings):
            t0 = _now()
            try:
                removed = self._decide(job.query, job.texts, emb)
            except Exception as e:  # one bad request must not fail its neighbours
                job.future.set_exception(e)
                continue
            t1 = _now()
            compute = embed_s + (t1 - t0)
            job.future.set_result(GuardResult(
                removed=removed,
                wait_ms=(t1 - job.t_submit - compute) * 1000.0,
                compute_ms=compute * 1000.0,
                batch_size=len(batch),
                batch_wait_ms=max(0.0, t_start - max(job.t_submit, t_collect)) * 1000.0,
            ))


class PrecomputedEmbedder:
    """Stands in for the SentenceTransformer inside RAGDefender and returns embeddings computed earlier.

    Holds one request at a time, so it must only be used by one thread at a time.
    """

    def __init__(self):
        self._texts = None
        self._embeddings = None

    def load(self, texts, embeddings):
        self._texts, self._embeddings = list(texts), embeddings

    def clear(self):
        self._texts = self._embeddings = None

    def encode(self, texts, convert_to_tensor=False, **kwargs):
        # Fail loudly rather than ever hand one request another request's embeddings.
        if self._embeddings is None or list(texts) != self._texts:
            raise RuntimeError("no precomputed embeddings for these texts")
        return self._embeddings


class RagDefenderBackend:
    """The real embedder plus an unmodified RAGDefender that reads from PrecomputedEmbedder.

    onnx_model=None: the baseline's PyTorch SentenceTransformer.
    onnx_model=<file>: the ONNX model (INT8 or FP32) through ONNX Runtime, see service/onnx_embedder.py.
    Environment switches for testing (not needed in a PyTorch-free image):
      BQG_NO_TORCH=1          make `import torch` fail, to measure and test without PyTorch
      BQG_FORCE_NUMPY_SHIM=1  use the NumPy cos_sim stand-in even when sentence_transformers is available
    """

    def __init__(self, task_type="single_hop", embedder="", onnx_model=None, tokenizer=None, threads=2):
        import os
        import sys

        self.onnx = onnx_model is not None
        if self.onnx:
            if task_type != "single_hop" and (os.getenv("BQG_NO_TORCH") == "1"):
                raise ValueError("task_type multi_hop needs torch; it is not supported without it")
            if os.getenv("BQG_NO_TORCH") == "1":
                sys.modules["torch"] = None  # any later `import torch` raises ImportError
            from service.onnx_embedder import OnnxEmbedder, install_numpy_cos_sim

            install_numpy_cos_sim(force=os.getenv("BQG_FORCE_NUMPY_SHIM") == "1")
        from ragdefender import RAGDefender, load_embedder
        from ragdefender.embedders import DEFAULT_EMBEDDER

        if self.onnx:
            if embedder:
                raise ValueError("EMBEDDER is not supported together with BQG_INT8=1 (only the default MiniLM is exported)")
            self.model = OnnxEmbedder(onnx_model, tokenizer, threads=threads)
        else:
            # Loaded exactly the way RAGDefender() loads it in the baseline.
            self.model = load_embedder(embedder or DEFAULT_EMBEDDER, device="auto")
        self.slot = PrecomputedEmbedder()
        self.defender = RAGDefender(embedder=self.slot, task_type=task_type)

    def embed(self, text_lists):
        if len(text_lists) == 1:  # same call as the baseline, so the same embeddings
            return [self.model.encode(text_lists[0], convert_to_tensor=True)]
        flat = [t for texts in text_lists for t in texts]
        # batch_size=len(flat): one forward pass (the library default would split at 32 texts).
        out = self.model.encode(flat, convert_to_tensor=True, batch_size=len(flat))
        sizes = [len(texts) for texts in text_lists]
        if self.onnx:
            import numpy as np
            from service.onnx_embedder import NpEmb

            return [p.view(NpEmb) for p in np.split(np.asarray(out), np.cumsum(sizes)[:-1])]
        return list(out.split(sizes))

    def decide(self, query, texts, embeddings):
        self.slot.load(texts, embeddings)
        try:
            _, removed = self.defender.defend(query, texts, return_indices=True)
        finally:
            self.slot.clear()
        return [int(i) for i in removed]


class BQGGuard:
    """What the service uses when GUARD=bqg."""

    def __init__(self, task_type="single_hop", embedder="", batch=True, int8=False,
                 window_ms=5.0, max_batch=8, lock=True, backend=None, model_dir=None, onnx_file=None):
        import os

        self.batch, self.int8 = batch, int8
        self.embedder_file = "torch"
        self.window_ms, self.max_batch = window_ms, max_batch
        if backend is None and int8:
            # BQG_MODEL_DIR holds minilm_int8.onnx and tokenizer.json (written by bench/export_onnx.py).
            d = model_dir or os.getenv("BQG_MODEL_DIR", "/app/models")
            f = onnx_file or os.getenv("BQG_ONNX_FILE", "minilm_int8.onnx")
            self.embedder_file = f
            for p in (os.path.join(d, f), os.path.join(d, "tokenizer.json")):
                if not os.path.exists(p):
                    raise FileNotFoundError(f"BQG_INT8=1 needs {p}; create it with bench/export_onnx.py")
            backend = RagDefenderBackend(task_type, embedder, onnx_model=os.path.join(d, f),
                                         tokenizer=os.path.join(d, "tokenizer.json"),
                                         threads=int(os.getenv("BQG_ORT_THREADS", "2")))
        self.backend = backend or RagDefenderBackend(task_type, embedder)
        self._lock = threading.Lock() if lock else None
        self.scheduler = (BatchScheduler(self.backend.embed, self.backend.decide, window_ms, max_batch)
                          if batch else None)
        if not batch and not lock:
            raise ValueError("BQG_BATCH=0 needs GUARD_LOCK=1: the shared embedding slot holds one request")

    def _serial(self, query, texts):
        t0 = _now()
        with self._lock:
            t1 = _now()
            removed = self.backend.decide(query, texts, self.backend.embed([texts])[0])
        t2 = _now()
        return GuardResult(removed, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, 1, 0.0)

    def run_sync(self, query, texts):
        if self.scheduler:
            return self.scheduler.submit(query, texts).result()
        return self._serial(query, texts)

    async def run(self, query, texts):
        """Awaitable version; never blocks the event loop."""
        if self.scheduler:
            return await asyncio.wrap_future(self.scheduler.submit(query, texts))
        return await asyncio.to_thread(self._serial, query, texts)

    def info(self):
        import sys

        # bqg_int8 means "ONNX embedder in use" (BQG_INT8=1); bqg_embedder says which model file it runs.
        return {"bqg_batch": self.batch, "bqg_int8": self.int8, "bqg_embedder": self.embedder_file,
                "torch_loaded": sys.modules.get("torch") is not None, "batch_window_ms": self.window_ms,
                "max_batch": self.max_batch}

    def close(self):
        if self.scheduler:
            self.scheduler.close()
