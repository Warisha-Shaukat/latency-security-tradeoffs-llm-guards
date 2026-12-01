"""Tests for service/bqg.py (standard library unittest, so the image needs nothing extra).

Run inside the image, from the kit root:
  docker run --rm --network none --cpus 2 --memory 4g -v "<kit>:/kit:ro" -v "<kit>/service:/app/service:ro" \
      -w /app -e PYTHONPATH=/app ragbench python -m unittest discover -s /kit/tests -v

Scheduler tests use fake embed/decide functions. The Real* tests need ragdefender and its embedder.
"""
import asyncio
import importlib.util
import random
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, wait

from service.bqg import BatchScheduler, BQGGuard, PrecomputedEmbedder

HAVE_RD = importlib.util.find_spec("ragdefender") is not None
TIMEOUT = 20.0


class Fake:
    """embed() tags every text; decide() checks the tags are its own and records the order."""

    def __init__(self, delay=0.0, gate=None):
        self.delay, self.gate = delay, gate
        self.batches, self.decided, self.threads = [], [], set()
        self.entered = threading.Event()

    def embed(self, text_lists):
        self.threads.add(threading.get_ident())
        self.batches.append([t[0] for t in text_lists])
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(TIMEOUT)
        time.sleep(self.delay)
        return [[("emb", t) for t in texts] for texts in text_lists]

    def decide(self, query, texts, emb):
        self.threads.add(threading.get_ident())
        assert emb == [("emb", t) for t in texts], "got another request's embeddings"
        self.decided.append(query)
        return [int(query)]


def texts_for(i, n=3):
    return [f"{i}-{k}" for k in range(n)]


class SchedulerTest(unittest.TestCase):
    def make(self, fake, **kw):
        s = BatchScheduler(fake.embed, fake.decide, **kw)
        self.addCleanup(s.close, 5)
        return s

    def test_each_request_gets_its_own_result_in_fifo_order(self):
        fake = Fake(delay=0.001)
        s = self.make(fake, window_ms=2, max_batch=8)
        rng = random.Random(0)
        futures = [s.submit(str(i), texts_for(i, rng.randint(1, 20))) for i in range(100)]
        for i, f in enumerate(futures):
            self.assertEqual(f.result(TIMEOUT).removed, [i])
        self.assertEqual(fake.decided, [str(i) for i in range(100)])
        self.assertEqual(len(fake.threads), 1, "embed/decide must stay on one worker thread")

    def test_max_batch_is_respected_and_backlog_is_batched(self):
        gate = threading.Event()
        fake = Fake(gate=gate)
        s = self.make(fake, window_ms=1, max_batch=8)
        first = s.submit("0", texts_for(0))
        self.assertTrue(fake.entered.wait(TIMEOUT))  # worker is now busy with batch 1
        rest = [s.submit(str(i), texts_for(i)) for i in range(1, 20)]
        time.sleep(0.02)  # let the window of the backlog expire
        gate.set()
        results = [f.result(TIMEOUT) for f in [first] + rest]
        self.assertEqual([len(b) for b in fake.batches], [1, 8, 8, 3])
        self.assertEqual([r.batch_size for r in results], [1] + [8] * 16 + [3] * 3)

    def test_full_batch_does_not_wait_for_the_window(self):
        fake = Fake()
        s = self.make(fake, window_ms=10_000, max_batch=4)
        t0 = time.perf_counter()
        futures = [s.submit(str(i), texts_for(i)) for i in range(4)]
        self.assertEqual([f.result(TIMEOUT).batch_size for f in futures], [4] * 4)
        self.assertLess(time.perf_counter() - t0, 2.0)

    def test_lone_request_waits_the_window_and_no_longer(self):
        fake = Fake()
        s = self.make(fake, window_ms=200, max_batch=8)
        t0 = time.perf_counter()
        r = s.submit("0", texts_for(0)).result(TIMEOUT)
        elapsed = time.perf_counter() - t0
        self.assertGreaterEqual(elapsed, 0.19)
        self.assertLess(elapsed, 0.8)
        self.assertEqual(r.batch_size, 1)
        self.assertGreaterEqual(r.batch_wait_ms, 190)
        self.assertGreaterEqual(r.wait_ms, r.batch_wait_ms - 1)

    def test_window_groups_close_arrivals_and_separates_late_ones(self):
        fake = Fake()
        s = self.make(fake, window_ms=300, max_batch=8)
        a = s.submit("0", texts_for(0))
        time.sleep(0.05)
        b = s.submit("1", texts_for(1))
        time.sleep(0.6)  # past the first window
        c = s.submit("2", texts_for(2))
        self.assertEqual([x.result(TIMEOUT).batch_size for x in (a, b, c)], [2, 2, 1])

    def test_200_concurrent_requests_from_threads(self):
        fake = Fake(delay=0.002)
        s = self.make(fake, window_ms=5, max_batch=8)
        barrier = threading.Barrier(200)

        def call(i):
            barrier.wait(TIMEOUT)
            return i, s.submit(str(i), texts_for(i)).result(TIMEOUT)

        with ThreadPoolExecutor(200) as ex:
            results = list(ex.map(call, range(200)))
        self.assertTrue(all(r.removed == [i] for i, r in results))
        self.assertEqual(sorted(map(int, fake.decided)), list(range(200)), "lost or repeated request")
        self.assertTrue(all(len(b) <= 8 for b in fake.batches))

    def test_200_concurrent_coroutines_do_not_block_the_event_loop(self):
        fake = Fake(delay=0.02)

        async def main():
            guard = BQGGuard(batch=True, window_ms=5, max_batch=8, backend=fake)
            ticks = []

            async def heartbeat():
                while True:
                    ticks.append(time.perf_counter())
                    await asyncio.sleep(0.005)

            hb = asyncio.create_task(heartbeat())
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*[guard.run(str(i), texts_for(i)) for i in range(200)]), TIMEOUT)
            finally:
                hb.cancel()
                guard.close()
            return results, ticks

        results, ticks = asyncio.run(main())
        self.assertEqual([r.removed for r in results], [[i] for i in range(200)])
        self.assertGreater(len(ticks), 20)
        self.assertLess(max(b - a for a, b in zip(ticks, ticks[1:])), 0.25)

    def test_embed_failure_fails_that_batch_only(self):
        fake = Fake()
        good = fake.embed

        def embed(text_lists):
            if any(t[0].startswith("0-") for t in text_lists):
                raise ValueError("boom")
            return good(text_lists)

        s = BatchScheduler(embed, fake.decide, window_ms=1, max_batch=1)
        self.addCleanup(s.close, 5)
        bad, ok = s.submit("0", texts_for(0)), s.submit("1", texts_for(1))
        self.assertIsInstance(bad.exception(TIMEOUT), ValueError)
        self.assertEqual(ok.result(TIMEOUT).removed, [1])

    def test_decide_failure_fails_that_request_only(self):
        fake = Fake()

        def decide(query, texts, emb):
            if query == "1":
                raise ValueError("boom")
            return fake.decide(query, texts, emb)

        s = BatchScheduler(fake.embed, decide, window_ms=100, max_batch=3)
        self.addCleanup(s.close, 5)
        f = [s.submit(str(i), texts_for(i)) for i in range(3)]
        self.assertEqual(f[0].result(TIMEOUT).removed, [0])
        self.assertIsInstance(f[1].exception(TIMEOUT), ValueError)
        self.assertEqual(f[2].result(TIMEOUT).removed, [2])

    def test_cancelled_request_is_skipped(self):
        gate = threading.Event()
        fake = Fake(gate=gate)
        s = self.make(fake, window_ms=1, max_batch=8)
        a = s.submit("0", texts_for(0))
        self.assertTrue(fake.entered.wait(TIMEOUT))
        b, c = s.submit("1", texts_for(1)), s.submit("2", texts_for(2))
        self.assertTrue(b.cancel())
        gate.set()
        self.assertEqual(a.result(TIMEOUT).removed, [0])
        self.assertEqual(c.result(TIMEOUT).removed, [2])
        self.assertEqual(fake.decided, ["0", "2"])

    def test_close_finishes_queued_work_then_rejects(self):
        fake = Fake(delay=0.01)
        s = BatchScheduler(fake.embed, fake.decide, window_ms=50, max_batch=4)
        futures = [s.submit(str(i), texts_for(i)) for i in range(10)]
        s.close(TIMEOUT)
        done, pending = wait(futures, timeout=0)
        self.assertEqual((len(done), len(pending)), (10, 0))
        with self.assertRaises(RuntimeError):
            s.submit("x", texts_for(0))

    def test_precomputed_embedder_refuses_other_texts(self):
        slot = PrecomputedEmbedder()
        with self.assertRaises(RuntimeError):
            slot.encode(["a"])
        slot.load(["a"], "E")
        self.assertEqual(slot.encode(["a"], convert_to_tensor=True), "E")
        with self.assertRaises(RuntimeError):
            slot.encode(["b"])
        slot.clear()
        with self.assertRaises(RuntimeError):
            slot.encode(["a"])


@unittest.skipUnless(HAVE_RD, "ragdefender not installed")
class RealBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ragdefender import RAGDefender
        from service.app import build_passages
        from service.bqg import RagDefenderBackend

        cls.build = staticmethod(build_passages)
        cls.baseline = RAGDefender(task_type="single_hop")
        cls.backend = RagDefenderBackend("single_hop")

    def test_batch_of_one_gives_the_baseline_embeddings_exactly(self):
        import torch

        for n in (5, 10, 50):
            for seed in range(5):
                _, texts, _ = self.build(n, 3, seed)
                expected = self.baseline.embedder.encode(texts, convert_to_tensor=True)
                (got,) = self.backend.embed([texts])
                self.assertTrue(torch.equal(got, expected), f"n={n} seed={seed}")

    def test_batched_embeddings_are_split_in_order(self):
        reqs = [self.build(n, 2, seed)[1] for seed, n in enumerate((5, 20, 1, 50, 10))]
        out = self.backend.embed(reqs)
        for texts, got in zip(reqs, out):
            expected = self.baseline.embedder.encode(texts, convert_to_tensor=True)
            self.assertEqual(tuple(got.shape), tuple(expected.shape))
            self.assertLess((got - expected).abs().max().item(), 1e-4)

    def test_concurrent_real_requests_match_the_baseline(self):
        rng = random.Random(1)
        reqs = [self.build(rng.choice((5, 10, 20)), 3, seed) for seed in range(64)]
        expected = [self.baseline.defend(q, t, return_indices=True)[1] for q, t, _ in reqs]
        s = BatchScheduler(self.backend.embed, self.backend.decide, window_ms=20, max_batch=8)
        self.addCleanup(s.close, 5)
        futures = [s.submit(q, t) for q, t, _ in reqs]
        results = [f.result(TIMEOUT) for f in futures]
        self.assertGreater(max(r.batch_size for r in results), 1)
        self.assertEqual([r.removed for r in results], [[int(i) for i in e] for e in expected])

    def test_serial_mode_matches_the_baseline(self):
        guard = BQGGuard(batch=False, backend=self.backend)
        for seed in range(20):
            q, t, _ = self.build(10, 3, seed)
            r = guard.run_sync(q, t)
            self.assertEqual(r.removed, [int(i) for i in self.baseline.defend(q, t, return_indices=True)[1]])
            self.assertEqual(r.batch_size, 1)


if __name__ == "__main__":
    unittest.main()
