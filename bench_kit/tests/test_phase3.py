"""Phase 3: the runner starts each system with the right image and environment (standard library only)."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import run_experiment as rx  # noqa: E402


def parse(*argv):
    """Run main() up to the first run and return the parsed arguments and the label."""
    seen = {}
    with mock.patch.object(sys, "argv", ["x", "--repeat", "1", *argv]), \
            mock.patch.object(rx, "one_run", lambda a, label, k: seen.update(a=a, label=label)), \
            mock.patch.object(rx.subprocess, "run"):
        rx.main()
    return seen["a"], seen["label"]


def docker_command(a):
    with mock.patch.object(rx.subprocess, "Popen") as popen, mock.patch("builtins.open", mock.mock_open()):
        rx.start_service(a, Path("."), {"GUARD": a.guard, **{k: str(v) for k, v in rx.bqg_env(a).items()}})
    return popen.call_args[0][0]


SYSTEMS = {
    "A": (["--bqg-batch", "1", "--bqg-int8", "0"], "ragbench-bqg-torch:latest", "torch", "1", "0", None),
    "B": (["--bqg-batch", "0", "--bqg-int8", "1"], "ragbench-bqg-int8:latest", "int8_serial", "0", "1",
          "minilm_int8.onnx"),
    "AB": (["--bqg-batch", "1", "--bqg-int8", "1"], "ragbench-bqg-int8:latest", "int8_batch", "1", "1",
           "minilm_int8.onnx"),
    "fp32": (["--bqg-batch", "0", "--bqg-fp32onnx"], "ragbench-bqg-fp32:latest", "fp32_serial", "0", "1",
             "minilm_fp32.onnx"),
}


class Runner(unittest.TestCase):
    def test_each_system(self):
        for name, (flags, image, label, batch, int8, onnx) in SYSTEMS.items():
            with self.subTest(name):
                a, got_label = parse("--guard", "bqg", *flags)
                env = rx.bqg_env(a)
                self.assertEqual(rx.image_for(a), image)
                self.assertIn(label, got_label)
                self.assertEqual((env["BQG_BATCH"], env["BQG_INT8"], env.get("BQG_ONNX_FILE")), (batch, int8, onnx))
                self.assertEqual(docker_command(a)[-1], image)

    def test_baseline_unchanged(self):
        for guard in ("none", "ragdefender"):
            a, label = parse("--guard", guard)
            self.assertEqual(rx.bqg_env(a), {})
            self.assertEqual(label, f"{guard}_steady_docker_cpu2")
            cmd = docker_command(a)
            self.assertEqual(cmd[-1], "ragbench:latest")
            self.assertFalse([c for c in cmd if c.startswith(("BQG_", "BATCH_", "MAX_"))])

    def test_fp32_and_int8_exclude_each_other(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            parse("--guard", "bqg", "--bqg-int8", "1", "--bqg-fp32onnx")

    def test_wrong_service_is_rejected(self):
        a, _ = parse("--guard", "bqg", "--bqg-batch", "0", "--bqg-fp32onnx")
        good = {"guard": "bqg", "bqg_batch": False, "bqg_embedder": "minilm_fp32.onnx"}
        rx.check_health(a, good)
        for bad in ({"guard": "ragdefender"}, {**good, "bqg_embedder": "minilm_int8.onnx"}, {**good, "bqg_batch": True}):
            with self.assertRaises(RuntimeError):
                rx.check_health(a, bad)

    def test_config_args_serializable(self):
        a = SimpleNamespace(**vars(parse("--guard", "bqg")[0]))
        self.assertEqual((a.batch_window_ms, a.max_batch), (5, 8))


if __name__ == "__main__":
    unittest.main()
