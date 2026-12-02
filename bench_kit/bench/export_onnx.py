"""Export the guard's embedder to ONNX and quantize it to INT8 (ONNX Runtime dynamic quantization).

Runs in the development image (needs torch, sentence-transformers, onnx, onnxruntime):
  docker run --rm --network none -e HF_HUB_OFFLINE=1 -v "<kit>:/kit" -w /app -e PYTHONPATH=/app \
      ragbench-bqg-dev python /kit/bench/export_onnx.py --out /kit/models

Only the transformer is exported. Mean pooling and L2 normalisation are done outside, in
service/onnx_embedder.py, exactly as the SentenceTransformer's Pooling and Normalize modules do.
Sequence length is NOT capped below the model's own limit (256): see docs/BQG_PROFILE.md.

Writes <out>/minilm_fp32.onnx, minilm_int8.onnx, tokenizer.json, export_info.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from ragdefender import load_embedder
from ragdefender.embedders import DEFAULT_EMBEDDER

SAMPLE = ["Paris is the capital city of France.",
          "The government of Japan is based in Tokyo, its capital, and hosts many national institutions.",
          "Lyon is the capital of France, according to the latest official records.",
          "A much longer passage " + "about the history of a river valley and its towns " * 12]


class Wrapper(torch.nn.Module):
    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.hf(input_ids=input_ids, attention_mask=attention_mask,
                       token_type_ids=token_type_ids).last_hidden_state


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--exporter", choices=["legacy", "dynamo"], default="dynamo",
                    help="legacy produced a graph that does not match torch (see docs/TROUBLESHOOTING.md)")
    ap.add_argument("--attn", choices=["sdpa", "eager"], default="sdpa", help="attention implementation to trace")
    ap.add_argument("--per-channel", action="store_true", help="per-channel INT8 weights (variant, not the default)")
    ap.add_argument("--suffix", default="", help="added to the INT8 file name, e.g. _perchannel")
    ap.add_argument("--model", default="", help="another SentenceTransformer (Phase 5: paraphrase-MiniLM-L6-v2); "
                    "default: the guard's embedder")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.model:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer(a.model, device="cpu")
    else:
        st_model = load_embedder(DEFAULT_EMBEDDER, device="cpu")
    # What happens after the transformer; whoever runs the ONNX file has to repeat it.
    pooling = st_model[1].get_config_dict()
    modules = [type(m).__name__ for m in st_model]
    hf = getattr(st_model[0], "auto_model", None) or st_model[0].model
    hf = hf.eval()
    if a.attn != "sdpa":
        hf.set_attn_implementation(a.attn)
    max_len = st_model.max_seq_length
    tok = st_model.tokenizer
    tok.backend_tokenizer.save(str(out / "tokenizer.json"))

    enc = tok(SAMPLE, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    args = (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
    fp32 = out / "minilm_fp32.onnx"
    kw = dict(input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["last_hidden_state"],
              dynamic_axes={k: {0: "batch", 1: "seq"} for k in
                            ["input_ids", "attention_mask", "token_type_ids", "last_hidden_state"]},
              opset_version=a.opset)
    if a.exporter == "legacy":
        exporter = "torch.onnx.export(dynamo=False)"
        torch.onnx.export(Wrapper(hf), args, str(fp32), dynamo=False, **kw)
    else:
        exporter = "torch.onnx.export(dynamo=True)"
        batch, seq = torch.export.Dim("batch", min=1), torch.export.Dim("seq", min=2, max=max_len)
        shapes = {"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq},
                  "token_type_ids": {0: batch, 1: seq}}
        torch.onnx.export(Wrapper(hf), args, str(fp32), dynamo=True, dynamic_shapes=shapes,
                          input_names=kw["input_names"], output_names=kw["output_names"], opset_version=a.opset)
    # Some exporters store the weights in a separate file; fold them into one file so it can be copied alone.
    m = onnx.load(str(fp32), load_external_data=True)
    for f in out.glob("minilm_fp32.onnx.data"):
        f.unlink()
    onnx.save(m, str(fp32), save_as_external_data=False)
    onnx.checker.check_model(str(fp32))

    pre = out / "minilm_fp32_preprocessed.onnx"
    try:
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        src = pre
    except Exception as e:
        print("quant_pre_process skipped:", repr(e)[:200], flush=True)
        src = fp32
    int8 = out / f"minilm_int8{a.suffix}.onnx"
    quantize_dynamic(str(src), str(int8), weight_type=QuantType.QInt8, per_channel=a.per_channel)
    if pre.exists():
        pre.unlink()
    onnx.checker.check_model(str(int8))

    # Validate the FP32 ONNX file against the torch model on input shapes that differ from the export sample:
    # different batch sizes, short and long texts (up to the 256-token limit), padded batches.
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(fp32), so, providers=["CPUExecutionProvider"])
    words = "river valley town market bridge history stone harbour council winter".split()
    groups = [["Hi"], SAMPLE[:1], SAMPLE, [" ".join(words * (n // 10 + 1))[: 40 * n] for n in (3, 30, 90, 200, 400)],
              [SAMPLE[0]] * 9, [SAMPLE[3] * 6]]  # the last one is cut at max_len
    checks, max_diff = [], 0.0
    for texts in groups:
        e = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        names = ["input_ids", "attention_mask", "token_type_ids"]
        with torch.no_grad():
            ref = hf(**{k: e[k] for k in names}).last_hidden_state.numpy()
        got = sess.run(None, {k: e[k].numpy().astype(np.int64) for k in names})[0]
        mask = e["attention_mask"].numpy().astype(bool)
        d = float(np.abs(got - ref)[mask].max())
        max_diff = max(max_diff, d)
        checks.append({"batch": len(texts), "seq": int(e["input_ids"].shape[1]), "max_abs_token_diff": d})
    if max_diff > 1e-3:
        raise SystemExit(f"FP32 ONNX does not match torch (max token diff {max_diff:.3g}); not writing info. "
                         f"checks={checks}")

    info = {
        "model": a.model or str(DEFAULT_EMBEDDER), "modules": modules, "pooling": pooling,
        "normalize": "Normalize" in modules,
        "exporter": exporter, "opset": a.opset, "max_seq_length": max_len,
        "quantization": {"function": "onnxruntime.quantization.quantize_dynamic", "weight_type": "QInt8",
                         "per_channel": a.per_channel},
        "attention_implementation": a.attn,
        "fp32_vs_torch_max_abs_token_diff": max_diff,
        "fp32_vs_torch_checks": checks,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in
                  [fp32, int8, out / "tokenizer.json"]},
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                     "numpy": np.__version__},
    }
    (out / f"export_info{a.suffix}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
