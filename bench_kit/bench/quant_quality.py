"""How far are the ONNX / INT8 embeddings from the PyTorch ones, and how long are real passages?

Runs in the development image. /data is the RAGDefender artifacts folder (read-only; attack passages written by
the artifact's authors, used here only as realistic text):
  docker run --rm --network none -e HF_HUB_OFFLINE=1 -v "<kit>:/kit" -v "<artifacts>:/data:ro" -w /app \
      -e PYTHONPATH=/app ragbench-bqg-dev python /kit/bench/quant_quality.py

Writes results/gate2/quant_quality.json.
"""
import json
import random
import statistics as st
from pathlib import Path

import numpy as np

from ragdefender import load_embedder
from ragdefender.embedders import DEFAULT_EMBEDDER
from service.onnx_embedder import OnnxEmbedder

KIT = Path(__file__).resolve().parent.parent
MODELS = KIT / "models"
FILES = {"fp32_onnx": "minilm_fp32.onnx", "int8": "minilm_int8.onnx", "int8_perchannel": "minilm_int8_perchannel.onnx"}


def synthetic_texts():
    from service.app import build_passages
    import csv

    seen = {}
    for name in ("default", "mixed"):
        for r in csv.DictReader(open(KIT / "results" / "gate1" / f"decisions_{name}.csv")):
            for t in build_passages(int(r["n_passages"]), int(r["n_adv"]), int(r["seed"]))[1]:
                seen[t] = 1
    return list(seen)


def artifact_texts(limit=3000):
    root = Path("/data")
    texts = set()
    for sub in ("tan", "GARAG", "poisoned_corpus", "results/golden"):
        for p in (root / sub).rglob("*.txt"):
            for line in p.read_text(errors="ignore").splitlines():
                line = line.strip()
                if len(line) > 20:
                    texts.add(line)
    texts = sorted(texts)
    random.Random(0).shuffle(texts)
    return texts[:limit]


def pct(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def stats(v):
    v = list(map(float, v))
    return {"n": len(v), "mean": st.mean(v), "min": min(v), "p1": pct(v, 1), "p5": pct(v, 5), "p50": pct(v, 50)}


def encode_chunks(fn, texts, size=32):
    return np.vstack([np.asarray(fn(texts[i:i + size])) for i in range(0, len(texts), size)])


def main():
    st_model = load_embedder(DEFAULT_EMBEDDER, device="cpu")
    tok = st_model.tokenizer
    groups = {"synthetic_passages": synthetic_texts(), "artifact_attack_and_golden_passages": artifact_texts()}
    models = {k: OnnxEmbedder(MODELS / f, MODELS / "tokenizer.json") for k, f in FILES.items() if (MODELS / f).exists()}
    capped = OnnxEmbedder(MODELS / "minilm_fp32.onnx", MODELS / "tokenizer.json", max_length=128)

    out = {"groups": {}}
    for gname, texts in groups.items():
        lens = [len(x) for x in tok(texts, truncation=False)["input_ids"]]
        ref = encode_chunks(lambda t: st_model.encode(t, convert_to_tensor=True).numpy(), texts)
        g = {"texts": len(texts),
             "tokens_per_passage": {"mean": st.mean(lens), "p50": pct(lens, 50), "p95": pct(lens, 95), "max": max(lens),
                                    "share_over_128_pct": 100 * sum(x > 128 for x in lens) / len(lens),
                                    "share_over_256_pct": 100 * sum(x > 256 for x in lens) / len(lens)},
             "cosine_to_pytorch_fp32": {}}
        for k, m in models.items():
            emb = encode_chunks(m.encode, texts)
            g["cosine_to_pytorch_fp32"][k] = stats((ref * emb).sum(axis=1))
        emb = encode_chunks(capped.encode, texts)
        g["cosine_to_pytorch_fp32"]["fp32_onnx_cut_at_128_tokens"] = stats((ref * emb).sum(axis=1))
        out["groups"][gname] = g
        print(gname, json.dumps(g["tokens_per_passage"]), flush=True)
    (KIT / "results" / "gate2" / "quant_quality.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
