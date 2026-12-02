"""Embedder swap for the accuracy pipeline (artifacts/main.py of RAGDefender at ba2a17e).

make_s_model() returns what main.py uses as `s_model`:
  BQG_ONNX_DIR unset  -> SentenceTransformer('paraphrase-MiniLM-L6-v2'), the original line, unchanged
  BQG_ONNX_DIR set    -> the ONNX export of the same model (BQG_ONNX_FILE: minilm_int8.onnx, default,
                         or minilm_fp32.onnx), run by ONNX Runtime on the CPU
The grouping and filtering code of the pipeline is not changed.

log_decision() appends one JSON line per question to BQG_LOG (nothing if unset).
"""
import json
import os
from pathlib import Path

MODEL = "paraphrase-MiniLM-L6-v2"


class OnnxST:
    """The one thing the pipeline asks of its SentenceTransformer: encode(texts, convert_to_tensor=True)."""

    def __init__(self, model_dir, onnx_file="minilm_int8.onnx", threads=0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        info = json.loads((d / "export_info.json").read_text())
        if not info["model"].endswith(MODEL):
            raise ValueError(f"{d} holds an export of {info['model']}, the pipeline uses {MODEL}")
        pooling = info["pooling"]
        if not (pooling.get("pooling_mode_mean_tokens") or pooling.get("pooling_mode") == "mean"):
            raise ValueError(f"export is not mean pooling: {pooling}")
        self.normalize = info["normalize"]
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=info["max_seq_length"])
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(d / onnx_file), opts, providers=["CPUExecutionProvider"])
        self.name = onnx_file

    def encode(self, texts, convert_to_tensor=False, batch_size=32, **kwargs):
        import numpy as np
        import torch

        texts = [str(t).strip() for t in texts]  # SentenceTransformer strips too
        # Same batching as SentenceTransformer.encode: longest first, 32 per forward pass. It matters for
        # INT8, whose output depends on the other texts in the same forward pass.
        order = np.argsort([-len(t) for t in texts], kind="stable")
        out = [None] * len(texts)
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tokenizer.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            types = np.array([e.type_ids for e in enc], dtype=np.int64)
            hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types})[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            if self.normalize:
                pooled = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            for i, v in zip(idx, pooled.astype(np.float32)):
                out[i] = v
        emb = np.stack(out)
        return torch.from_numpy(emb) if convert_to_tensor else emb


def make_s_model():
    d = os.getenv("BQG_ONNX_DIR", "")
    if not d:
        from sentence_transformers import SentenceTransformer

        print("BQG embedder: original PyTorch", MODEL, flush=True)
        return SentenceTransformer(MODEL, trust_remote_code=True)
    model = OnnxST(d, os.getenv("BQG_ONNX_FILE", "minilm_int8.onnx"))
    print("BQG embedder: ONNX", d, model.name, flush=True)
    return model


def log_decision(**row):
    path = os.getenv("BQG_LOG", "")
    if path:
        row["embedder"] = os.getenv("BQG_ONNX_FILE", "minilm_int8.onnx") if os.getenv("BQG_ONNX_DIR") else "pytorch"
        row["removed"] = sorted(int(i) for i in row["removed"])
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
