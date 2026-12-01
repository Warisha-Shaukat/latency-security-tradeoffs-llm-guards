"""ONNX Runtime embedder and the NumPy stand-ins that let RAGDefender run without PyTorch (BQG component B).

OnnxEmbedder reproduces what SentenceTransformer('all-MiniLM-L6-v2') does, with no torch:
  tokenizer.json (HF `tokenizers`, truncation at the model's own 256 tokens, padding to the longest text)
  -> ONNX transformer -> mean pooling over the attention mask -> L2 normalisation.

The installed ragdefender package needs two torch-like things from its embeddings, which this file supplies:
  * NpEmb: a NumPy array with .cpu().detach().numpy() (Stage 1 calls that before AgglomerativeClustering).
  * a `sentence_transformers.util.cos_sim` (Stage 2 imports it at call time), installed only when
    sentence_transformers cannot be imported, or when forced for testing.
The package's grouping and identification code is not modified. The multi_hop path uses torch directly
and is not supported without it.
"""
import sys
import types

import numpy as np


class NpEmb(np.ndarray):
    """ndarray that answers the few torch-tensor calls RAGDefender makes on its embeddings."""

    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _normalize(x, eps=1e-12):  # same as torch.nn.functional.normalize(x, p=2, dim=1)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def cos_sim(a, b):
    """Same as sentence_transformers.util.cos_sim, in NumPy float32."""
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    a = a[None, :] if a.ndim == 1 else a
    b = b[None, :] if b.ndim == 1 else b
    return _normalize(a) @ _normalize(b).T


def install_numpy_cos_sim(force=False):
    """Provide `sentence_transformers.util.cos_sim` when the real package is unavailable (or force=True).

    Returns True if the stand-in was installed.
    """
    if not force:
        try:
            import sentence_transformers  # noqa: F401
            return False
        except ImportError:
            pass
    pkg = types.ModuleType("sentence_transformers")
    util = types.ModuleType("sentence_transformers.util")
    util.cos_sim = cos_sim
    pkg.util = util
    pkg.__doc__ = "NumPy stand-in installed by service/onnx_embedder.py (only util.cos_sim exists)"
    sys.modules["sentence_transformers"] = pkg
    sys.modules["sentence_transformers.util"] = util
    return True


class OnnxEmbedder:
    def __init__(self, model_path, tokenizer_path, max_length=256, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.max_length = max_length
        self.model_path = str(model_path)

    def token_ids(self, texts):
        return [e.ids for e in self.tokenizer.encode_batch(list(texts))]

    def encode(self, texts, convert_to_tensor=True, batch_size=None, **kwargs):
        """One forward pass over all texts. Returns an (n, 384) float32 NpEmb of unit vectors.

        `convert_to_tensor` and `batch_size` exist only so this can stand in for SentenceTransformer.encode.
        """
        enc = self.tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        types_ = np.array([e.type_ids for e in enc], dtype=np.int64)
        hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types_})[0]
        m = mask[:, :, None].astype(np.float32)
        pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        return _normalize(pooled).astype(np.float32).view(NpEmb)
