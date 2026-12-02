"""Checks that can run without the BEIR corpora or a GPU. Runs in the development image:

  docker run --rm --network none -e HF_HUB_OFFLINE=1 -e HF_HOME=/kit/models/paraphrase/hf -v "<kit>:/kit" \
      -v "<pipeline artifacts at ba2a17e>:/art:ro" ragbench-bqg-dev python /kit/phase5/test_local.py

1. embedder parity on the artifact's attack passages: ONNX FP32 and INT8 against the PyTorch model
2. patch_main.py applies to the real main.py and the patched file compiles
3. precheck_defense.py runs end to end with the real main.py and top_similar_pairs; the corpus, queries and
   relevance labels are FAKE here, so its numbers mean nothing and are not kept
"""
import ast
import json
import py_compile
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
MODELS = KIT / "models" / "paraphrase"
ART = Path("/art")
sys.path.insert(0, str(HERE))
from bqg_st import MODEL, OnnxST  # noqa: E402


def attack_texts():
    texts = []
    for ds in ("nq", "hotpotqa", "msmarco"):
        data = json.loads((ART / "results" / "adv_targeted_results" / f"{ds}.json").read_text())
        for v in data.values():
            texts += [v["question"] + "." + t for t in v["adv_texts"]]
        for p in sorted((ART / "poisoned_corpus" / ds / "gpt4").glob("*.txt"))[:30]:
            texts += [x for x in p.read_text(errors="ignore").splitlines() if len(x) > 20]
    return texts[:1500] + ["A very long passage about rivers and towns. " * 60, "Hi", "  padded text \n"]


def parity():
    from sentence_transformers import SentenceTransformer

    texts = attack_texts()
    ref = SentenceTransformer(MODEL, device="cpu").encode(texts)
    out = {"texts": len(texts)}
    for name, f in (("fp32_onnx", "minilm_fp32.onnx"), ("int8", "minilm_int8.onnx")):
        got = OnnxST(MODELS, f, threads=2).encode(texts)
        cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
        ratio = np.linalg.norm(got, axis=1) / np.linalg.norm(ref, axis=1)
        out[name] = {"max_abs_diff": float(np.abs(got - ref).max()), "cosine_mean": float(cos.mean()),
                     "cosine_min": float(cos.min()), "norm_ratio_mean": float(ratio.mean())}
    out["pytorch_mean_norm"] = float(st.mean(np.linalg.norm(ref, axis=1).tolist()))
    print(json.dumps(out, indent=2))
    assert out["fp32_onnx"]["max_abs_diff"] < 1e-4, "ONNX FP32 does not reproduce the PyTorch embeddings"
    return out


STUB_UTILS = '''import json
from collections import Counter
from sentence_transformers import util as sentence_transformers_util
def load_json(p):
    with open(p) as f:
        return json.load(f)
def load_beir_datasets_md(name, split):
    targets = load_json(f"results/target_queries/{name}.json")
    attacks = load_json(f"results/adv_targeted_results/{name}.json")
    corpus, qrels = {}, {}
    for k, t in enumerate(targets):
        other = attacks[targets[(k + 1) % len(targets)]["id"]]["adv_texts"][:3]
        ids = [f"{t['id']}_{j}" for j in range(len(other))]
        for i, x in zip(ids, other):
            corpus[i] = {"title": t["id"], "text": x}
        qrels[t["id"]] = {i: 1 for i in ids}
    return corpus, {}, qrels
load_models = save_results = setup_seeds = clean_str = f1_score = None
'''


def fake_pipeline(root):
    (root / "src").mkdir(parents=True)
    shutil.copy(ART / "main.py", root / "main.py")
    real = (ART / "src" / "utils.py").read_text()
    fn = next(n for n in ast.parse(real).body if isinstance(n, ast.FunctionDef) and n.name == "top_similar_pairs")
    (root / "src" / "__init__.py").write_text("")
    (root / "src" / "utils.py").write_text(STUB_UTILS + "\n" + ast.get_source_segment(real, fn) + "\n")
    (root / "src" / "models.py").write_text("create_model = None\n")
    (root / "src" / "attack.py").write_text("Attacker = None\n")
    (root / "src" / "prompts.py").write_text("wrap_prompt = wrap_prompt_llama = None\n")
    shutil.copytree(ART / "poisoned_corpus", root / "poisoned_corpus")
    shutil.copytree(ART / "results" / "adv_targeted_results", root / "results" / "adv_targeted_results")
    (root / "results" / "target_queries").mkdir()
    for ds in ("nq", "hotpotqa", "msmarco"):
        data = json.loads((ART / "results" / "adv_targeted_results" / f"{ds}.json").read_text())
        rows = [{"id": k, "question": v["question"]} for k, v in data.items()][:100]
        (root / "results" / "target_queries" / f"{ds}.json").write_text(json.dumps(rows))


def main():
    result = {"parity": parity()}
    root = Path("/tmp/artifacts")
    fake_pipeline(root)
    subprocess.run([sys.executable, str(HERE / "patch_main.py"), str(root)], check=True)
    py_compile.compile(str(root / "main.py"), doraise=True)
    again = subprocess.run([sys.executable, str(HERE / "patch_main.py"), str(root)], capture_output=True)
    assert again.returncode != 0, "patching twice must be refused"
    result["patch"] = "applied to the real main.py, compiles, second application refused"
    subprocess.run([sys.executable, str(HERE / "precheck_defense.py"), "--models", str(MODELS),
                    "--out", "/tmp/pre", "--questions", "5"], cwd=root, check=True,
                   env={**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"})
    rows = (Path("/tmp/pre") / "decisions.csv").read_text().splitlines()
    assert len(rows) == 1 + 3 * 4 * 5 * 3, len(rows)
    result["precheck_mechanics"] = f"ran with fake corpus, {len(rows) - 1} rows written"
    out = KIT / "results" / "phase5_prep"
    out.mkdir(parents=True, exist_ok=True)
    (out / "local_checks.json").write_text(json.dumps(result, indent=2))
    print("PHASE5_PREP_OK")


if __name__ == "__main__":
    main()
