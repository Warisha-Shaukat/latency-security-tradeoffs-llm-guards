# Phase 5 on Colab (T4): defense quality with the INT8 embedder

Upload `bqg_phase5.zip` to `MyDrive/ragdefender_runs/`.

## 0. Environment
Run your reproduction notebook (`RAGDefender_Colab_Reproduction_v2`) up to the stack smoke test (section 6): GPU, HF token, conda environment (cell 5 twice), Drive, clone. **Use a fresh clone** and check the commit:

```
!cd /content/RAGDefender && git rev-parse HEAD      # must be ba2a17efba165d45409114df2d70b030ade1e1b8
```

## 1. Add the swap
```
!unzip -o -q {RUNS}/bqg_phase5.zip -d /content
!conda run -n artifact_acsac pip install onnxruntime==1.23.2
!conda run -n artifact_acsac python /content/phase5/patch_main.py /content/RAGDefender/artifacts
!mkdir -p {RUNS}/phase5
```
Without `BQG_ONNX_DIR` the patched pipeline uses the original embedder.

## 2. Precheck: filtering step only, no language model (run this first)
```
!cd /content/RAGDefender/artifacts && conda run --no-capture-output -n artifact_acsac python /content/phase5/precheck_defense.py --models /content/phase5/models --out {RUNS}/phase5/precheck
!cat {RUNS}/phase5/precheck/summary.md
```
For a quick trial first, add `--datasets hotpotqa --questions 5` and use another `--out` folder. The runtime of the full precheck has not been measured; it downloads the three BEIR datasets (MS MARCO is the large one).

**Send me `summary.md` and `decisions.csv` before starting the full run.**

It shows, for PyTorch, ONNX FP32 and INT8: how often the removed passages are the same, and what share of attack and of benign passages is removed. It is not attack success rate or accuracy.

## 3. Full claim 1 run with INT8 (about 4-5 hours, the notebook's estimate for claim 1)
```
!cd /content && BQG_ONNX_DIR=/content/phase5/models BQG_ONNX_FILE=minilm_int8.onnx BQG_LOG={RUNS}/phase5/int8_decisions.jsonl nohup bash /content/run_claim.sh claim1_poisonedrag {RUNS}/phase5/claim1_int8_stdout.txt > /dev/null 2>&1 &
```
(`run_claim.sh` is the helper from section 8 of your notebook.) After a few minutes, confirm that INT8 is really in use. **Stop the run if this does not say `ONNX ... minilm_int8.onnx`:**
```
!grep -rh "BQG embedder" /content/RAGDefender/artifacts/logs | sort | uniq -c
```
When `EXIT_CODE 0` appears in the stdout file, save the outputs:
```
!mkdir -p {RUNS}/phase5/int8 && cp -r /content/RAGDefender/artifacts/logs /content/RAGDefender/artifacts/results/query_results {RUNS}/phase5/int8/
```

## 4. Baseline
- If you have the earlier claim 1 stdout, logs and query results from commit `ba2a17e`, they can serve as the baseline. This departs from the brief (same-session rerun) and must be stated in the paper.
- Otherwise run it after saving the INT8 outputs, without the `BQG_ONNX_*` variables:
```
!cd /content && BQG_LOG={RUNS}/phase5/pytorch_decisions.jsonl nohup bash /content/run_claim.sh claim1_poisonedrag {RUNS}/phase5/claim1_pytorch_stdout.txt > /dev/null 2>&1 &
```
and save the same two folders to `{RUNS}/phase5/pytorch/`.

The two runs write the same file names, so save one before starting the other.

## Notes
- The ONNX embedders run on the Colab CPU; the original runs on the GPU. The precheck's FP32 ONNX rows show whether that difference alone changes any removal.
- The brief's "10 seeds" are the 10 repeats under seed 12 that the pipeline runs.
- If something fails, send the error text; do not change version pins.
