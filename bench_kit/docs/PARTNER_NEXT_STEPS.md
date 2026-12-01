# For my partner: what is done, what I need from you, what comes next

## What happened
We are testing two ways of making the RAGDefender guard cheaper (BQG): batching requests together, and a smaller quantized (INT8) embedder. Your baseline benchmark is the reference for everything. I rebuilt your numbers from your raw CSV files and they match `SUMMARY.md` exactly, so your run is good. I tested BQG on my own laptop, which is slower and noisier, so **the final BQG measurements have to run on your laptop** (timings from two different laptops cannot be compared).

## What I need from you now (optional, about 15-20 minutes)
Profile where the guard's time goes **on your laptop**. It gives numbers comparable to your baseline.

1. Plug in, close other apps, stop other Docker containers.
2. Copy the file `profile_guard.py`, which I will send you, into your `bench_kit\bench\` folder (I make the tables from your results myself).
3. In PowerShell, from your `bench_kit` folder (the image must be your existing `ragbench`; do not rebuild it):
```
foreach ($i in 1..3) { docker run --rm --cpus 2 --memory 4g -e HF_HUB_OFFLINE=1 -v "${PWD}:/kit" -w /app -e PYTHONPATH=/app ragbench python /kit/bench/profile_guard.py --out /kit/results/profile/run$i }
```
Each run takes about 5 minutes. Do not use the computer meanwhile.
4. Send me the whole `results\profile\` folder. If a command fails, send me the error text, do not retry it repeatedly.

(On my laptop this script ran 3 times without errors. The first time it runs on yours is the first test there.)

## What comes next (not ready yet; do not start anything BQG)
I am building: the new settings in `run_experiment.py` (`--guard bqg` and the batching and INT8 switches), a smaller image without PyTorch, and the model files. I will send you one package with exact commands and a short smoke test to run first.

Then the real run, on your laptop, **one configuration at a time**, same conditions as your baseline:
- one repeat of the baseline to confirm it still matches (same day as the BQG runs);
- each BQG variant at 1, 5, 10, 20 and 40 users (60 s, 3 repeats), the burst test, 20 users with 1 CPU, plus start time, idle memory and image size.

My estimate is **2 to 2.5 hours** of running, plus the image build (download of roughly 100 MB; with a slow connection that can take 30-50 minutes). Copying a built image on a USB stick would avoid it.

## Keep the same as your baseline run
- Same laptop, plugged in, same Docker Desktop version (29.9.2) and Windows version: **do not update either until we finish**.
- Same container limits (`--cpus 2 --memory 4g`), one worker, same Python 3.12.1 and Locust 2.47.0 for the load generator.
- Set Windows not to sleep. No other containers or heavy apps running.
- Keep your existing `results/` folder untouched; new results go in new folders with new labels.

## Rules
- Do not edit the service or benchmark code. If something fails, write the exact error and what you did in `docs/TROUBLESHOOTING.md`.
- Keep every command you run in `results/_logs/commands.txt`.
- Do not copy numbers from memory; every number in the paper must come from a result file.
- Do not push `.venv/` or the large model files to GitHub.
