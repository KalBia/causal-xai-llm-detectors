# Experiments: workflows and replication

How to run the pipeline end to end, what each stage reads and writes, how to resume a long run, and how to reproduce the reference numbers. Everything is driven by `just` recipes (thin wrappers over `uv run python main.py <stage> --config configs/default.yaml`).

## Pipeline at a glance

| step | command | reads | writes |
|---|---|---|---|
| 0. deps | `just sync` | `uv.lock` | `.venv/` |
| 0. data | `just submodules` | GitHub | `external/M4` (~1 GB), `external/fast-detect-gpt` |
| 1. splits | `just data` | `external/M4/data/*.jsonl` | `data/{train,val,test}.jsonl` |
| 2. detector | `just train` | `data/train.jsonl`, `data/val.jsonl`, `roberta-base` (HF) | `checkpoints/roberta_m4/` |
| 3. sanity | `just eval-detector` | checkpoint + `data/test.jsonl` | stdout: Macro-F1 / AUROC |
| 4. attributions | `just explain` | checkpoint + `data/test.jsonl` | `results/explain/<explainer>/test.jsonl` |
| 5. experiments | `just evaluate` | checkpoint + `data/test.jsonl` | `results/experiments/rq{1,2}/` |
| 5b. washing (RQ3) | `just washing` | checkpoint + `data/{train,test}.jsonl` (+ `rq1/` if `washing.reuse_rq1`) | `checkpoints/roberta_m4_{control,washed}/`, `results/experiments/rq3/` |
| 6. reporting | `just report` | `results/experiments/` | `results/experiments/rq{1,2,3}/rq*_table.{csv,md}`, `rq*_curves.{csv,png}`; RQ3 also `rq3_comparison_*` (see the README) |

`just pipeline` runs stages 1–5 + washing as a smoke test of the wiring; `just test` / `just lint` run the test suite and ruff. `checkpoints/`, `data/*`, `results/*` are gitignored — the trained detector is a derived artifact, regenerate it with steps 0–2 (seed 42, set before model creation since 2026-12-26 so the head initialization is reproducible; ~3 min on an RTX 5070 Ti; tiny numeric deviations across GPUs possible).

## Stage details

- **data**: M4 English subset (wikipedia/reddit/wikihow/arxiv, bloomz excluded), cleaned, deduplicated, class-balanced, capped at `data.max_samples`; stratified 70/15/15 split by source × model family. Reference output: 10000 rows — train 6998 / val 1494 / test 1508.
- **train**: RoBERTa-base fine-tuned with HF `Trainer` (fp16 on GPU; requires `accelerate`). Config `detector:` — epochs 3, batch 16, lr 2e-5, max_length 512. Checkpoint = best-val-loss epoch (`load_best_model_at_end`, `metric_for_best_model: loss`).
- **eval-detector**: loads the checkpoint, predicts on a split (`--split`, default `test`), prints and returns Macro-F1 (threshold 0.5) and AUROC. Reference: `test n=1508  Macro-F1=0.9516  AUROC=0.9898` — measured 2026-12-26 on an RTX 4090 (cluster retrain after the 2026-12-26 seed fix, commit f6908c7). The checkpoint is the best-val-loss epoch (`load_best_model_at_end`): val losses were 0.1770 / 0.4197 / 0.3857 for epochs 1/2/3, so epoch 1 was selected — the model overfits after one epoch. The pre-fix run of 2026-12-07 (unseeded head init) gave 0.9489 / 0.9894 and is not exactly reproducible.
- **explain**: SHAP (Partition, black-box), Integrated Gradients (white-box, RoBERTa only), seeded random baseline (`n_draws`); word-level signed attributions to `results/explain/<explainer>/<split>.jsonl`. IG uses `internal_batch_size=8` — without it, 50 IG steps in one batch CUDA-OOM on 512-token texts.
- **evaluate**: RQ1 (`rq1.py`, deletion only) and RQ2 (`rq2.py`, all interventions). Shared runner `src/experiments/faithfulness.py`: for each sampled text × explainer × intervention × K in `top_k`, builds the remove-top-K and keep-only-top-K variants, scores them in one batched `predict_proba`, and computes comprehensiveness, sufficiency and deletion-AUC against the class predicted on the full text. The random explainer rides the same path via `explain_draws` and is averaged over draws. Per-text records append to `results/experiments/<rq>/<intervention>_<explainer>.jsonl`; aggregates to `<rq>_summary.json` and a printed table.
- **washing (RQ3)**: `rq3.py` fine-tunes two copies of the detector — `washed` (KL to the original + attribution penalty) and `control` (the same fine-tune with `lambda_expl: 0`, to separate the penalty from fine-tuning itself) — compares both with the original (`src/washing/compare.py`: agreement, Macro-F1/AUROC, Spearman, top-K Jaccard, attribution share on stopwords), then enforces the agreement gate (`src/washing/gate.py`) and runs the faithfulness tests for all three models plus a cross test (the fine-tuned models' top-K words scored by the ORIGINAL detector). Deletion only; operator dependence is RQ2's question. Details and how to read the output: see the README.
- **report**: builds the tables/plots from whatever summaries exist (safe to run while an experiment is still in progress — it skips rq dirs without a summary yet).

## Configs and run scope

- `configs/default.yaml` — canonical config; `experiments: {split: test, n_samples: 100, output_dir: results/experiments}` (cheap default for smoke runs).
- `configs/experiments-pilot.yaml` — pilot (n_samples=5, full `top_k`) used to measure per-text cost before the full run.
- `configs/experiments-full.yaml` — the primary run (team decision after experiments with original parameters would take 63h to run): full test split `n_samples: 1508`, all explainers, both interventions, `top_k: [1,5,10,20]`, with `shap.max_evals: 200` and `random_explainer.n_draws: 3` to keep the cost bounded. Measured pilot cost: ~7 s/text for RQ1 deletion, ~2.4 min/text for RQ2 replacement (replacement asks the fill-mask model per token) → full run ≈ 25 h on one RTX 5070 Ti.

Do not change `top_k`, thresholds or metric definitions between runs — numbers must stay comparable. `just washing` enforces this for RQ3: it stores the setup in `results/experiments/rq3/rq3_washing_meta.json` and refuses to resume on top of records made with other settings.

## The detector's visible window (truncation)

The unit of analysis is the detector's visible window — the first `max_length` subwords (512 for RoBERTa, the scoring model's context, 2048 BPE, for Fast-DetectGPT). The explainers, the random baseline, the interventions and washing all take the window from the detector object, so a top-K never contains a word the detector cannot see. About 32% of the test texts exceed 512 subwords, unevenly across classes and domains. Setup guards (`<rq>_meta.json`, `rq3_washing_meta.json`, the compare resume hash) carry `detector.name` + `max_length` and refuse to mix records produced under different windows — move old results aside before rerunning under a changed window. Variants are built inside the window, so no unseen tail word ever enters the detector's input; what remains is that conclusions cover the visible window only, and that our deletion operator differs from the standard full-document deletion of earlier studies. The faithfulness tables are stratified by short vs long texts as a robustness check. Full decision: [truncation-decision.md](truncation-decision.md) (origin: `decisions-2026-12-19.md` §3).

## Resuming a long run (fault tolerance)

`run_faithfulness` checkpoints per text: finished text ids go to `results/experiments/<rq>/<rq>_progress.json` (written atomically), records are appended to the JSONL files as each text completes, and a restarted run skips finished texts before any explaining/predicting ("resuming: N texts done"). A restarted run also refuses to continue on records made with a different setup (detector name + window, explainers and their settings, interventions, top_k, split — stored in `<rq>_meta.json`); move those records aside first. RQ1 and RQ2 have separate progress files, so a crash in RQ2 never redoes RQ1. A crash loses at most the single in-flight text.

So the launch pattern for the full run is a retry loop around the same command — every attempt resumes:

```bash
cd causal-xai-llm-detectors
for i in $(seq 1 20); do
  uv run python main.py evaluate --config configs/experiments-full.yaml >> experiments-full.log 2>&1 && break
  echo "attempt $i failed, resuming in 60s" >> experiments-full.log; sleep 60
done
```

Run it detached (`setsid nohup … &`) so it survives the terminal closing. Monitor with `tail experiments-full.log`, the `*_progress.json` files, and `nvidia-smi`. If it dies of CUDA OOM, do not just retry — free the GPU and reduce scope instead.

## Reproducing the reference numbers

1. `just sync && just submodules && just data` → splits train 6998 / val 1494 / test 1508.
2. `just train` → 1314 steps, ~2.5 min on RTX 5070 Ti, checkpoint in `checkpoints/roberta_m4/`.
3. `just eval-detector` → `test n=1508  Macro-F1=0.9516  AUROC=0.9898` (reference: seed-fixed retrain of 2026-12-26 on an RTX 4090, commit f6908c7; small deviations across GPUs possible).
4. `just evaluate --config configs/experiments-full.yaml` (or pilot config for a quick check) → `results/experiments/…`.
5. `just report` → tables and curves next to the results.
