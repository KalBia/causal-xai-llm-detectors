# Causal XAI for LLM Detectors

Causal validation of explanations of LLM-generated text detectors — SIWY project

## Topic

Detectors of LLM-generated text (systems that classify text as human- or AI-written) are commonly explained with **attribution methods** that highlight the tokens driving a decision. But do the highlighted tokens actually influence the detector's verdict? This project validates explanations **causally**: we apply a set of causal interventions on the text and measure whether the features indicated by explanation methods genuinely affect detector decisions.

We also study **explanation washing** — situations where explanations change even though the model's actual decision mechanism has not, which can give a false sense of interpretability.

### Research questions
1. **RQ1 (Faithfulness baseline)**. When we remove the tokens that an explanation method says are most important, does the detector's decision change as predicted? We test this with standard measures (comprehensiveness, sufficiency, deletion-flip curves) and compare our results with what earlier studies found for text classifiers in general.
2. **RQ2 (Operator dependence)**. Does the answer depend on how we remove or change a token: deleting it, replacing it with a realistic substitute, or paraphrasing the surrounding text?
3. **RQ3 (Explanation washing)**. Can we build a detector that makes the same decisions as the original one but gives different explanations, and can our causal tests tell these two detectors apart?

### Planned outputs

- A **benchmark** for causal validation of explanations of LLM text detectors
- A **comparison** of explainability methods
- A **case study** of explanation washing
- A set of **recommendations** for auditing LLM-generated-text detectors

### Documentation

- [Design proposal](docs/design_proposal.pdf) — schedule, bibliography, planned experiments, tech stack
- [Related work](docs/related_work.md) — annotated table of related papers
- [Weekly notes](docs/weekly_notes.md) — progress log and meeting notes of the project
- [Experiments & replication](docs/experiments.md) — pipeline workflows, configs, resuming long runs, reproducing results

## Design decisions

### Detectors

| Detector | Type | Why |
|---|---|---|
| **RoBERTa-base fine-tuned on M4** | Supervised, white-box | Main detector. Full gradient access, so all explanation methods apply; standard baseline in M4GT-Bench; also the model we manipulate for washing (RQ3). Low cost (~125M params, one 12-16 GB GPU). |
| **Fast-DetectGPT** | Zero-shot, probability curvature | Comparison from a different detector family. Score is a sum of per-token values, so it has built-in evidence to compare with attributions. Needs a scoring LLM (GPT-Neo 2.7B / GPT-J 6B), one 16-24 GB GPU. |

Running: `just train` fine-tunes RoBERTa (a GPU is strongly recommended). Fast-DetectGPT is zero-shot, needs `just submodules` and a GPU with about 16 GB, and uses the authors' probability calibration (not fitted on M4), so its probabilities are approximate; AUROC does not depend on it.

### Explanation methods

| Method | Type | Why |
|---|---|---|
| **SHAP** (Partition Explainer) | Perturbation-based, black-box | Best method for MGT detectors in Schoenegger et al. (2024); signed attributions allow tests in both directions. Needs a reference value (a choice to ablate). |
| **Integrated Gradients** | Gradient-based, white-box (RoBERTa only) | Different mechanism from SHAP, so (dis)agreement is informative. Needs a baseline (e.g. pad/mask embedding). |
| **Random attribution** | Control | Null for deletion curves; draw 5-10 random vectors per text for confidence intervals. |

Occlusion (leave-one-out) is dropped: it uses the same operator as the deletion test, so its faithfulness is inflated by construction.

Implemented in `src/explainers/`: word-level signed attributions (positive = evidence for AI-generated), plus a multi-draw API (`explain_draws`) for the random null. `just explain` computes attributions on the test split and saves them per explainer to `results/explain/<explainer>/<split>.jsonl` (needs the trained detector checkpoint).

### Interventions

- **Deletion / masking** of the top-K tokens.
- **Replacement** with a realistic substitute (masked-LM suggestion from RoBERTa fill-mask: the most probable word for the masked position that differs from the original).
 
Risk: the model proposes words that fit the context, not necessarily synonyms (antonyms are possible), so a change in the detector's score may come from a changed meaning.

### Explanation washing experiment (RQ3)

Following adversarial model manipulation (Heo et al. 2019) and the theory of Anders et al. (2020), fine-tune a copy of RoBERTa with a loss made of two parts: (1) output agreement with the original (e.g. KL on logits), (2) a penalty that pushes attributions elsewhere (e.g. IG mass onto punctuation/stopwords). Then check: are predictions still (almost) identical, did explanations change, and do comprehensiveness/sufficiency expose the new explanations as non-causal?

**Implementation** (`src/washing/`):

- `train.py`: `loss = KL(original || washed) + lambda_expl * (1 - share of attribution on stopwords)`. KL is matched on clean and randomly perturbed (words deleted / masked) texts. The penalty uses gradient x input as a differentiable stand-in for IG. Stopwords are targeted rather than punctuation, because the explainers work on whitespace-separated words.
- **Control model:** the same fine-tune with `lambda_expl = 0`. A change that the control shows too is caused by fine-tuning, not by the penalty.
- `compare.py`: original vs control and original vs washed on the same texts: agreement and |Δp| on full and perturbed texts, Macro-F1, AUROC; per explainer (SHAP, IG) Spearman correlation, top-K Jaccard and attribution share on stopwords.

Settings are in the `washing:` block of the config:

| Config | Training texts | Compared texts | Checkpoint | Comparison output |
|---|---|---|---|---|
| `experiments-pilot.yaml` (pipeline check only) | 50 | 50 | `checkpoints/roberta_m4_washed_pilot` | `results/experiments_pilot/rq3` |
| `experiments-full.yaml` | full train split | 300 | `checkpoints/roberta_m4_washed` | `results/experiments/rq3` |

Needs the trained detector in `checkpoints/roberta_m4` (`just train`).

```bash
uv run python -m src.washing.train   --config configs/experiments-pilot.yaml   # control and washed
uv run python -m src.washing.compare --config configs/experiments-pilot.yaml   # --split val to tune lambda_expl
just config=configs/experiments-pilot.yaml washing                             # faithfulness: original, control, washed
just config=configs/experiments-pilot.yaml report                              # tables and plots
```

Use `configs/experiments-full.yaml` for the full run. The washed checkpoint is reused while the training settings are unchanged, and retrained otherwise. `just washing` (`rq3.py`) runs the whole RQ3: train, compare, **agreement gate**, then SHAP, IG and random with deletion only (operator dependence is RQ2's question). It refuses to resume on top of results from a different setup: move or delete them first.

`just report` writes to the `rq3/` directory:

- `rq3_comparison_table.{csv,md}`, `rq3_comparison_curves.png` (from `compare.py`; one set of rows per run),
- `rq3_table.{csv,md}`, `rq3_curves.{csv,png}` (from `just washing`; explainers suffixed `-original` / `-control` / `-washed`),
- `rq3_diff_table.{csv,md}`, `rq3_diff_curves.png`: model minus original on the same texts, with 95% bootstrap confidence intervals (per row, not corrected for multiple comparisons). Higher comprehensiveness is better; lower sufficiency and deletion AUC are better.

**Agreement gate:** the faithfulness tests run only if the washed model agrees with the original on at least `washing.gate.min_agreement` of full and perturbed texts and loses at most `max_f1_drop` Macro-F1. The pilot only warns (`enforce: false`).

**Cross test** (part of `just washing`): the words chosen by the control / washed explanations are deleted from the text and scored by the **original** detector (rows `*_on_original`). The scoring model is the same for both rankings, so the difference comes from the explanation alone.

**Reusing RQ1:** with `washing.reuse_rq1: true` (full config) the original detector's records are copied from `results/experiments/rq1/*.jsonl` instead of computed again. Data, predictions and the RQ1 setup record (`rq1_meta.json`: detector name + window, explainer settings, top_k, split) are checked; on any mismatch the records are recomputed instead of copied.

**Status:** the code has only been smoke-tested on a tiny random model; there are no RQ3 results yet.

### Dataset

**M4 (English subset only)**, a few thousand texts, split train / val / test (e.g. 70 / 15 / 15) for fine-tuning RoBERTa and running the interventions.

### Metrics

- **Detector sanity check:** Macro-F1, AUROC.
- **Causal faithfulness:** comprehensiveness, sufficiency (top-K tokens removed / kept; definitions from ERASER, DeYoung et al. 2020), deletion curve and its AUC, always against the random baseline. Deletion AUC is the area under the curve against K and is not normalised by the range of K.
- **Limitation (truncation):** the detector reads only its visible window (the first `max_length` subwords, 512 for RoBERTa), so conclusions cover that window only — about 32% of test texts have tails the detector never sees. Intervention variants are built inside the window (no unseen tail word ever enters the detector's input), which makes our deletion operator differ from the standard full-document deletion used in earlier studies; the faithfulness tables are stratified by short vs long texts as a robustness check. Details: [docs/truncation-decision.md](docs/truncation-decision.md).

### Tech stack

| Area | Choice |
|---|---|
| Language & environment | Python ≥ 3.10, dependencies managed with **uv** | 
| Code quality | **ruff** (lint + format) | 
| Version control | Git + GitHub, **Conventional Commits** |
| CLI & automation | **typer** CLI (`main.py`) and a **justfile** for build / experiment automation | 
| Models & data | Hugging Face **Transformers** and **datasets** | 
| XAI | **shap** (Partition Explainer), **inseq** / Captum (Integrated Gradients) | 
| Causal interventions | Custom module (`src/interventions`) for token deletion / replacement | 
| Experiment tracking | **Weights & Biases** | 
| Configuration | YAML / JSON files (`configs/`) | 

## Setup and instructions

### Quick start

```bash
uv sync                # install dependencies for dry-run mode
just submodules        # fetch external/M4 and external/fast-detect-gpt
just pipeline          # whole pipeline end to end (datasets, detectors, explanations, interventions, metrics and RQ1/RQ2 experiments implemented)
just                   # list recipes (data, train, eval-detector, explain, evaluate, washing, test, lint)
uv run python main.py --help
```

### Reproducing the trained detector

The fine-tuned RoBERTa checkpoint is a derived artifact and is intentionally **not committed** (`checkpoints/` is gitignored, like `data/` and `results/`). Regenerate it with seed 42 — set before model creation since 2026-12-26, so the classification-head initialization is reproducible (expect only tiny numeric deviations across different GPUs) — with:

```bash
uv sync            # dependencies (includes accelerate, required by HF Trainer)
just submodules    # fetch external/M4 (~1 GB)
just data          # build data/{train,val,test}.jsonl (10000 rows, balanced)
just train         # fine-tune roberta-base -> checkpoints/roberta_m4/ (~3 min on an RTX 5070 Ti)
```

Then run `just eval-detector` — it prints Macro-F1 / AUROC on the test split. Reference result (measured 2026-12-07): on the held-out test split (1508 texts, balanced human vs. machine), the fine-tuned detector reaches **Macro-F1 = 0.949** and **AUROC = 0.989**. Note: this run predates the 2026-12-26 seed fix — its head initialization was unseeded, so retraining does not reproduce these exact numbers; the reference values from the post-fix retrain are recorded in `docs/experiments.md`. In plain terms: it classifies roughly 95 out of 100 texts correctly in each class, and when you pick one random human and one random machine text, it ranks the machine one as "more AI" about 99 times out of 100. Quick check that a checkpoint exists: `ls checkpoints/roberta_m4` (expect `config.json`, `model.safetensors`, tokenizer files).

## Future work

### Deliverables (per SIWY regulations)

- [x] Design proposal (schedule by dates, bibliography, planned experiments, tech stack)
- [x] Documented literature analysis (annotated table of related papers)
- [x] Functional prototype demonstration
- [ ] Documentation, usage instructions, and tests
- [ ] 3–5 minute summary video
- [ ] Scientific article describing the project and results
- [ ] Final public presentation

### Order of work

1. RoBERTa + SHAP / IG / random + deletion (basic RQ1).
2. Add replacement operator (operator comparison, RQ2).
3. Washing on RoBERTa (RQ3).
4. Optional: Fast-DetectGPT, paraphrase, ground truth from Task 3.
