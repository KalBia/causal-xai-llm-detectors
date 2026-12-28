# WEEKLY NOTES
## Weekly: 30.10.2026
Done:
  * Design Proposal made and sent to project supervisor.
  * Started broader literature review.
  * Chose technical stack.

## Weekly: 06.11.2026
Done:
  * Made progress in literature review.
  * Chose detectors, metrics, explanation methods and datasets.
  * Set up repository structure.

Plans for this week:
  * Make prototype of pipeline in repository.
  * Add detectors to repository.
  * Add datasets to repository.
  * Set up explanation methods in repository.

## Weekly: 13.11.2026
Done:
  * Made the skeleton of the project pipeline.
  * Added the data module with an external M4 submodule.

Delayed:
  * Add detectors to the repository.
  * Set up explanation methods in the repository.

Plans for this week:
  * Start detector fine-tuning.

## Weekly: 20.11.2026
Done:
 * Added detectors to the repository.
 * Updated `test_pipeline.py`.
 * Ran a small test to check the detectors (400 samples in Google Colab; full training will be on a local GPU).

Delayed:
* Set up explanation methods in the repository (dependent on detector readiness/training).

Plans for this week:
* Continue detector fine-tuning
* Set up explanation methods in the repository.
* Verify that pipeline works so far.

## Weekly: 27.11.2026

Done:
* Implemented explanation methods in the repository (SHAP Partition explainer, Integrated Gradients via Captum, and random baseline with seeded draws) with unit tests.
* Added WhiteBoxDetector protocol for gradient-based explainers and aligned it with RobertaDetector.
* Added functional run.py with tests, improved explainer test coverage, and added documentation (README + src/README).
* Merged explainers module and explain stage into main.
  
Delayed:
* Full detector fine-tuning on local GPU.
* Causal validation mechanism (perturbation scripts for token ablation and synonymization, unit tests and metrics).

Plans for this week:
* Finish full detector fine-tuning on local GPU.
* Implement perturbation scripts (token ablation and synonymization), unit tests, and faithfulness evaluation.
* Add tests for experiments.

## Weekly: 04.12.2026

Done:
* Causal validation mechanism (perturbation scripts for token synonymization, unit tests and metrics).

Delayed:
* Full detector fine-tuning on local GPU.
* Causal validation mechanism (perturbation scripts for token ablation)
* Add tests for experiments.

Plans for this week:
* Document experiment workflows and replication steps (docs)
*  Make CI green and complete test coverage (deliverable: documentation, usage instructions, tests)
*  Scope decision on optional extensions: Fast-DetectGPT (black-box, surrogate model), M4GT-Bench Task 3 ground-truth comparison
*  Build the results tables/plots scaffolding (comprehensiveness, sufficiency, deletion AUC per explainer and operator)

## Weekly: 11.12.2026
Done:
  * Full RoBERTa fine-tuning on the local GPU (data prep + smoke run + full `just train`); checkpoint in `checkpoints/roberta_m4/`.
  * Added missing runtime dependency `accelerate` (HF `Trainer` requires it; caught by the smoke run).
  * Fixed stale split table in `src/datasets/README.md`.
  * Implemented `just eval-detector` (was a stub): real Macro-F1 / AUROC on any split, with unit tests. Test split: Macro-F1 0.949, AUROC 0.989.
  * Documented how to reproduce the trained detector in the README.
  * Replaced the skeleton prints in `src/experiments/` with real, resumable RQ1/RQ2 runners (top-K ablation -> comprehensiveness / sufficiency / deletion-AUC vs the random baseline), with unit tests.
  * Fixed a CUDA OOM in Integrated Gradients; fixed CI (stubbed `run_rq3` in the pipeline smoke test).
  * Built the results tables/plots scaffolding (`just report` -> CSV/MD tables + curve plots from `results/experiments/`), with tests.
  * Documented experiment workflows and replication steps in `docs/experiments.md`.
  * Ran the primary experiments on the full test split (1508 texts, option C: shap max_evals 200, random draws 3; ~24 h GPU, resume-safe). Results in `results/experiments/`.

Delayed:
  * "Make CI green and complete test coverage" — CI is green; full test coverage / docs polish remains.
  * Interpreting the primary results (faithfulness of SHAP/IG vs the random baseline, operator comparison) — data ready, analysis next week.

Plans for next week:
  * Merge the three stacked PRs in order (`train-roberta`, `feat/experiment-runners`, `feat/results-reporting`).
  * Analyze the primary results: `just report` -> tables/plots from `results/experiments/`.
  * Draft the results section.
  * Decide to defer the optional extensions (Fast-DetectGPT, M4GT-Bench Task 3).
  * Implement the washing fine-tune (`src/washing/train.py`).
  * Run RQ3 (original vs washed detector). 

## Weekly: 18.12.2026
Done:
  * Analyzed the primary RQ1/RQ2 results (`just report` -> tables/curves in `results/experiments/rq{1,2}/`)
  * Implemented RQ3 (explanation washing) on `feat/explanation-washing` (merged today)
  * RQ3 reporting (`just report`): comparison table/curves, faithfulness tables, and `rq3_diff_*` paired differences vs the original with 95% bootstrap CIs.
  * Data/model flow: per-text resumable runs, checkpoint reuse while training settings are unchanged, setup-record check (mismatched results never mix), optional RQ1 record reuse (`washing.reuse_rq1`).
  * 52 offline tests (tiny RoBERTa built in-test): penalty gradient, target words, truncation masking, agreement gate, cross test, RQ1 reuse, bootstrap, report tables.
  * Documented RQ3 in the README and `docs/experiments.md`.
  * Measured the 512-token truncation issue: 31.9% of test texts exceed the detector's 512-subword window (uneven: human 43% vs AI 21%; wikihow-human 70% vs arxiv-human 0%); SHAP/IG already assign 0 to the invisible tail.
  * Recorded scope decisions in `docs/decisions-2026-12-19.md`: 
    * Fast-DetectGPT yes on a small subsample; 
    * M4GT-Bench Task 3 out of scope (future work); 
    * truncation kept but to be made a detector parameter.

Delayed:
  * Running RQ3 on the GPU (pilot then full) — implemented and smoke-tested on a tiny random model only; no RQ3 results yet, and the choice of `lambda_expl` needs the GPU run.

Plans for next week:
  * Implement the truncation-as-parameter decision (`docs/decisions-2026-12-19.md` section 3): `max_length` as a detector attribute, explainers restricted to the visible window, random baseline drawing only over visible words.
  * Add Fast-DetectGPT to the pipeline on a small subsample (section 1 of the decisions doc).
  * Run the RQ1+RQ2 once more!
  * Run the RQ3 pilot, then the full run on the GPU (`just washing` with the pilot/full configs, resume-safe retry loop like `run-experiments-full.sh`).
  * Analyze RQ3 (`just report` on `results/experiments/rq3/`)
  * Draft the results section of the report (RQ1/RQ2 + RQ3).

## Weekly: 25.12.2026
Done:
  * Implement the truncation-as-parameter decision (`docs/decisions-2026-12-19.md` section 3): `max_length` as a detector attribute, explainers restricted to the visible window, random baseline drawing only over visible words.
  * Verified the implementation against the decision doc and closed the gaps: replacement/washing read the window from the detector, setup records carry detector name + window (records from different windows can never mix), short/long stratified reporting; added window-clean variants so ablations never reveal previously invisible tail words.
  * Add Fast-DetectGPT to the pipeline on a small subsample (section 1 of the decisions doc): wrapper verified against the authors' code, config + slurm script ready.
  * Ran Fast-DetectGPT on the first 50 test texts (55 min on the cluster RTX 4090).
  * Re-ran RQ1+RQ2 on the full test split under the new window handling (remote GPU) - run completed, results sync pending.
  * Fixed a seed-reproducibility bug in detector training (the classification head was initialized before the seed was set); retrained on the cluster and recorded the new reference metrics in the README and `docs/experiments.md`.
  * Hardened the pipeline for long remote runs: atomic result writes, torn-line-tolerant readers, setup guards; fixed an explain-stage bug that silently skipped Integrated Gradients; CI green (ruff + 112 offline tests).
  * Prepared the remote execution infrastructure (slurm scripts + an agent-executable runbook); the runs execute on the cluster (RTX 4090).

Delayed:
  * RQ3 (explanation washing): the first full attempt trained the washed + control models but failed the agreement gate.
  * FDGP SHAP anomaly: diagnostic + a max_evals=2000 sensitivity run dispatched.
  * Syncing the rerun results back from the cluster (zip of tables/summaries/curves only) and drafting the results section.

Plans for next week:
  * Finish RQ3: tuning on val, final run on the full test split, then analyze RQ3 (`just report` on `results/experiments/rq3/`).
  * Resolve the FDGP SHAP anomaly and decide the reporting stance for the cross-detector comparison.
  * Sync the results back and analyze the RQ1/RQ2 rerun (incl. short/long stratification) and the RoBERTa vs FDGP side-by-side.
  * Draft the results section of the report (RQ1/RQ2 rerun + Fast-DetectGPT + RQ3).
  * Draft the Introduction, Related Work and Methodology sections of the report.
