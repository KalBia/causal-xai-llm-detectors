# Decision doc — second detector, M4GT-Bench Task 3, and the 512-token truncation (siwy)

Date: 2026-12-19. Three scope decisions taken after the RQ1/RQ2 full run (results in `causal-xai-llm-detectors/results/experiments/rq{1,2}/`) and the truncation check (481/1508 = 31.9% of test texts exceed 512 subwords; measured 2026-12-19). Supersedes the "defer" stance in `optional-extensions-decision.md` for the two extensions below.

## 1. Fast-DetectGPT as a second detector — DECIDED: yes, on a small subsample

What it gives us: a cross-architecture check — do the faithfulness conclusions (SHAP/IG beat the random null under deletion) hold for a detector from a different family (probability curvature over a surrogate LLM), not just for our fine-tuned RoBERTa. The scaffold already exists: `src/detectors/fast_detectgpt.py`, the `REGISTRY` entry, and the `external/fast-detect-gpt` submodule.

Caveats that shape the scoping: needs a 16–24 GB GPU and the surrogate scoring LLM (GPT-Neo 2.7B / GPT-J 6B), and scoring every ablated variant with the surrogate LLM is much slower than a RoBERTa forward — so never run it on the full 1508 texts; it is black-box only (does not satisfy `WhiteBoxDetector`, so IG is auto-skipped by `build_explainers`); its probabilities use the authors' calibration, not fitted on M4 (AUROC unaffected, F1 at threshold 0.5 affected — report AUROC primarily).

Step-by-step to add it:

1. Add `configs/experiments-fdgp.yaml`, copied from `configs/experiments-full.yaml`, with: `detector.name: fast-detectgpt`; a new `fast_detectgpt: {model: gpt-neo-2.7B, cache_dir: ~/.cache/huggingface}` section (prefer GPT-Neo 2.7B over GPT-J 6B on our 16 GB card); `explainers: [shap, random]` (IG would be skipped anyway); a small `experiments.n_samples` (start at 50 — the first 50 test texts, same order/seed as the RoBERTa run, so the two detectors are compared on the same texts); and a separate `experiments.output_dir` (e.g. `results/experiments_fdgp`) so FDGP records can never mix with the RoBERTa ones.
2. Pilot first with n=5 to measure the per-text cost of surrogate-LLM scoring of ablated variants, then fix the final n (50 unless the pilot says otherwise).
3. Run it as a separate GPU pass (16 GB is tight with the RoBERTa checkpoint resident): `uv run python main.py eval-detector --config configs/experiments-fdgp.yaml`, then `explain`, then `evaluate` (RQ1 deletion + RQ2 operators, same runner). Do NOT run `washing` with FDGP — RQ3 washing needs a white-box model, RQ3 stays RoBERTa-only.
4. Report with the same tooling: `uv run python main.py report --config configs/experiments-fdgp.yaml` writes tables/curves into the FDGP output dir; in the paper add a side-by-side table (detector × explainer × intervention) plus one paragraph on whether the SHAP/IG > random ordering generalizes across detector families.
5. Tests (offline): smoke-test that `build_detector` with `detector.name: fast-detectgpt` constructs, and that `build_explainers` skips IG via the existing TypeError path while SHAP/random build.

## 2. M4GT-Bench Task 3 ground truth — DECIDED: no, out of scope (potential future work)

What it is (see `causal-xai-llm-detectors/docs/related_work.md` §2.3, Wang et al. 2024): M4GT-Bench Task 3 is change-point detection — locating the exact word boundary between human-written and machine-generated content in mixed texts. That gives token-level ground truth our detector attributions could be compared against, which our current faithfulness metrics cannot provide (they are self-referential: we ablate what the explainer highlights and re-score with the same detector).

Why not now: it needs the M4GT-Bench dataset download + license check, a contamination check against M4, and a new loader (like `src/datasets/m4.py`) — none of that is started, and RQ1–RQ3 results come first.

Where to write about it in the paper (what we CAN claim without running it):

- Related Work: cite M4GT-Bench (already annotated in `docs/related_work.md` §2.3) as the benchmark family our detector belongs to, and name Task 3's change-point ground truth as the natural external validation for attribution methods.
- Limitations / Discussion: one explicit sentence — our faithfulness metrics are internal to the detector (ablate-and-rescore), not validated against external token-level ground truth; M4GT-Bench Task 3 mixed texts with known boundaries would allow exactly that comparison.
- Future Work: one bullet — compare SHAP/IG top-K spans against the Task 3 true human→machine boundary (e.g. Jaccard/overlap of highlighted words with the boundary region), for the original and the washed detector alike.
- The repo README's "Future work" already lists "ground truth from Task 3" — leave that line as is.

If we ever do it: new dataset loader + license/contamination check first, eval-only or attribution-overlap-only, never mixed into the M4 test-split numbers.

## 3. The 512-token truncation — DECIDED: keep truncation, but make it a parameter

Measured facts (2026-12-19, on `data/test.jsonl` with the real tokenizer): the RoBERTa detector truncates at `detector.max_length: 512` subwords in both `fit` and `predict_proba` (`src/detectors/roberta.py`); 481/1508 test texts (31.9%) are cut off (train 31.8%, val 32.9%), unevenly — human 42.9% vs AI 21.0% of each class, wikihow-human 70.2% down to arxiv-human 0.0%; among affected texts ~43% of words on average lie beyond the cutoff. SHAP already assigns exactly 0 to every invisible tail word (verified in `results/explain/shap/test.jsonl`: no nonzero tail attribution, top-K never contains a tail word) and IG is 0 there by construction — so the real fixes are the random baseline (on long texts ~8 of its top-20 are invisible words whose deletion is a no-op, flattening its curve) and the hardcoded 512s that would break the pipeline on any other detector. Raising the limit is not an option for roberta-base (positional embeddings cap at 512); a long-context model is only a possible future sensitivity run.

Decision: the unit of analysis is the detector's visible window — the first `max_length` tokens. `max_length` becomes a detector-level parameter, so the same predict/explain/intervene/wash functions run unchanged on different detectors (roberta-base: 512 subwords; fast-detectgpt: the scoring model's context window — 2048 BPE for GPT-Neo 2.7B / GPT-J 6B, only 4.2% of test texts exceed it; a future long-context model: its own limit).

Step-by-step to implement it:

1. Put `max_length` on the `Detector` interface as an attribute: `RobertaDetector` reads it from `cfg["detector"]["max_length"]` and uses `self.max_length` in `fit`/`predict_proba`; `FastDetectGPT` sets `max_length` to the scoring tokenizer's `model_max_length` (2048 for GPT-Neo 2.7B / GPT-J 6B — the authors' `compute_crit` in `external/fast-detect-gpt/scripts/local_infer.py` tokenizes with `truncation=True` and no explicit limit, so it truncates at the model's context window there; measured on the test split: 63/1508 = 4.2% of texts exceed 2048 BPE, max 8150).
2. Add a shared helper in `src/utils/text.py` (next to the existing `word_spans`): `visible_word_mask(text, tokenizer, max_length)` → which whitespace words fall inside the first `max_length` subwords (via `return_offsets_mapping`); with `max_length=None` all words are visible.
3. Explainers use the visible window: SHAP and IG are given only the visible text (tail words get attribution 0 by construction), and `RandomExplainer` draws only over visible words so top-K never contains an invisible token — this removes the random-baseline handicap on long texts.
4. Remove the hardcoded limits: `src/interventions/replacement.py:36` hardcodes `max_length=512` for the fill-mask call — pass the detector's `max_length` in explicitly; `src/explainers/__init__.py:13` and `src/explainers/integrated_gradients.py:18` fall back to a literal 512 — take `max_length` from the detector object (`detector.max_length`) instead.
5. Washing (`src/washing/train.py`) already only ever sees the truncated encoding and its `real_mask` excludes special/padding subwords — keep that, just read `max_length` from `detector.max_length` for consistency.
6. Setup records: extend the stored setup that RQ3 already checks before training (model, explainers, their settings, top_k, split) with `detector.name` + `max_length`, so results produced under different windows can never be mixed; the `washing.reuse_rq1` copy must verify the same values before copying RQ1 records.
7. Reporting: stratify the faithfulness tables by short (≤ max_length subwords) vs long texts as a robustness check — the stratified RQ1 numbers are already computed and the conclusion is unchanged (deletion-AUC short: IG 17.21 / SHAP 17.33 < random 17.70; long: IG 17.37 / SHAP 18.08 < random 18.40).
8. Tests (offline, tiny RoBERTa built in-test): `visible_word_mask` correctness at the boundary word; random explainer never picks an invisible word; the `max_length=None` path does not truncate; replacement uses the passed `max_length`; the setup-record check rejects a mismatched `max_length`/`detector.name`.
9. Docs: record this decision in the repo as `docs/truncation-decision.md` plus a one-sentence limitation in the README — deletion on long texts still shifts the 512 boundary (removed words reveal more of the tail), which is inherent to any truncating detector, not an inconsistency in our pipeline.
