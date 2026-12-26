# The detector's visible window (truncation decision)

Decided 2026-12-19 in [decisions-2026-12-19.md](decisions-2026-12-19.md) §3; implemented in commit 704a90c and completed on branch `fix/truncation-remedy` (2026-12-26).

## Measured facts (2026-12-19, real tokenizer on `data/test.jsonl`)

- 481/1508 test texts (31.9%) exceed 512 subwords (train 31.8%, val 32.9%), unevenly across classes and domains: human 42.9% vs AI 21.0% of each class, wikihow-human 70.2% down to arxiv-human 0.0%; among affected texts ~43% of words lie beyond the cutoff.
- SHAP already assigned exactly 0 to invisible tail words and IG is 0 there by construction; the real problems were the random baseline (on long texts ~8 of its top-20 were invisible words whose deletion is a no-op, flattening its curve) and the hardcoded 512s that would break the pipeline on any other detector.
- Fast-DetectGPT's window is the scoring model's context (2048 BPE for GPT-Neo 2.7B / GPT-J 6B); only 63/1508 = 4.2% of test texts exceed it (max 8150 subwords).

## Decision

The unit of analysis is the detector's visible window — the first `max_length` subwords. `max_length` is a detector-level parameter (`Detector.max_length`), so the same predict/explain/intervene/wash functions run unchanged on different detectors: roberta-base 512 (positional embeddings cap at 512, so raising the limit is not an option; a long-context model is only a possible future sensitivity run), Fast-DetectGPT the scoring tokenizer's `model_max_length`.

## Implementation

- `src/utils/text.py`: `visible_word_mask(text, tokenizer, max_length)` — which whitespace words fall inside the first `max_length` subwords (via `return_offsets_mapping`; a word cut by the window counts as visible, and the visible words are always a prefix, asserted). `detector_visible_words(detector, text)` is the detector-level entry point; `max_length=None` means no window.
- Explainers work inside the window: SHAP scores only the visible head and zeroes the tail, IG truncates at `detector.max_length`, and `RandomExplainer` draws only over visible words, so top-K never contains a word the detector cannot see.
- Interventions: variants are built from the words inside the detector's window only (`_head_tokens` in `src/experiments/faithfulness.py`), so no previously invisible tail word ever enters the detector's input on a variant (decision 2026-12-26, see the addendum in `decisions-2026-12-19.md`). Deletion removes top-K words from the visible head; replacement substitutes words in the visible head, its fill-mask call reading `min(detector.max_length, the fill-mask model's own context)` and, when truncation would cut the masked position off, encoding a sliding window of whole words around that position, so the word is proposed from local context instead of not being replaced at all.
- Washing (`src/washing/train.py`, `src/washing/compare.py`) reads the window from `detector.max_length`.
- Setup guards carry `detector.name` + `max_length`, so results produced under different windows can never be mixed: `rq3_meta` (`src/experiments/rq3.py`), the `<rq>_meta.json` written by `run_faithfulness` (which also refuses to resume on a mismatched setup or on records without a setup record), the `compare.py` resume hash, and `reuse_rq1`, which verifies the stored `rq1_meta.json` before copying RQ1 records and recomputes instead on any mismatch.
- Reporting: each record carries a `long` flag (the text exceeds the detector's window), `_summarize` aggregates per stratum under `summary[key]["strata"]["short"|"long"]`, and `build_summary_table` emits one row per stratum (`all` / `short` / `long`) — the short-vs-long robustness check.

## Known limitation

The original decision recorded the deletion boundary shift (removed words reveal more of the tail) as inherent to any truncating detector; the 2026-12-26 addendum removed it by construction — variants are window-clean, so the detector's input on a variant differs from the original input only in the treated words. What remains: (1) the unit of analysis is the detector's visible window — conclusions cover the first `max_length` subwords, and ~32% of test texts have tails the detector never sees, whose influence is unmeasured; (2) word-granular edits can slightly change BPE segmentation of neighboring words (byte-level BPE merges across spaces) — minor tokenization noise inherent to word-level interventions; (3) our deletion operator is window-clean rather than the standard full-document deletion, so deletion curves are not directly comparable with earlier studies that used truncating models with full-document variants. The short/long stratified tables remain as a robustness check.
