# src layout

Implemented so far: `datasets/`, `detectors/`, `explainers/`, `interventions/` (deletion, masked-LM replacement), `evaluation/` (metrics), `experiments/` (RQ1/RQ2 runners with real faithfulness metrics) and `washing/` (RQ3 training, comparison and agreement gate). `main.py all` runs the stages in pipeline order.

| Package | Purpose |
|---|---|
| `datasets/` | M4 (English): load -> preprocess -> split -> save |
| `detectors/` | `Detector` interface; RoBERTa-base (main), Fast-DetectGPT (optional); train / evaluate stages |
| `explainers/` | `Explainer` interface (word-level tokens, signed attributions, `explain_draws` for multi-draw nulls); SHAP Partition (black-box), Integrated Gradients via Captum (white-box, RoBERTa only), seeded random baseline; `just explain` saves JSONL to `results/explain/<name>/<split>.jsonl` |
| `interventions/` | Deletion, replacement |
| `evaluation/` | Faithfulness metrics (comprehensiveness, sufficiency, deletion AUC) |
| `experiments/` | `faithfulness.py` (shared step: top-K ablation -> comprehensiveness/sufficiency/deletion-AUC vs random baseline, JSONL out), `rq1.py` (faithfulness, deletion), `rq2.py` (operators), `rq3.py` (faithfulness of original, control and washed; SHAP, IG, random; cross test), `reuse.py` (copy RQ1 records into RQ3) |
| `washing/` | RQ3: `train.py` (washing fine-tune), `compare.py` (original vs control / washed: predictions, per-text explanation records, aggregation), `gate.py` (agreement gate) |
| `reporting/` | `just report`: tables (CSV/MD) + curves (CSV/PNG) from `results/experiments/<rq>/`, plus the RQ3 comparison and paired-difference tables and plots |
| `utils/` | `config.py` (YAML/JSON config loading), `text.py` (word spans and the subword -> word mapping shared by the explainers and the washing penalty) |
| `cli.py` | typer CLI (`main.py`), one command per pipeline stage |

## Pipeline

`just submodules` -> `just data` -> `just train` -> `just eval-detector` -> `just explain` -> `just evaluate` (RQ1+RQ2) -> `just washing` (RQ3)
or everything at once: `just pipeline` (= `uv run python main.py all`).
