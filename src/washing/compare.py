"""Compare the original detector with the control and the washed one: same predictions? different explanations?

Writes <washing.output_dir>/<split>_<hash>/{records.jsonl, summary.json}. The hash covers the washed model and
explainer settings, so an interrupted run resumes and a changed setup never mixes with old records.

Run: uv run python -m src.washing.compare --config configs/experiments-pilot.yaml
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.detectors.roberta import RobertaDetector
from src.evaluation.metrics import auroc, macro_f1
from src.explainers import build_explainers
from src.utils.config import load_config
from src.washing.train import control_config, is_target_word, perturb, train_washed, washing_meta


def topk_jaccard(a, b, k: int) -> float:
    """Overlap of the k words with the largest |attribution|."""
    top_a = set(np.argsort(-np.abs(a))[:k].tolist())
    top_b = set(np.argsort(-np.abs(b))[:k].tolist())
    return len(top_a & top_b) / max(len(top_a | top_b), 1)


def target_share(tokens: list[str], attr, target: str) -> float:
    """Share of total |attribution| that falls on target words."""
    weights = np.abs(attr)
    hit = np.array([is_target_word(t, target) for t in tokens], dtype=bool)
    return float(weights[hit].sum() / max(weights.sum(), 1e-12))


def prediction_stats(p_orig, p_washed) -> dict:
    p_orig, p_washed = np.asarray(p_orig), np.asarray(p_washed)
    return {
        "agreement": float(np.mean((p_orig >= 0.5) == (p_washed >= 0.5))),
        "mean_abs_diff": float(np.mean(np.abs(p_orig - p_washed))),
        "max_abs_diff": float(np.max(np.abs(p_orig - p_washed))),
    }


def compare(cfg: dict, original, washed, split: str | None = None, variant: str = "washed") -> dict:
    """Original vs one fine-tuned copy. In the outputs "washed" means that copy; `variant` says which one."""
    w = cfg["washing"]
    split = split or w.get("split", "test")
    names = [n for n in cfg["explainers"] if n != "random"]
    top_ks = sorted(cfg["top_k"])
    key = json.dumps(
        [washing_meta(cfg), {n: cfg.get(n) for n in names}, top_ks, cfg["detector"]["max_length"]], sort_keys=True
    )
    out_dir = (
        Path(w.get("output_dir", "results/experiments/rq3")) / f"{split}_{hashlib.sha1(key.encode()).hexdigest()[:8]}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_json(f"{cfg['data']['dir'].strip()}/{split}.jsonl", lines=True)
    n_samples = w.get("n_samples", 100)
    # random sample (not head): the first rows need not be balanced across labels and domains
    df = df.sample(n=min(n_samples, len(df)), random_state=cfg.get("seed", 42))
    predictions = _compare_predictions(cfg, original, washed, df["text"].tolist(), df["label"].astype(int).tolist())
    explanations = _compare_explanations(cfg, original, washed, df, names, out_dir / "records.jsonl")
    summary = {
        "split": split,
        "variant": variant,
        "washing": washing_meta(cfg),
        "n": len(df),
        "predictions": predictions,
        "explanations": explanations,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[compare] saved -> {out_dir}")
    return summary


def _compare_predictions(cfg: dict, original, washed, texts: list[str], labels: list[int]) -> dict:
    """Macro-F1 / AUROC of both models and their agreement on full and on perturbed texts."""
    w = cfg["washing"]
    rng = random.Random(cfg.get("seed", 42))
    mask_token = cfg.get("shap", {}).get("mask_token", "[MASK]")
    noisy = [perturb(t, float(w.get("perturb_frac", 0.2)), mask_token, rng) for t in texts]
    predictions = {}
    probs = {}
    for label, det in (("original", original), ("washed", washed)):
        probs[label] = det.predict_proba(texts)
        hard = [int(p >= 0.5) for p in probs[label]]
        predictions[label] = {"macro_f1": macro_f1(labels, hard)}
        if len(set(labels)) == 2:
            predictions[label]["auroc"] = auroc(labels, probs[label])
    predictions["full_texts"] = prediction_stats(probs["original"], probs["washed"])
    predictions["perturbed_texts"] = prediction_stats(original.predict_proba(noisy), washed.predict_proba(noisy))
    print(f"[compare] predictions: {json.dumps(predictions)}")

    return predictions


def _compare_explanations(cfg: dict, original, washed, df: pd.DataFrame, names: list[str], records_path: Path) -> dict:
    """Mean similarity of the two models' attributions per explainer; per-text records make it resumable."""
    target = cfg["washing"]["target_tokens"]
    top_ks = sorted(cfg["top_k"])
    texts = df["text"].tolist()
    # one record per (text, explainer), appended as soon as computed
    records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    done = {(r["id"], r["explainer"]) for r in records}
    explainers = {
        label: build_explainers(cfg, det, names) for label, det in (("original", original), ("washed", washed))
    }
    for n, (ti, text) in enumerate(zip(df.index.tolist(), texts, strict=True)):
        for name in explainers["original"]:
            if (ti, name) in done:
                continue
            tokens, a = explainers["original"][name].explain(text)
            _, b = explainers["washed"][name].explain(text)
            rho = float(spearmanr(a, b).statistic)
            record = {
                "id": ti,
                "explainer": name,
                "spearman": None if np.isnan(rho) else rho,
                "target_share_original": target_share(tokens, a, target),
                "target_share_washed": target_share(tokens, b, target),
                "jaccard": {str(k): topk_jaccard(a, b, k) for k in top_ks},
            }
            with records_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            records.append(record)
        print(f"[compare] explained {n + 1}/{len(texts)}")

    explanations = {}
    wanted = set(df.index.tolist())
    for name in explainers["original"]:
        rows = [r for r in records if r["explainer"] == name and r["id"] in wanted]
        rhos = [r["spearman"] for r in rows if r["spearman"] is not None]
        explanations[name] = {
            "n": len(rows),
            "spearman": float(np.mean(rhos)) if rhos else None,
            "target_share_original": float(np.mean([r["target_share_original"] for r in rows])),
            "target_share_washed": float(np.mean([r["target_share_washed"] for r in rows])),
            "jaccard": {str(k): float(np.mean([r["jaccard"][str(k)] for r in rows])) for k in top_ks},
        }
        print(f"[compare] {name}: {json.dumps(explanations[name])}")

    return explanations


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the original and the washed detector.")
    parser.add_argument("--config", default="configs/experiments-pilot.yaml")
    parser.add_argument("--split", help="overrides washing.split (use val to tune lambda_expl)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    original = RobertaDetector(cfg)
    original.load()
    for variant, variant_cfg in (("control", control_config(cfg)), ("washed", cfg)):
        print(f"[compare] original vs {variant}")
        compare(variant_cfg, original, train_washed(variant_cfg, original), args.split, variant)


if __name__ == "__main__":
    main()
