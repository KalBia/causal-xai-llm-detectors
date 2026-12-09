"""Shared experiment step: explainer x intervention -> faithfulness metrics over a data split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import comprehensiveness, deletion_auc, sufficiency
from src.explainers import build_explainers
from src.interventions import build_interventions


def _topk_indices(attributions, k: int) -> list[int]:
    """Indices of the k tokens with the largest |attribution|, most important first."""
    order = np.argsort(-np.abs(np.asarray(attributions, dtype=np.float64)))
    return [int(i) for i in order[:k]]


def run_faithfulness(
    cfg: dict, detector, explainer_names=None, intervention_names=None, rq: str = "faithfulness"
) -> dict:
    """Ablate the top-K tokens of sampled split texts and measure each explainer's faithfulness.

    For every text, explainer, intervention and K in cfg["top_k"], scores are taken for the class the
    detector predicted on the FULL text:
        * comprehensiveness (score drop after removing top-K),
        * sufficiency (score drop after keeping only top-K)
        * and deletion AUC over K.
    Explainers with several draws (the random baseline) are averaged over draws. Per-text records go to
    <output_dir>/<rq>/<intervention>_<explainer>.jsonl, the aggregate to <rq>_summary.json.
    Returns the aggregate summary dict.
    """
    exp_cfg = cfg.get("experiments") or cfg.get("explain", {})
    split = exp_cfg.get("split", "test")
    n_samples = exp_cfg.get("n_samples", 100)
    out_dir = Path(exp_cfg.get("output_dir", "results/experiments")) / rq
    top_ks = sorted(cfg["top_k"])

    if getattr(detector, "model", None) is None and hasattr(detector, "load"):
        detector.load()  # white-box explainers (IG) need model + tokenizer

    df = pd.read_json(f"{cfg['data']['dir'].strip()}/{split}.jsonl", lines=True).head(n_samples)
    texts = df["text"].tolist()
    p_ai = detector.predict_proba(texts)
    predicted_ai = [p >= 0.5 for p in p_ai]

    explainers = build_explainers(cfg, detector, explainer_names)
    interventions = build_interventions(cfg, intervention_names)

    # one prediction job per ablated variant: (text_idx, explainer, intervention, k, kind, variant_text)
    jobs = []
    for ti, text in enumerate(texts):
        for ename, explainer in explainers.items():
            tokens = explainer.explain(text)[0]
            for attr in explainer.explain_draws(text):
                for k in top_ks:
                    top = _topk_indices(attr, k)
                    rest = [i for i in range(len(tokens)) if i not in set(top)]
                    for iname, intervention in interventions.items():
                        jobs.append((ti, ename, iname, k, "remove", intervention.apply(tokens, top)))
                        jobs.append((ti, ename, iname, k, "keep", intervention.apply(tokens, rest)))

    variant_p = detector.predict_proba([j[5] for j in jobs]) if jobs else []

    # raw[ti][kind][(explainer, intervention)][k] -> per-draw probabilities of the predicted class
    raw = [{"remove": {}, "keep": {}} for _ in texts]
    for (ti, ename, iname, k, kind, _), p in zip(jobs, variant_p, strict=True):
        p_class = float(p) if predicted_ai[ti] else 1.0 - float(p)
        raw[ti][kind].setdefault((ename, iname), {}).setdefault(k, []).append(p_class)

    out_dir.mkdir(parents=True, exist_ok=True)
    records: dict[tuple[str, str], list[dict]] = {}
    agg: dict[str, dict] = {}
    for ti, text in enumerate(texts):
        p_full = float(p_ai[ti]) if predicted_ai[ti] else 1.0 - float(p_ai[ti])
        for kind in ("remove", "keep"):
            for (ename, iname), per_k in raw[ti][kind].items():
                mean_p = {k: float(np.mean(v)) for k, v in per_k.items()}
                if kind == "remove":
                    metrics = {
                        "p_removed": mean_p,
                        "comprehensiveness": {k: comprehensiveness(p_full, mean_p[k]) for k in top_ks},
                        "deletion_auc": deletion_auc([float(k) for k in top_ks], [mean_p[k] for k in top_ks]),
                    }
                else:
                    metrics = {
                        "p_only_topk": mean_p,
                        "sufficiency": {k: sufficiency(p_full, mean_p[k]) for k in top_ks},
                    }
                records.setdefault((iname, ename), []).append(
                    {
                        "id": ti,
                        "text": text,
                        "p_full": p_full,
                        "predicted_ai": bool(predicted_ai[ti]),
                        "kind": kind,
                        **metrics,
                    }
                )
                key = f"{iname}|{ename}"
                slot = agg.setdefault(key, {"comprehensiveness": {}, "sufficiency": {}, "deletion_auc": []})
                mname = "comprehensiveness" if kind == "remove" else "sufficiency"
                for k in top_ks:
                    slot[mname].setdefault(k, []).append(metrics[mname][k])
                if kind == "remove":
                    slot["deletion_auc"].append(metrics["deletion_auc"])

    for (iname, ename), recs in records.items():
        with (out_dir / f"{iname}_{ename}.jsonl").open("w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    for key, slot in agg.items():
        summary[key] = {
            m: ({k: float(np.mean(v)) for k, v in per_k.items()} if isinstance(per_k, dict) else float(np.mean(per_k)))
            for m, per_k in slot.items()
        }
    (out_dir / f"{rq}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for key in sorted(summary):
        m = summary[key]
        comp = " ".join(f"K{k}={m['comprehensiveness'][k]:+.3f}" for k in top_ks)
        suff = " ".join(f"K{k}={m['sufficiency'][k]:+.3f}" for k in top_ks)
        print(f"[{rq}] {key}: deletion-AUC={m['deletion_auc']:.4f}  comprehensiveness {comp}  sufficiency {suff}")
    return summary
