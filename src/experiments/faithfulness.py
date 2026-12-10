"""Shared experiment step: explainer x intervention -> faithfulness metrics over a data split.

Runs are resumable: finished text ids are tracked in <output_dir>/<rq>/<rq>_progress.json and skipped on
restart, and per-text records are appended to the output JSONL files as soon as a text completes, so a
crash loses at most the single in-flight text.
"""

import json
import os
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


def _load_progress(path: Path) -> set[int]:
    if path.exists():
        return set(json.loads(path.read_text()).get("done", []))
    return set()


def _save_progress(path: Path, done: set[int]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"done": sorted(done)}))
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written progress file


def _summarize(out_dir: Path) -> dict:
    """Aggregate the per-text JSONL records in out_dir (the source of truth, incl. previous runs)."""
    agg: dict[str, dict] = {}
    for path in sorted(out_dir.glob("*_*.jsonl")):
        iname, ename = path.stem.split("_", 1)  # intervention names have no "_"; explainer names may
        key = f"{iname}|{ename}"
        slot = agg.setdefault(key, {"comprehensiveness": {}, "sufficiency": {}, "deletion_auc": []})
        seen: set[tuple[int, str]] = set()  # per file: (id, kind) legitimately repeats across explainer files
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if (r["id"], r["kind"]) in seen:  # crash between append and progress save -> keep first copy
                continue
            seen.add((r["id"], r["kind"]))
            mname = "comprehensiveness" if r["kind"] == "remove" else "sufficiency"
            for k, v in r[mname].items():
                slot[mname].setdefault(int(k), []).append(v)
            if r["kind"] == "remove":
                slot["deletion_auc"].append(r["deletion_auc"])
    return {
        key: {
            m: ({k: float(np.mean(v)) for k, v in per_k.items()} if isinstance(per_k, dict) else float(np.mean(per_k)))
            for m, per_k in slot.items()
        }
        for key, slot in agg.items()
    }


def run_faithfulness(
    cfg: dict, detector, explainer_names=None, intervention_names=None, rq: str = "faithfulness"
) -> dict:
    """Ablate the top-K tokens of sampled split texts and measure each explainer's faithfulness.

    For every text, explainer, intervention and K in cfg["top_k"], scores are taken for the class the
    detector predicted on the FULL text:
        * comprehensiveness (score drop after removing top-K),
        * sufficiency (score drop after keeping only top-K)
        * and deletion AUC over K.
    Explainers with several draws (the random baseline) are averaged over draws. Per-text records are
    appended to <output_dir>/<rq>/<intervention>_<explainer>.jsonl as texts complete, finished ids go to
    <rq>_progress.json (a restarted run skips them), and the aggregate <rq>_summary.json is recomputed
    from the JSONL files. Returns the aggregate summary dict.
    """
    exp_cfg = cfg.get("experiments") or cfg.get("explain", {})
    split = exp_cfg.get("split", "test")
    n_samples = exp_cfg.get("n_samples", 100)
    out_dir = Path(exp_cfg.get("output_dir", "results/experiments")) / rq
    top_ks = sorted(cfg["top_k"])
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / f"{rq}_progress.json"
    done = _load_progress(progress_path)

    if getattr(detector, "model", None) is None and hasattr(detector, "load"):
        detector.load()  # white-box explainers (IG) need model + tokenizer

    df = pd.read_json(f"{cfg['data']['dir'].strip()}/{split}.jsonl", lines=True).head(n_samples)
    todo = [(ti, text) for ti, text in enumerate(df["text"].tolist()) if ti not in done]
    if done:
        print(f"[{rq}] resuming: {len(done)} texts done, {len(todo)} to go -> {out_dir}")
    p_ai = dict(zip([ti for ti, _ in todo], detector.predict_proba([t for _, t in todo]) if todo else [], strict=True))
    pred_ai = {ti: p >= 0.5 for ti, p in p_ai.items()}

    explainers = build_explainers(cfg, detector, explainer_names)
    interventions = build_interventions(cfg, intervention_names)

    # per text: explain -> build ablated variants -> score them -> append records -> checkpoint.
    # Checkpointing per text (not per run) is what makes a crash lose at most the in-flight text.
    for ti, text in todo:
        p_full = float(p_ai[ti]) if pred_ai[ti] else 1.0 - float(p_ai[ti])
        jobs = []  # (explainer, intervention, k, kind, variant_text)
        for ename, explainer in explainers.items():
            tokens = explainer.explain(text)[0]
            for attr in explainer.explain_draws(text):
                for k in top_ks:
                    top = _topk_indices(attr, k)
                    rest = [i for i in range(len(tokens)) if i not in set(top)]
                    for iname, intervention in interventions.items():
                        jobs.append((ename, iname, k, "remove", intervention.apply(tokens, top)))
                        jobs.append((ename, iname, k, "keep", intervention.apply(tokens, rest)))
        variant_p = detector.predict_proba([j[4] for j in jobs]) if jobs else []

        # raw[kind][(explainer, intervention)][k] -> per-draw probabilities of the predicted class
        raw: dict[str, dict] = {"remove": {}, "keep": {}}
        for (ename, iname, k, kind, _), p in zip(jobs, variant_p, strict=True):
            p_class = float(p) if pred_ai[ti] else 1.0 - float(p)
            raw[kind].setdefault((ename, iname), {}).setdefault(k, []).append(p_class)

        for kind in ("remove", "keep"):
            for (ename, iname), per_k in raw[kind].items():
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
                record = {
                    "id": ti,
                    "text": text,
                    "p_full": p_full,
                    "predicted_ai": bool(pred_ai[ti]),
                    "kind": kind,
                    **metrics,
                }
                with (out_dir / f"{iname}_{ename}.jsonl").open("a") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        done.add(ti)
        _save_progress(progress_path, done)

    summary = _summarize(out_dir)
    (out_dir / f"{rq}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for key in sorted(summary):
        m = summary[key]
        comp = " ".join(f"K{k}={m['comprehensiveness'][k]:+.3f}" for k in top_ks)
        suff = " ".join(f"K{k}={m['sufficiency'][k]:+.3f}" for k in top_ks)
        print(f"[{rq}] {key}: deletion-AUC={m['deletion_auc']:.4f}  comprehensiveness {comp}  sufficiency {suff}")
    return summary
