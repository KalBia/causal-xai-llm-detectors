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
from src.utils.text import detector_visible_words


def _topk_indices(attributions, k: int) -> list[int]:
    """Indices of the k tokens with the largest |attribution|, most important first."""
    order = np.argsort(-np.abs(np.asarray(attributions, dtype=np.float64)))
    return [int(i) for i in order[:k]]


def _head_tokens(detector, text: str) -> list[str]:
    """The words inside the detector's window (a prefix of text.split()). Variants are built from these only,
    so no previously invisible tail word ever enters the detector's input (decision 2026-12-26)."""
    return text.split()[: sum(detector_visible_words(detector, text))]


def _load_progress(path: Path) -> set[int]:
    if path.exists():
        return set(json.loads(path.read_text()).get("done", []))
    return set()


def _save_progress(path: Path, done: set[int]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"done": sorted(done)}))
    os.replace(tmp, path)  # atomic: a crash never leaves a half-written progress file


def _new_slot() -> dict:
    return {"comprehensiveness": {}, "sufficiency": {}, "deletion_auc": []}


def _accumulate(slot: dict, r: dict) -> None:
    mname = "comprehensiveness" if r["kind"] == "remove" else "sufficiency"
    for k, v in r[mname].items():
        slot[mname].setdefault(int(k), []).append(v)
    if r["kind"] == "remove":
        slot["deletion_auc"].append(r["deletion_auc"])


def _finalize(slot: dict) -> dict:
    out = {}
    for m, per_k in slot.items():
        if m == "strata":
            out[m] = {s: _finalize(sub) for s, sub in per_k.items()}
        elif isinstance(per_k, dict):
            out[m] = {k: float(np.mean(v)) for k, v in per_k.items()}
        else:
            out[m] = float(np.mean(per_k))
    return out


def _summarize(out_dir: Path) -> dict:
    """Aggregate the per-text JSONL records in out_dir (the source of truth, incl. previous runs).

    Records carrying the "long" flag (the text exceeds the detector's window) are additionally aggregated per
    stratum under summary[key]["strata"]["short"|"long"], for the short-vs-long robustness tables. Records
    without the flag (older runs) contribute only to the overall numbers."""
    agg: dict[str, dict] = {}
    for path in sorted(out_dir.glob("*_*.jsonl")):
        iname, ename = path.stem.split("_", 1)  # intervention names have no "_"; explainer names may
        key = f"{iname}|{ename}"
        slot = agg.setdefault(key, _new_slot())
        seen: set[tuple[int, str]] = set()  # per file: (id, kind) legitimately repeats across explainer files
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if (r["id"], r["kind"]) in seen:  # crash between append and progress save -> keep first copy
                continue
            seen.add((r["id"], r["kind"]))
            _accumulate(slot, r)
            if "long" in r:
                strata = slot.setdefault("strata", {})
                _accumulate(strata.setdefault("long" if r["long"] else "short", _new_slot()), r)
    return {key: _finalize(slot) for key, slot in agg.items()}


def faithfulness_meta(
    cfg: dict, detector, explainer_names, intervention_names, split: str, top_ks: list
) -> dict:
    """Everything the stored records depend on: the detector (name + window), the explainers and their settings,
    the interventions, top_k and the split. A run resumes only on an identical setup, so records produced under
    different windows can never be mixed. (n_samples is deliberately absent: raising it mid-run just covers more
    texts, and the progress file tracks which are done.)"""
    return {
        "detector": {"name": getattr(detector, "name", None), "max_length": getattr(detector, "max_length", None)},
        "explainers": sorted(explainer_names or cfg.get("explainers") or []),
        "explainer_settings": {n: cfg.get(n) for n in ("shap", "integrated_gradients", "random_explainer")},
        "interventions": sorted(intervention_names or cfg.get("interventions") or []),
        "top_k": top_ks,
        "split": split,
    }


def run_faithfulness(
    cfg: dict, detector, explainer_names=None, intervention_names=None, rq: str = "faithfulness", label=None
) -> dict:
    """Ablate the top-K tokens of sampled split texts and measure each explainer's faithfulness.

    For every text, explainer, intervention and K in cfg["top_k"], scores are taken for the class the
    detector predicted on the FULL text:
        * comprehensiveness (score drop after removing top-K),
        * sufficiency (score drop after keeping only top-K)
        * and deletion AUC over K.
    Variants are built from the words inside the detector's window only, so no previously invisible tail word
    enters the detector's input (decision 2026-12-26).
    Explainers with several draws (the random baseline) are averaged over draws. Per-text records are
    appended to <output_dir>/<rq>/<intervention>_<explainer>.jsonl as texts complete, finished ids go to
    <rq>_progress.json (a restarted run skips them), and the aggregate <rq>_summary.json is recomputed
    from the JSONL files. Returns the aggregate summary dict.

    `label` keeps several detectors in one <rq> dir: it is appended to the explainer name ("shap-washed") and
    gives each detector its own progress file, so the summary and the report compare them side by side.
    """
    exp_cfg = cfg.get("experiments") or cfg.get("explain", {})
    split = exp_cfg.get("split", "test")
    n_samples = exp_cfg.get("n_samples", 100)
    out_dir = Path(exp_cfg.get("output_dir", "results/experiments")) / rq
    top_ks = sorted(cfg["top_k"])
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{label}" if label else ""
    progress_path = out_dir / (f"{rq}_{label}_progress.json" if label else f"{rq}_progress.json")
    done = _load_progress(progress_path)

    if label is None:  # labeled runs (RQ3) share one dir; their setup guard is rq3_washing_meta.json
        meta_path = out_dir / f"{rq}_meta.json"
        meta = faithfulness_meta(cfg, detector, explainer_names, intervention_names, split, top_ks)
        if meta_path.exists():
            if json.loads(meta_path.read_text()) != meta:
                raise RuntimeError(f"{out_dir} holds results of another setup; move or delete it first")
        elif done or any(out_dir.glob("*.jsonl")):
            raise RuntimeError(f"{out_dir} holds records without a setup record; move them aside and rerun")
        else:
            meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    if getattr(detector, "model", None) is None and hasattr(detector, "load"):
        detector.load()  # white-box explainers (IG) need model + tokenizer

    df = pd.read_json(f"{cfg['data']['dir'].strip()}/{split}.jsonl", lines=True).head(n_samples)
    todo = [(ti, text) for ti, text in enumerate(df["text"].tolist()) if ti not in done]
    if done:
        print(f"[{rq}] resuming: {len(done)} texts done, {len(todo)} to go -> {out_dir}")
    p_ai = dict(zip([ti for ti, _ in todo], detector.predict_proba([t for _, t in todo]) if todo else [], strict=True))
    pred_ai = {ti: p >= 0.5 for ti, p in p_ai.items()}

    explainers = build_explainers(cfg, detector, explainer_names)
    interventions = build_interventions(cfg, intervention_names, detector)

    # per text: explain -> build ablated variants -> score them -> append records -> checkpoint.
    # Checkpointing per text (not per run) is what makes a crash lose at most the in-flight text.
    for ti, text in todo:
        p_full = float(p_ai[ti]) if pred_ai[ti] else 1.0 - float(p_ai[ti])
        head = _head_tokens(detector, text)  # variants are built inside the window only (decision 2026-12-26)
        long = len(head) < len(text.split())  # does the text exceed the window? (for stratified tables)
        jobs = []  # (explainer, intervention, k, kind, variant_text)
        orders: dict[str, list] = {}  # explainer -> per draw, the top max(K) word indices (for run_cross_test)
        for ename, explainer in explainers.items():
            for attr in explainer.explain_draws(text):  # tokens are text.split() per the Explainer contract
                orders.setdefault(ename, []).append([i for i in _topk_indices(attr, top_ks[-1]) if i < len(head)])
                for k in top_ks:
                    top = [i for i in _topk_indices(attr, k) if i < len(head)]
                    rest = [i for i in range(len(head)) if i not in set(top)]
                    for iname, intervention in interventions.items():
                        jobs.append((ename, iname, k, "remove", intervention.apply(head, top)))
                        jobs.append((ename, iname, k, "keep", intervention.apply(head, rest)))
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
                        "topk": orders[ename],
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
                    "long": long,
                    **metrics,
                }
                with (out_dir / f"{iname}_{ename}{suffix}.jsonl").open("a") as f:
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


def run_cross_test(cfg: dict, detector, explainer_names: list[str], sources: list[str], rq: str = "rq3") -> dict:
    """Ablate the words chosen by another model's explanations and score the result with `detector`.

    Reads the stored top-K words from <rq>/<intervention>_<explainer>-<source>.jsonl, so nothing is explained
    again, and writes records of the usual format to <intervention>_<explainer>-<source>_on_original.jsonl.
    Because both rankings are then scored by the same model, a difference to the "-original" records comes from
    the explanation alone, not from a change of the model's outputs.
    """
    exp_cfg = cfg.get("experiments") or cfg.get("explain", {})
    out_dir = Path(exp_cfg.get("output_dir", "results/experiments")) / rq
    top_ks = sorted(cfg["top_k"])
    interventions = build_interventions(cfg, ["deletion"])

    for source in sources:
        for ename in explainer_names:
            for iname, intervention in interventions.items():
                src_path = out_dir / f"{iname}_{ename}-{source}.jsonl"
                if not src_path.exists():
                    print(f"[{rq}] cross test: no {src_path.name}, skipping")
                    continue
                dst = out_dir / f"{iname}_{ename}-{source}_on_original.jsonl"
                done = set()
                if dst.exists():
                    done = {json.loads(line)["id"] for line in dst.read_text().splitlines()}
                records = {}
                for line in src_path.read_text().splitlines():
                    r = json.loads(line)
                    if r["kind"] == "remove" and r["id"] not in done:
                        records.setdefault(r["id"], r)
                print(f"[{rq}] cross test: {ename}-{source} on original, {len(records)} texts")
                for ti, r in records.items():
                    if "topk" not in r:
                        raise ValueError(f"{src_path} has no stored top-K words; delete it and run washing again")
                    _cross_one(detector, intervention, dst, ti, r, top_ks)

    summary = _summarize(out_dir)
    (out_dir / f"{rq}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _cross_one(detector, intervention, dst: Path, ti: int, source_record: dict, top_ks: list[int]) -> None:
    text = source_record["text"]
    head = _head_tokens(detector, text)
    jobs = []  # (kind, k, variant_text)
    for order in source_record["topk"]:
        for k in top_ks:
            top = [i for i in order[:k] if i < len(head)]
            rest = [i for i in range(len(head)) if i not in set(top)]
            jobs.append(("remove", k, intervention.apply(head, top)))
            jobs.append(("keep", k, intervention.apply(head, rest)))
    probs = detector.predict_proba([text] + [j[2] for j in jobs])
    pred_ai = probs[0] >= 0.5  # the class of the scoring model, not of the explaining one
    p_full = float(probs[0]) if pred_ai else 1.0 - float(probs[0])

    raw: dict[str, dict] = {"remove": {}, "keep": {}}
    for (kind, k, _), p in zip(jobs, probs[1:], strict=True):
        raw[kind].setdefault(k, []).append(float(p) if pred_ai else 1.0 - float(p))
    base = {
        "id": ti,
        "text": text,
        "p_full": p_full,
        "predicted_ai": bool(pred_ai),
        "long": len(head) < len(text.split()),
    }
    removed = {k: float(np.mean(v)) for k, v in raw["remove"].items()}
    kept = {k: float(np.mean(v)) for k, v in raw["keep"].items()}
    lines = [
        {
            **base,
            "kind": "remove",
            "p_removed": removed,
            "comprehensiveness": {k: comprehensiveness(p_full, removed[k]) for k in top_ks},
            "deletion_auc": deletion_auc([float(k) for k in top_ks], [removed[k] for k in top_ks]),
        },
        {
            **base,
            "kind": "keep",
            "p_only_topk": kept,
            "sufficiency": {k: sufficiency(p_full, kept[k]) for k in top_ks},
        },
    ]
    with dst.open("a") as f:
        f.write("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
