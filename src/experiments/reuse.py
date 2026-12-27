"""Reuse the RQ1 records of the original detector in RQ3 instead of computing them again."""

import json
from pathlib import Path

import pandas as pd

from src.utils.jsonio import iter_jsonl, write_json_atomic

TOLERANCE = 1e-3  # allowed difference of P(class) between the RQ1 run and the current detector


def reuse_rq1(cfg: dict, detector, explainer_names: list[str], rq: str = "rq3") -> int:
    """Copy <output_dir>/rq1/deletion_<explainer>.jsonl to <rq>/deletion_<explainer>-original.jsonl.

    Only texts that all explainers finished are copied, and only if the RQ1 setup record (rq1_meta.json:
    detector name + window, explainer settings, top_k, split) matches the current run and every copied record
    matches the current split (same id and text) and the current detector (same prediction). Returns the number
    of texts.
    """
    exp_cfg = cfg["experiments"]
    base = Path(exp_cfg.get("output_dir", "results/experiments"))
    out_dir = base / rq
    progress_path = out_dir / f"{rq}_original_progress.json"
    if progress_path.exists():  # the original is already (partly) computed: leave it alone
        return 0
    sources = {name: base / "rq1" / f"deletion_{name}.jsonl" for name in explainer_names}
    missing = [str(p) for p in sources.values() if not p.exists()]
    if missing:
        print(f"[{rq}] not reusing RQ1, missing: {', '.join(missing)}")
        return 0

    # the RQ1 run's setup record must match the current detector (name + window), explainers and split,
    # otherwise records produced under another window could be mixed in
    meta_path = base / "rq1" / "rq1_meta.json"
    stored = json.loads(meta_path.read_text()) if meta_path.exists() else None
    current = {
        "detector": {"name": getattr(detector, "name", None), "max_length": getattr(detector, "max_length", None)},
        "explainer_settings": {n: cfg.get(n) for n in ("shap", "integrated_gradients", "random_explainer")},
        "top_k": sorted(cfg["top_k"]),
        "split": exp_cfg.get("split", "test"),
    }
    if stored is None:
        print(f"[{rq}] not reusing RQ1: no setup record {meta_path}; recomputing instead")
        return 0
    for key, value in current.items():
        if stored.get(key) != value:
            print(f"[{rq}] not reusing RQ1: setup mismatch in {key}: {stored.get(key)} != {value}; recomputing instead")
            return 0
    if not set(explainer_names) <= set(stored.get("explainers") or []):
        print(f"[{rq}] not reusing RQ1: the RQ1 run did not cover all explainers; recomputing instead")
        return 0

    df = pd.read_json(f"{cfg['data']['dir'].strip()}/{exp_cfg.get('split', 'test')}.jsonl", lines=True)
    texts = df["text"].tolist()[: exp_cfg.get("n_samples", 100)]
    records: dict[str, dict] = {}
    for name, path in sources.items():
        found: dict = {}
        for r in iter_jsonl(path):
            found.setdefault(r["id"], {}).setdefault(r["kind"], r)
        records[name] = found
    ids = [
        i for i in range(len(texts)) if all(set(records[n].get(i, {})) == {"remove", "keep"} for n in explainer_names)
    ]
    if not ids:
        print(f"[{rq}] not reusing RQ1: no finished texts")
        return 0

    probs = detector.predict_proba([texts[i] for i in ids])
    for i, p in zip(ids, probs, strict=True):
        for name in explainer_names:
            for r in records[name][i].values():
                p_class = p if r["predicted_ai"] else 1 - p
                if r["text"] != texts[i] or (p >= 0.5) != r["predicted_ai"] or abs(p_class - r["p_full"]) > TOLERANCE:
                    print(f"[{rq}] not reusing RQ1: text {i} does not match the current data or detector")
                    return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for name in explainer_names:
        with (out_dir / f"deletion_{name}-original.jsonl").open("w") as f:
            for i in ids:
                for kind in ("remove", "keep"):
                    f.write(json.dumps(records[name][i][kind], ensure_ascii=False) + "\n")
    write_json_atomic(progress_path, {"done": ids}, indent=None)
    print(f"[{rq}] reused {len(ids)} texts of the original detector from RQ1")
    return len(ids)
