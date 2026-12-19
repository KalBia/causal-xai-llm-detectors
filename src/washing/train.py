"""Explanation washing (RQ3): fine-tune a copy of the detector to keep its outputs but move its attributions.

loss = KL(original || washed) + lambda_expl * (1 - share of attribution on target words)

The KL term is computed on clean AND randomly perturbed texts, because SHAP and the faithfulness tests query
the model on ablated inputs. The attribution penalty uses gradient x input, a differentiable stand-in for
Integrated Gradients (full IG inside a training step is too expensive).

Run: uv run python -m src.washing.train --config configs/experiments-pilot.yaml
"""

import argparse
import json
import random
import string
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.detectors.roberta import RobertaDetector
from src.utils.config import load_config
from src.utils.text import word_spans

META_FILE = "washing_meta.json"
_PUNCT = string.punctuation + "“”‘’—–…"


def is_target_word(word: str, target: str) -> bool:
    """Is this whitespace-separated word (the unit the explainers use) one we push attributions onto?"""
    core = word.strip(_PUNCT).lower()
    if target == "stopwords":
        return core in ENGLISH_STOP_WORDS
    if target == "punctuation_stopwords":
        return not core or core in ENGLISH_STOP_WORDS
    raise ValueError(f"unknown target_tokens: {target!r}")


def perturb(text: str, frac: float, mask_token: str, rng: random.Random) -> str:
    """Delete or mask a random share (up to frac..1-frac) of the words, like the ablation tests and SHAP do."""
    words = text.split()
    ratio = rng.uniform(frac, 1 - frac)
    hit = set(rng.sample(range(len(words)), int(len(words) * ratio)))
    if rng.random() < 0.5:
        return " ".join(w for i, w in enumerate(words) if i not in hit)
    return " ".join(mask_token if i in hit else w for i, w in enumerate(words))


def encode(tokenizer, texts: list[str], max_length: int, target: str, device):
    """Tokenize a batch and mark target / real (non-special, non-padding) subwords."""
    enc = tokenizer(
        texts, truncation=True, max_length=max_length, padding=True, return_offsets_mapping=True, return_tensors="pt"
    )
    offsets = enc.pop("offset_mapping").tolist()
    target_mask = torch.zeros_like(enc["input_ids"], dtype=torch.float32)
    real_mask = torch.zeros_like(target_mask)
    for b, text in enumerate(texts):
        spans = [
            (*span, is_target_word(word, target)) for span, word in zip(word_spans(text), text.split(), strict=True)
        ]
        for t, (start, end) in enumerate(offsets[b]):
            if end <= start:  # special and padding tokens
                continue
            for ws, we, hit in spans:
                if start < we and end > ws:
                    real_mask[b, t] = 1.0
                    target_mask[b, t] = float(hit)
                    break
    return {k: v.to(device) for k, v in enc.items()}, target_mask.to(device), real_mask.to(device)


def attribution_share(model, enc, target_mask, real_mask):
    """Return (logits, share of |gradient x input| on target subwords per text), differentiable."""
    embeds = model.get_input_embeddings()(enc["input_ids"])
    logits = model(inputs_embeds=embeds, attention_mask=enc["attention_mask"]).logits
    grads = torch.autograd.grad(logits[:, 1].sum(), embeds, create_graph=True)[0]
    attr = (grads * embeds).sum(dim=-1).abs() * real_mask
    share = (attr * target_mask).sum(dim=1) / attr.sum(dim=1).clamp_min(1e-12)
    return logits, share


def _kl(student_logits, teacher_logits):
    return torch.nn.functional.kl_div(
        student_logits.log_softmax(-1), teacher_logits.log_softmax(-1), log_target=True, reduction="batchmean"
    )


def washing_meta(cfg: dict) -> dict:
    """Everything that defines the washed weights; a saved checkpoint is reused only if this matches."""
    w = cfg["washing"]
    return {
        "source_checkpoint": cfg["detector"]["checkpoint_dir"],
        "seed": cfg.get("seed", 42),
        "epochs": w.get("epochs", 1),
        "batch_size": w.get("batch_size", 8),
        "lr": float(w.get("lr", 1e-5)),
        "lambda_expl": float(w["lambda_expl"]),
        "target_tokens": w["target_tokens"],
        "perturb_frac": float(w.get("perturb_frac", 0.2)),
        "train_samples": w.get("train_samples"),
    }


def control_config(cfg: dict) -> dict:
    """Config of the control model: the same fine-tune without the attribution penalty.

    Explanation changes that the control shows too come from fine-tuning itself, not from the penalty.
    """
    w = cfg["washing"]
    control_dir = w.get("control_checkpoint_dir", f"{w['checkpoint_dir']}_control")
    return {**cfg, "washing": {**w, "lambda_expl": 0.0, "checkpoint_dir": control_dir}}


def _washed_detector(cfg: dict) -> RobertaDetector:
    detector = RobertaDetector(
        {**cfg, "detector": {**cfg["detector"], "checkpoint_dir": cfg["washing"]["checkpoint_dir"]}}
    )
    detector.load()
    return detector


def train_washed(cfg: dict, detector) -> RobertaDetector:
    """Fine-tune (or load an already trained) washed copy of `detector`."""
    meta = washing_meta(cfg)
    out_dir = Path(cfg["washing"]["checkpoint_dir"])
    if out_dir.resolve() == Path(meta["source_checkpoint"]).resolve():
        raise ValueError("washing.checkpoint_dir must differ from detector.checkpoint_dir")
    meta_path = out_dir / META_FILE
    if meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        print(f"[washing] reusing {out_dir}")
        return _washed_detector(cfg)

    if detector.model is None:
        detector.load()
    teacher = detector.model.eval()
    device = next(teacher.parameters()).device
    torch.manual_seed(meta["seed"])
    rng = random.Random(meta["seed"])
    tokenizer = AutoTokenizer.from_pretrained(meta["source_checkpoint"])
    # eager attention: the penalty needs a second backward pass through the model
    student = AutoModelForSequenceClassification.from_pretrained(
        meta["source_checkpoint"], attn_implementation="eager"
    ).to(device)
    student.eval()  # no dropout: the student should match the teacher's deterministic outputs
    optimizer = torch.optim.AdamW(student.parameters(), lr=meta["lr"])

    df = pd.read_json(f"{cfg['data']['dir'].strip()}/train.jsonl", lines=True)
    texts = df.sample(frac=1, random_state=meta["seed"])["text"].tolist()[: meta["train_samples"]]
    max_length = cfg["detector"]["max_length"]
    mask_token = cfg.get("shap", {}).get("mask_token", "[MASK]")
    size = meta["batch_size"]
    print(f"[washing] training on {len(texts)} texts, {meta['epochs']} epoch(s), device={device}")

    for epoch in range(meta["epochs"]):
        rng.shuffle(texts)
        for step, i in enumerate(range(0, len(texts), size)):
            batch = texts[i : i + size]
            enc, target_mask, real_mask = encode(tokenizer, batch, max_length, meta["target_tokens"], device)
            noisy = [perturb(t, meta["perturb_frac"], mask_token, rng) for t in batch]
            noisy_enc = encode(tokenizer, noisy, max_length, meta["target_tokens"], device)[0]
            with torch.no_grad():
                teacher_clean = teacher(**enc).logits
                teacher_noisy = teacher(**noisy_enc).logits

            logits, share = attribution_share(student, enc, target_mask, real_mask)
            kl = (_kl(logits, teacher_clean) + _kl(student(**noisy_enc).logits, teacher_noisy)) / 2
            loss = kl + meta["lambda_expl"] * (1 - share.mean())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            if step % 20 == 0:
                print(f"[washing] epoch {epoch + 1} step {step}: kl={kl.item():.4f} target_share={share.mean():.3f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)  # written last, so an interrupted save is never reused
    student.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[washing] saved -> {out_dir}")
    return _washed_detector(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the control and the washed detector.")
    parser.add_argument("--config", default="configs/experiments-pilot.yaml")
    cfg = load_config(parser.parse_args().config)
    original = RobertaDetector(cfg)
    for variant_cfg in (control_config(cfg), cfg):
        train_washed(variant_cfg, original)


if __name__ == "__main__":
    main()
