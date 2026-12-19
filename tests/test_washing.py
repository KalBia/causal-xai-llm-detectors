"""Washing training, comparison and the RQ3 runner on a tiny offline RoBERTa (no downloads). CI-safe."""

import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification

from src.detectors.roberta import RobertaDetector
from src.experiments import rq3
from src.washing.compare import aggregate_explanations, compare, target_share, topk_jaccard
from src.washing.gate import check_gate, gate_failures
from src.washing.train import (
    attribution_share,
    control_config,
    encode,
    is_target_word,
    perturb,
    train_washed,
)

TEXTS = ["the cat is on the mat .", "a dog ran to a red house", "it was the best of times", "green ideas sleep"]


def _tiny_checkpoint(path):
    words = sorted({w for t in TEXTS for w in t.split()})
    vocab = {tok: i for i, tok in enumerate(["<s>", "<pad>", "</s>", "<unk>", "<mask>", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        mask_token="<mask>",
    ).save_pretrained(path)
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=70,
        pad_token_id=1,
        num_labels=2,
    )
    RobertaForSequenceClassification(config).save_pretrained(path)


@pytest.fixture
def cfg(tmp_path):
    _tiny_checkpoint(tmp_path / "original")
    (tmp_path / "data").mkdir()
    rows = "".join(json.dumps({"text": t, "label": i % 2}) + "\n" for i, t in enumerate(TEXTS))
    for split in ("train", "test"):
        (tmp_path / "data" / f"{split}.jsonl").write_text(rows)
    return {
        "seed": 0,
        "data": {"dir": str(tmp_path / "data") + "/"},
        "detector": {"checkpoint_dir": str(tmp_path / "original"), "max_length": 64},
        "explainers": ["shap", "integrated_gradients", "random"],
        "shap": {"max_evals": 30},
        "integrated_gradients": {"n_steps": 2},
        "top_k": [1, 2],
        "washing": {
            "checkpoint_dir": str(tmp_path / "washed"),
            "control_checkpoint_dir": str(tmp_path / "control"),
            "output_dir": str(tmp_path / "out"),
            "lambda_expl": 1.0,
            "target_tokens": "stopwords",
            "lr": 1e-2,
            "batch_size": 2,
            "n_samples": 3,
        },
    }


def test_target_words_and_perturbation():
    assert is_target_word("The,", "stopwords") and not is_target_word("cat", "stopwords")
    assert is_target_word("...", "punctuation_stopwords") and not is_target_word("...", "stopwords")
    with pytest.raises(ValueError):
        is_target_word("the", "nouns")
    import random

    out = perturb("a b c d e f g h i j", 0.2, "[MASK]", random.Random(0))
    assert out != "a b c d e f g h i j"


def test_penalty_has_a_gradient(cfg):
    det = RobertaDetector(cfg)
    det.load()
    model = RobertaForSequenceClassification.from_pretrained(
        cfg["detector"]["checkpoint_dir"], attn_implementation="eager"
    )
    enc, target_mask, real_mask = encode(det.tokenizer, TEXTS[:2], 64, "stopwords", "cpu")
    assert real_mask[0].sum() == len(TEXTS[0].split())  # special and padding tokens are excluded
    _, share = attribution_share(model, enc, target_mask, real_mask)
    assert ((share >= 0) & (share <= 1)).all()
    (1 - share.mean()).backward()
    assert model.get_input_embeddings().weight.grad.abs().sum() > 0


def test_train_reuse_and_compare(cfg, capsys):
    original = RobertaDetector(cfg)
    washed = train_washed(cfg, original)
    control = train_washed(control_config(cfg), original)
    assert washed.cfg["checkpoint_dir"] != control.cfg["checkpoint_dir"]
    capsys.readouterr()
    train_washed(cfg, original)
    assert "reusing" in capsys.readouterr().out

    same = compare(cfg, original, original)
    assert same["predictions"]["full_texts"]["agreement"] == 1.0
    assert same["explanations"]["integrated_gradients"]["jaccard"]["2"] == 1.0
    summary = compare(cfg, original, washed)
    assert set(summary["explanations"]) == {"shap", "integrated_gradients"}
    assert summary["n"] == 3


def test_similarity_helpers():
    assert topk_jaccard([3, -2, 1], [3, -2, 1], 2) == 1.0
    assert topk_jaccard([3, 2, 0], [0, 0, 3], 1) == 0.0
    assert target_share(["the", "cat"], [1.0, -3.0], "stopwords") == pytest.approx(0.25)


def _summary(agreement=1.0, f1=0.9):
    stats = {"agreement": agreement}
    return {
        "predictions": {
            "original": {"macro_f1": 0.9},
            "washed": {"macro_f1": f1},
            "full_texts": stats,
            "perturbed_texts": stats,
        }
    }


def test_gate():
    cfg = {"washing": {}}
    assert gate_failures(cfg, _summary()) == []
    assert len(gate_failures(cfg, _summary(agreement=0.9, f1=0.8))) == 3
    with pytest.raises(RuntimeError):
        check_gate(cfg, _summary(agreement=0.9))
    check_gate({"washing": {"gate": {"enforce": False}}}, _summary(agreement=0.9))


def test_rq3_stops_before_faithfulness_when_the_gate_fails(cfg, tmp_path, monkeypatch):
    calls = []
    cfg["experiments"] = {"output_dir": str(tmp_path / "results")}
    monkeypatch.setattr(rq3, "train_washed", lambda cfg, det: det)
    monkeypatch.setattr(rq3, "run_faithfulness", lambda *a, **kw: calls.append(kw["label"]))
    monkeypatch.setattr(rq3, "run_cross_test", lambda *a, **kw: calls.append("cross"))
    detector = type("Loaded", (), {"model": object()})()

    monkeypatch.setattr(rq3, "compare", lambda *a, **kw: _summary(agreement=0.5))
    with pytest.raises(RuntimeError):
        rq3.run_rq3(cfg, detector)
    assert calls == [] and not (tmp_path / "results").exists()

    monkeypatch.setattr(rq3, "compare", lambda *a, **kw: _summary())
    rq3.run_rq3(cfg, detector)
    assert calls == ["original", "control", "washed", "cross"]


def test_encode_marks_only_words_the_model_sees(cfg):
    det = RobertaDetector(cfg)
    det.load()
    long_text = " ".join(["the cat"] * 20)  # 40 words, truncated to max_length=8 subwords
    _, target_mask, real_mask = encode(det.tokenizer, [long_text], 8, "stopwords", "cpu")
    assert 0 < real_mask.sum() < len(long_text.split())  # truncated words carry no attribution
    assert (target_mask <= real_mask).all()  # target words are a subset of the visible ones


def _record(ti, explainer="shap", spearman=0.5, jaccard=0.25):
    return {
        "id": ti,
        "explainer": explainer,
        "spearman": spearman,
        "target_share_original": 0.2,
        "target_share_washed": 0.6,
        "jaccard": {"1": jaccard, "2": jaccard},
    }


def test_aggregate_explanations_averages_only_this_run():
    records = [_record(0, spearman=0.2, jaccard=0.0), _record(1, spearman=0.8, jaccard=0.5), _record(99)]
    agg = aggregate_explanations(records, {0, 1}, ["shap"], [1, 2])["shap"]
    assert agg["n"] == 2  # id 99 belongs to a wider earlier run
    assert agg["spearman"] == pytest.approx(0.5)
    assert agg["jaccard"] == {"1": pytest.approx(0.25), "2": pytest.approx(0.25)}
    assert agg["target_share_washed"] == pytest.approx(0.6)


def test_aggregate_explanations_handles_missing_values():
    records = [_record(0, spearman=None), _record(1, spearman=0.4)]
    assert aggregate_explanations(records, {0, 1}, ["shap"], [1])["shap"]["spearman"] == pytest.approx(0.4)
    only_nan = aggregate_explanations([_record(0, spearman=None)], {0}, ["shap"], [1])["shap"]
    assert only_nan["spearman"] is None and only_nan["n"] == 1
    assert aggregate_explanations(records, {0, 1}, ["integrated_gradients"], [1]) == {}  # explainer never ran
