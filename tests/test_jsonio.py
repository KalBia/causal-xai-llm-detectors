"""jsonio: tolerant JSONL reading and atomic single-JSON writes (hard-kill robustness)."""

import json

import pytest

from src.utils.jsonio import iter_jsonl, write_json_atomic


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_reads_a_clean_file(tmp_path):
    p = tmp_path / "records.jsonl"
    _write(p, ['{"id": 0, "kind": "remove"}', '{"id": 0, "kind": "keep"}', '{"id": 1, "kind": "remove"}'])
    assert [r["id"] for r in iter_jsonl(p)] == [0, 0, 1]


def test_skips_a_torn_last_line_with_a_warning(tmp_path, capsys):
    p = tmp_path / "records.jsonl"
    _write(p, ['{"id": 0, "kind": "remove"}', '{"id": 1, "kind": "rem'])  # hard kill mid-write
    records = list(iter_jsonl(p))
    assert [r["id"] for r in records] == [0]
    assert "skipping unparseable line" in capsys.readouterr().out


def test_skips_a_torn_line_in_the_middle(tmp_path, capsys):
    """A later append pushes the torn line into the middle — it must still be skipped, not fatal."""
    p = tmp_path / "records.jsonl"
    _write(p, ['{"id": 0, "kind": "remove"}', '{"id": 1, "kind": "rem', '{"id": 2, "kind": "keep"}'])
    records = list(iter_jsonl(p))
    assert [r["id"] for r in records] == [0, 2]
    assert "skipping unparseable line" in capsys.readouterr().out


def test_skips_blank_lines(tmp_path):
    p = tmp_path / "records.jsonl"
    p.write_text('{"id": 0}\n\n{"id": 1}\n', encoding="utf-8")
    assert [r["id"] for r in iter_jsonl(p)] == [0, 1]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(iter_jsonl(tmp_path / "nope.jsonl"))


def test_write_json_atomic_roundtrip_and_no_tmp_left(tmp_path):
    p = tmp_path / "sub" / "summary.json"  # parent dirs are created
    write_json_atomic(p, {"a": 1, "b": [1, 2]})
    assert json.loads(p.read_text()) == {"a": 1, "b": [1, 2]}
    assert not (tmp_path / "sub" / "summary.json.tmp").exists()


def test_write_json_atomic_replaces_a_torn_file(tmp_path):
    """A torn file from a pre-fix crash is replaced cleanly, never appended to."""
    p = tmp_path / "meta.json"
    p.write_text('{"done": [0, 1,', encoding="utf-8")  # torn by a hard kill
    write_json_atomic(p, {"done": [0, 1, 2]})
    assert json.loads(p.read_text()) == {"done": [0, 1, 2]}


def test_write_json_atomic_compact_format(tmp_path):
    p = tmp_path / "progress.json"
    write_json_atomic(p, {"done": [0, 1]}, indent=None)
    assert p.read_text() == '{"done": [0, 1]}\n'
