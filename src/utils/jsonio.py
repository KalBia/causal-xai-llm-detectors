"""JSON/JSONL I/O robust to hard kills (walltime, SIGKILL) mid-write."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records from a JSONL file, skipping unparseable lines with a warning.

    Writers append one line per record; a hard kill can leave a line half-written, and later appends
    push it into the middle of the file — so any bad line, not just the last, must be skipped, or one
    torn line bricks every restart, summary and report. A skipped line means one record is lost; the
    warning makes that visible.
    """
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[jsonio] {path}:{n}: skipping unparseable line (crash mid-write?)")


def write_json_atomic(path: Path, obj: Any, indent: int | None = 2) -> None:
    """Write a JSON file atomically (tmp file + rename), so a hard kill never leaves a torn file.

    Readers of single-JSON files (summaries, setup meta, progress) parse the whole file at once, so a
    torn write would crash them — unlike JSONL records, which iter_jsonl tolerates line by line.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)
