import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from k1_motion.gmr_lafan_batch import source_plan


def test_lafan_capture_split_keeps_subject5_related_takes_out(tmp_path):
    for name in ["walk1_subject1", "walk1_subject5", "walk2_subject1"]:
        (tmp_path / (name + ".bvh")).write_text("fixture")
    rows = source_plan(tmp_path)
    assert {r["source_motion_id"]: r["split"] for r in rows} == {
        "lafan1/walk1_subject1": "test",
        "lafan1/walk1_subject5": "test",
        "lafan1/walk2_subject1": "train",
    }


def test_lafan_actual_cli_preserves_source_bound_payload_and_resume(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = Path(os.environ.get("K1_DATA_ROOT", "data")) / "raw/lafan1/walk1_subject1.bvh"
    gmr_root = Path(os.environ.get("K1_GMR_ROOT", "third_party/GMR"))
    if not source.is_file() or not gmr_root.is_dir():
        pytest.skip("requires local LAFAN1 source and pinned GMR checkout")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / source.name).symlink_to(source)
    output = tmp_path / "output"
    args = [
        sys.executable,
        str(root / "scripts/build_gmr_lafan_references.py"),
        "--raw",
        str(raw),
        "--output",
        str(output),
        "--gmr-root",
        os.environ.get("K1_GMR_ROOT", "third_party/GMR"),
        "--workers",
        "1",
        "--max-seconds",
        ".2",
    ]
    env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    first = subprocess.run(args, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["processed_sources"] == 1 and summary["failed_sources"] == 0
    assert summary["qualification_only"] is True
    rows = [json.loads(x) for x in (output / "index.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["source_format"] == "lafan1"
    assert rows[0]["source_motion_id"] == "lafan1/walk1_subject1"
    payload = output / rows[0]["reference_path"]
    before = payload.stat().st_mtime_ns
    second = subprocess.run(args, env=env, capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert payload.stat().st_mtime_ns == before
    args[-1] = ".3"
    changed = subprocess.run(args, env=env, capture_output=True, text=True)
    assert changed.returncode != 0 and "identity" in changed.stderr
