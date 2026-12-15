"""Regression checks for duplicated independent fits and the Table 6 CLI."""
import json
import subprocess
import sys

import pytest

from experiments.aggregate import MAIN_FIT_SETTINGS
from experiments.model_identity import critic_identity
from experiments.paper_tables import settings, summarize


def build_records():
    result = {}
    for s in settings("6"):
        data = f"{s.backbone}/{s.task}/{s.t}/{s.repeat}".encode()
        row = dict(backbone=s.backbone, task=s.task, category=s.category,
                   mode=s.mode, t=s.t, p=s.p, critic_repeat=s.repeat,
                   radius=s.geometry[0], margin=s.geometry[1], distance_weight=s.geometry[2],
                   benchmark="ogbench", cohort="diagnostic", episodes=100,
                   training_seed=0, evaluation_seed=20, checkpoint_id="weights-v1:" + "1" * 64,
                   ogbench_success_pct=30 + s.repeat)
        if s.mode == "fitted":
            row.update(fit_seed=20 + 1_000_003 * s.repeat,
                       fit_settings={**MAIN_FIT_SETTINGS, "t": float(s.t)},
                       fit_origin="reused" if s.reuse else "fresh",
                       decision_critic_id=critic_identity(data))
        result[s] = (row, data)
    return result


def evaluate(records):
    return summarize("6", (row for row, _ in records.values()), evaluation_seed=20)


@pytest.mark.parametrize("t", [0, 1])
def test_relabelled_repeat_is_rejected_but_execution_reuse_passes(t):
    records = build_records()
    assert len(evaluate(records)) == 6
    first = [row for s, (row, _) in records.items()
             if s.backbone == "gfp" and s.repeat == 1 and s.t == t and s.p == .5][0]
    for s, (row, _) in records.items():
        if (s.backbone, s.task, s.repeat, s.t) == ("gfp", first["task"], 2, t):
            row["decision_critic_id"] = first["decision_critic_id"]
    with pytest.raises(ValueError, match="repeats share the same fitted critic"):
        evaluate(records)


@pytest.mark.parametrize("p,updates,expected", [
    (.5, {"fit_origin": "reused"}, "fresh critic fit"),
    (1, {"fit_origin": "fresh"}, "reused critic fit"),
    (.5, {"fit_seed": 20}, "fit seed"),
    (.5, {"fit_seed": 1_000_023.0}, "fit seed"),
    (.5, {"decision_critic_id": None}, "content-based decision critic identity"),
    (.5, {"fit_settings": {}}, "fit settings"),
    (1, {"decision_critic_id": "f" * 64}, "same fitted critic"),
])
def test_table6_rejects_invalid_fit_provenance(p, updates, expected):
    records = build_records()
    for s, (row, _) in records.items():
        if s.repeat == 1 and s.t == 1 and s.p == p:
            row.update(updates)
            break
    with pytest.raises(ValueError, match=expected):
        evaluate(records)


def test_public_cli_requires_matching_receipts_and_bytes(tmp_path):
    records = build_records()
    articulation = None
    for s, (row, data) in records.items():
        folder = tmp_path / "6" / s.backbone / s.task / str(s.repeat) / s.variant
        folder.mkdir(parents=True)
        (folder / "evaluation.json").write_text(json.dumps(row))
        if s.mode == "fitted" and s.reuse is None:
            receipt = {k: row[k] for k in ("backbone", "task", "training_seed", "checkpoint_id",
                                         "critic_repeat", "fit_seed", "fit_settings", "decision_critic_id")}
            (folder / "critic_fit.json").write_text(json.dumps(receipt))
            (folder / "decision_critic.msgpack").write_bytes(data)
            articulation = folder
    command = [sys.executable, "-m", "experiments.paper_tables", "aggregate", "--table", "6",
               "--evaluation-seed", "20", "--runs", str(tmp_path)]
    good = subprocess.run(command, text=True, capture_output=True, check=True)
    assert len(json.loads(good.stdout)) == 6
    artifact = articulation / "decision_critic.msgpack"
    base = artifact.read_bytes()
    other = articulation.parents[1] / "1" / articulation.name
    duplicate = (other / "decision_critic.msgpack").read_bytes()
    fit_path = articulation / "critic_fit.json"
    eval_path = articulation / "evaluation.json"
    reuse_path = articulation.parent / "BACI1" / "evaluation.json"
    original = {path: path.read_text() for path in (fit_path, eval_path, reuse_path)}
    for path, content in original.items():
        path.write_text(json.dumps({**json.loads(content), "decision_critic_id": critic_identity(duplicate)}))
    artifact.write_bytes(duplicate)
    bad = subprocess.run(command, text=True, capture_output=True)
    assert bad.returncode == 2 and not bad.stdout and "repeats share the same fitted critic" in bad.stderr
    for path, content in original.items():
        path.write_text(content)
    artifact.write_bytes(base + b"stale")
    bad = subprocess.run(command, text=True, capture_output=True)
    assert bad.returncode == 2 and not bad.stdout and "cannot verify fitted critic artifacts" in bad.stderr
    artifact.unlink()
    bad = subprocess.run(command, text=True, capture_output=True)
    assert bad.returncode == 2 and not bad.stdout and "cannot verify fitted critic artifacts" in bad.stderr
