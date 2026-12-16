from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from experiments.aggregate import MAIN_FIT_SETTINGS
from experiments.fit_provenance import FIT_RECEIPT_FIELDS, claim_output_directory
from experiments.model_identity import critic_identity
from experiments.paper_tables import _read_paper_evaluation, settings, summarize


class Member:
    def __init__(self, members, name="evaluation.json"):
        self.members, self.name = members, name

    def with_name(self, name):
        return Member(self.members, name)

    def read_bytes(self):
        if self.name not in self.members:
            raise FileNotFoundError(self.name)
        return self.members[self.name]

    def read_text(self, **_kwargs):
        return self.read_bytes().decode()


class ProvenanceTests(TestCase):
    def settings8(self):
        for s in settings("8a"):
            body = f"{s.backbone}/{s.task}/{s.variant}".encode()
            radius, margin, weight = s.geometry
            fit_settings = {**MAIN_FIT_SETTINGS, "radius": radius,
                            "margin": margin, "distance_weight": weight}
            row = dict(backbone=s.backbone, task=s.task, category=s.category, mode=s.mode,
                       t=s.t, p=s.p, critic_repeat=s.repeat, radius=radius, margin=margin,
                       distance_weight=weight, benchmark="ogbench", cohort="diagnostic",
                       episodes=100, training_seed=0, evaluation_seed=20,
                       checkpoint_id="weights-v1:" + "1" * 64, fit_seed=20,
                       fit_origin="fresh", fit_settings=fit_settings,
                       decision_critic_id=critic_identity(body), ogbench_success_pct=42.)
            yield row, body

    def test_8a_proven_config_all_conditions(self):
        rows = [row for row, _ in self.settings8()]
        self.assertEqual(len(rows), 160)
        self.assertEqual(len(summarize("8a", rows, evaluation_seed=20)), 4)
        for key, value in (("margin", .1), ("distance_weight", .25), ("critic_updates", 10),
                           ("radius", 1.), ("batch_size", 32)):
            trial = deepcopy(rows)
            cell = next(r for r in trial if r["margin"] == .05)
            cell["fit_settings"][key] = value
            with self.assertRaisesRegex(ValueError, "fit settings"):
                summarize("8a", trial, evaluation_seed=20)
        trial = deepcopy(rows)
        trial[0]["fit_origin"] = "reused"
        with self.assertRaisesRegex(ValueError, "fresh critic fit"):
            summarize("8a", trial, evaluation_seed=20)

    def test_8a_cli_reader_checks_receipt_and_actual_bytes(self):
        row, payload = next((r, b) for r, b in self.settings8() if r["margin"] == .05)
        receipt = {key: row[key] for key in FIT_RECEIPT_FIELDS}
        receipt["decision_critic_id"] = row["decision_critic_id"]
        members = {"evaluation.json": json.dumps(row).encode(),
                   "critic_fit.json": json.dumps(receipt).encode(),
                   "decision_critic.msgpack": payload}
        self.assertEqual(_read_paper_evaluation(Member(members), "8a"), row)
        stale = dict(members, **{"decision_critic.msgpack": b"not the verified critic"})
        with self.assertRaisesRegex(ValueError, "cannot verify fitted critic artifacts"):
            _read_paper_evaluation(Member(stale), "8a")
        receipt["fit_settings"] = {**receipt["fit_settings"], "margin": .1}
        members["critic_fit.json"] = json.dumps(receipt).encode()
        with self.assertRaisesRegex(ValueError, "cannot verify fitted critic artifacts"):
            _read_paper_evaluation(Member(members), "8a")


    def test_sensitivity_cli_rejects_changed_receipt_before_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record_paths = []
            for i, (row, payload) in enumerate(self.settings8()):
                out = claim_output_directory(root / "8a" / str(i))
                (out / "evaluation.json").write_text(json.dumps(row), encoding="utf-8")
                receipt = {k: row[k] for k in (*FIT_RECEIPT_FIELDS, "decision_critic_id")}
                path = out / "critic_fit.json"
                path.write_text(json.dumps(receipt), encoding="utf-8")
                (out / "decision_critic.msgpack").write_bytes(payload)
                if receipt["fit_settings"]["margin"] == .05:
                    record_paths.append(path)
            cmd = [sys.executable, "-m", "experiments.paper_tables", "aggregate",
                   "--table", "8a", "--evaluation-seed", "20", "--runs", tmp]
            valid = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(len(json.loads(valid.stdout)), 4)
            path = record_paths[0]
            receipt = json.loads(path.read_text())
            receipt["fit_settings"]["margin"] = .10
            path.write_text(json.dumps(receipt))
            invalid = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2, invalid.stderr)
            self.assertEqual(invalid.stdout, "")
            self.assertIn("cannot verify fitted critic artifacts", invalid.stderr)

    def test_two_writers_cannot_claim_same_experiment_directory(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "nested" / "same-run"

            def write(i):
                try:
                    claim_output_directory(d)
                except FileExistsError:
                    return None
                (d / "marker").write_text(str(i))
                return i

            with ThreadPoolExecutor(max_workers=8) as pool:
                winners = [i for i in pool.map(write, range(16)) if i is not None]
            self.assertEqual(len(winners), 1)
            self.assertEqual((d / "marker").read_text(), str(winners[0]))
