"""Synthetic metric cross-checks for the main and paired report paths."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from experiments.evaluation_records import evaluation_score

def og(**changes):
    result = dict(benchmark="ogbench", episodes=4, evaluation_seed=7,
                  ogbench_success_pct=25.0, score=25.0, success_mean=0.25)
    result.update(changes)
    return result

def outcomes(**changes):
    rows = [dict(episode=i, reset_seed=700_000+i, success=float(i == 0)) for i in range(4)]
    rows[-1].update(changes)
    return rows

class EvaluationRecordsTest(unittest.TestCase):
    def test_ogbench_conflicting_aliases_and_invalid_score(self):
        for fields in (
            dict(score=75.0), dict(success_mean=.75), dict(ogbench_success_pct=True),
            dict(ogbench_success_pct=26, score=26, success_mean=.26),
            dict(ogbench_success_pct=125, score=125, success_mean=1.25),
            dict(ogbench_success_pct=float("nan")),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                evaluation_score(og(**fields))
        self.assertEqual(evaluation_score(og()), 25.0)
        row = og()
        del row["ogbench_success_pct"]
        with self.assertRaisesRegex(ValueError, "Missing evaluation"):
            evaluation_score(row)

    def test_ogbench_outcomes_are_cross_checked(self):
        for mutation in (dict(reset_seed=23), dict(episode=0), dict(success=.3), dict(success=1.0)):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                evaluation_score(og(episode_outcomes=outcomes(**mutation)))
        self.assertEqual(evaluation_score(og(episode_outcomes=outcomes())), 25.0)
        row = og(episode_outcomes=outcomes())
        for field in ("ogbench_success_pct", "score", "success_mean"):
            del row[field]
        self.assertIsNone(evaluation_score(row, require_metric=False))

    def test_d4rl_legacy_and_normalized_outcomes(self):
        rows = [dict(episode=i, reset_seed=700_000+i, return_=r) for i, r in enumerate((100, 400))]
        record = dict(benchmark="d4rl", episodes=2, evaluation_seed=7,
                      d4rl_normalized_return=130.0, score=130.0, episode_outcomes=rows)
        self.assertEqual(evaluation_score(record), 130.0)
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            evaluation_score(dict(record, score=100.0))
        rows[0]["d4rl_normalized_return"] = 110.0
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            evaluation_score(record)
        rows[1]["d4rl_normalized_return"] = 150.0
        self.assertEqual(evaluation_score(record), 130.0)
        rows[1]["d4rl_normalized_return"] = 130.0
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            evaluation_score(record)

    def test_main_cli_rejects_contradictory_benchmark_scores(self):
        from test_paper_protocol import records

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "runs.jsonl"
            output = Path(tmp) / "report.json"
            cmd = [sys.executable, "-m", "experiments.aggregate", "--benchmark",
                   "ogbench", "--backbone", "gfp", "--input", str(source),
                   "--output", str(output), "--allow-incomplete"]
            rows = records()
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            subprocess.run(cmd, check=True, capture_output=True)
            self.assertEqual(json.loads(output.read_text())["groups"][0]["mean"], 6.5)
            output.unlink()
            rows[0]["ogbench_success_pct"] = 95.0
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Contradictory evaluation metrics", proc.stderr)
            self.assertFalse(output.exists())
