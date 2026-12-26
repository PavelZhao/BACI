"""Checks for the published benchmark plans/aggregator; no GPU, env or assets."""
import statistics
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from experiments.aggregate import MAIN_FIT_SETTINGS, aggregate, read_evaluation, validate_coverage
from experiments.run_suite import commands
from experiments.model_identity import critic_identity, validate_reused_critic
from experiments.task_registry import OGBENCH_VISUAL_GOALS, ogbench_goal_ids


def records():
    return [dict(benchmark="ogbench", backbone="gfp", task=f"goal{g}", category="antmaze-large-navigate",
                 training_seed=s, evaluation_seed=s, fit_seed=s, episodes=100, score=s + g,
                 ogbench_success_pct=s + g, success_mean=(s + g) / 100,
                 checkpoint_id=f"weights-v1:{s:064x}", decision_critic_id=f"{100*s+g:064x}",
                 cohort="benchmark", mode="fitted", critic_repeat=0, t=1, p=.5,
                 radius=.15, margin=.10, distance_weight=.25, fit_origin="fresh",
                 fit_settings=dict(MAIN_FIT_SETTINGS))
            for s in range(10) for g in range(5)]


class PaperProtocolTest(unittest.TestCase):
    def test_ogbench_plan(self):
        with self.assertRaises(ValueError):
            list(commands("ogbench", "gfp", "cfg", "out", ["unknown-goal"]))
        for backbone,count in (("gfp",1000),("fac",500)):
            plan=list(commands("ogbench",backbone,"cfg","out",state_only=True))
            self.assertEqual(len(plan),count)
            self.assertIn("experiments.run_experiment",plan[0])
            self.assertIn("100",plan[0])
            self.assertTrue(any(x.endswith("/seed9.json") for x in plan[-1]))
            self.assertTrue(all("visual-manipulation" not in cmd for cmd in plan))
            full=list(commands("ogbench",backbone,"cfg","out"))
            self.assertEqual({c[c.index("--expected-task")+1] for c in full if "visual-manipulation" in c}, set(OGBENCH_VISUAL_GOALS))
            self.assertEqual(len(full),count+50)

    def test_canonical_environment_ids(self):
        self.assertEqual(ogbench_goal_ids("humanoid-large-navigate")[0], "humanoidmaze-large-navigate-singletask-task1-v0")
        self.assertEqual(ogbench_goal_ids("antsoccer-stitch")[-1], "antsoccer-arena-stitch-singletask-task5-v0")

    def test_coverage_and_planner_agree_for_visual(self):
        plan = list(commands("ogbench", "fac", "cfg", "out"))
        rows = [dict(task=c[c.index("--expected-task")+1], category=c[c.index("--category")+1],
                     training_seed=int(c[c.index("--seed")+1]), benchmark="ogbench", backbone="fac")
                for c in plan]
        validate_coverage(rows, "ogbench", "fac")
        with self.assertRaises(ValueError):
            validate_coverage(rows[:-1], "ogbench", "fac")

    def test_d4rl_plan(self):
        for backbone,count in (("gfp",180),("fac",230)):
            plan=list(commands("d4rl",backbone,"cfg","out"))
            self.assertEqual(len(plan),count)
            for cmd in plan:
                t=cmd[cmd.index("--expected-task")+1]
                self.assertEqual(cmd[cmd.index("--eval-episodes")+1],"50" if t.startswith("antmaze-") else "10")

    def test_seed_sd_after_goal_average(self):
        row=aggregate(records())[0]
        self.assertEqual(row["n_training_seeds"],10)
        self.assertEqual(row["mean"],6.5)
        self.assertEqual(row["sample_std"],statistics.stdev(range(2,12)))

    def test_main_table_rejects_contradictory_scores(self):
        for change in ({"score": 80}, {"ogbench_success_pct": 80}, {"success_mean": .8},
                       {"score": .5, "ogbench_success_pct": .5, "success_mean": .005},
                       {"score": True}, {"ogbench_success_pct": float("nan")}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rows = records()
                rows[0].update(change)
                aggregate(rows)
        rows = records()
        rows[0].pop("ogbench_success_pct")
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_main_table_checks_optional_episode_outcomes(self):
        outcomes = [{"episode": i, "reset_seed": i, "success": 0., "return": -2.}
                    for i in range(100)]
        rows = records()
        rows[0].update(episode_outcomes=outcomes, return_mean=-2., return_std_episode=0.)
        self.assertEqual(aggregate(rows)[0]["mean"], 6.5)
        outcomes[0]["success"] = 1.
        with self.assertRaisesRegex(ValueError, "OGBench episode success rate"):
            aggregate(rows)
        outcomes[0]["success"] = 0.
        rows[0]["return_mean"] = -1.
        with self.assertRaisesRegex(ValueError, "return_mean"):
            aggregate(rows)

    def test_main_d4rl_accepts_signed_scores_and_rejects_conflicting_alias(self):
        rows = [dict(row, benchmark="d4rl", task="hopper-medium-v2", episodes=10,
                     score=-4., d4rl_normalized_return=-4.)
                for row in records()[::5]]
        self.assertEqual(aggregate(rows)[0]["mean"], -4.)
        rows[0]["d4rl_normalized_return"] = 4.
        with self.assertRaisesRegex(ValueError, "d4rl_normalized_return"):
            aggregate(rows)

    def test_duplicate_or_mixed_cohort(self):
        rows=records()
        with self.assertRaises(ValueError):
            aggregate(rows+[dict(rows[0])])
        with self.assertRaises(ValueError):
            aggregate([dict(rows[0],cohort="matched"),*rows[1:]])
        with self.assertRaises(ValueError):
            aggregate([dict(rows[0],checkpoint_id=f"weights-v1:{1:064x}"),*rows[1:]])

    def test_default_fit_settings_match_release_plan(self):
        plan = json.loads((Path(__file__).resolve().parents[1] / "configs/baci_main.json").read_text())
        self.assertEqual(MAIN_FIT_SETTINGS, {key: plan[key] for key in MAIN_FIT_SETTINGS})

    def test_main_table_rejects_relabelled_ablations(self):
        changes = ({"mode": "actor"}, {"critic_repeat": 2}, {"critic_repeat": False},
                   {"radius": 1.}, {"margin": 0.}, {"distance_weight": 0.},
                   {"t": 0.}, {"p": 1.}, {"fit_origin": "unknown"}, {"fit_seed": 12}, {"evaluation_seed": 12},
                   {"decision_critic_id": "path/to/model"},
                   {"fit_settings": {**MAIN_FIT_SETTINGS, "critic_updates": 1000}},
                   {"fit_settings": {**MAIN_FIT_SETTINGS, "radius": 1.}})
        for change in changes:
            for debug in (False, True):
                with self.subTest(change=change, debug=debug), self.assertRaises(ValueError):
                    rows = records()
                    aggregate([dict(rows[0], **change), *rows[1:]], allow_incomplete=debug)
        for key in ("mode", "critic_repeat", "radius", "fit_settings", "fit_origin"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                rows = records()
                rows[0].pop(key)
                aggregate(rows)

    def test_legacy_main_fit_is_checked_without_rerunning(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = records()
            row = dict(rows[0], evaluation_seed=0)
            row.pop("fit_origin")
            row.pop("fit_settings")
            row.pop("fit_seed")
            saved = b"synthetic fitted critic"
            row["decision_critic_id"] = critic_identity(saved)
            fit = {k: row[k] for k in ("backbone", "task", "training_seed", "checkpoint_id",
                                        "critic_repeat", "decision_critic_id")}
            fit.update(fit_seed=0, fit_settings=MAIN_FIT_SETTINGS)
            path = root / "evaluation.json"
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                aggregate([read_evaluation(path), *rows[1:]])
            (root / "critic_fit.json").write_text(json.dumps(fit))
            (root / "decision_critic.msgpack").write_bytes(saved)
            self.assertEqual(aggregate([read_evaluation(path), *rows[1:]])[0]["mean"], 6.5)
            (root / "decision_critic.msgpack").write_bytes(b"different fitted critic")
            with self.assertRaisesRegex(ValueError, "does not match"):
                read_evaluation(path)

    def test_reuse_checks_original_seed_settings_checkpoint_and_saved_bytes(self):
        payload = b"synthetic decision critic"
        expected = dict(backbone="gfp", task="goal0", training_seed=0,
                        checkpoint_id=f"weights-v1:{0:064x}", critic_repeat=0,
                        fit_seed=0, fit_settings=dict(MAIN_FIT_SETTINGS))
        receipt = dict(expected, decision_critic_id=critic_identity(payload))
        self.assertEqual(validate_reused_critic(expected, receipt, payload), receipt["decision_critic_id"])
        for update in ({"critic_repeat": 2}, {"fit_seed": 2},
                       {"fit_settings": dict(MAIN_FIT_SETTINGS, radius=1.)},
                       {"checkpoint_id": f"weights-v1:{1:064x}"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_reused_critic(expected, dict(receipt, **update), payload)
        with self.assertRaises(ValueError):
            validate_reused_critic(expected, receipt, b"wrong payload")

    def test_re_evaluation_counts_as_same_seed_and_jsonl_matches_directory(self):
        rows = records()
        payloads = [f"synthetic critic {i}".encode() for i in range(len(rows))]
        for row, payload in zip(rows, payloads):
            row["decision_critic_id"] = critic_identity(payload)
        replaced = [dict(rows[0], fit_origin="reused"), *rows[1:]]
        self.assertEqual(aggregate(rows), aggregate(replaced))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            aggregate([*rows, replaced[0]])
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            js = p / "runs.jsonl"
            js.write_text("".join(json.dumps(row) + "\n" for row in replaced))
            for i, row in enumerate(replaced):
                d = p / "tree" / str(i)
                d.mkdir(parents=True)
                (d / "evaluation.json").write_text(json.dumps(row))
                (d / "decision_critic.msgpack").write_bytes(payloads[i])
                keys = ("backbone", "task", "training_seed", "checkpoint_id", "critic_repeat",
                        "fit_seed", "fit_settings", "decision_critic_id")
                (d / "critic_fit.json").write_text(json.dumps({key: row[key] for key in keys}))
            got = []
            for source in (p / "tree", js):
                output = p / "summary.json"
                subprocess.run([sys.executable, "-m", "experiments.aggregate", "--benchmark", "ogbench",
                                "--backbone", "gfp", "--input", str(source), "--output", str(output),
                                "--allow-incomplete"], check=True)
                got.append(json.loads(output.read_text()))
            self.assertEqual(got[0].pop("fit_evidence"), "verified_artifacts")
            self.assertEqual(got[1].pop("fit_evidence"), "records_only")
            self.assertEqual(*got)
            (p / "tree" / "0" / "decision_critic.msgpack").unlink()
            with self.assertRaisesRegex(ValueError, "cannot verify fitted critic artifacts"):
                read_evaluation(p / "tree" / "0" / "evaluation.json")

    def test_missing_seed_or_goal(self):
        rows=records()
        with self.assertRaises(ValueError):
            aggregate(rows[:-5])
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])


if __name__ == "__main__":
    unittest.main()
