"""Checks for the published benchmark plans/aggregator; no GPU, env or assets."""
import statistics
import unittest
from experiments.aggregate import aggregate, validate_coverage
from experiments.run_suite import commands
from experiments.task_registry import OGBENCH_VISUAL_GOALS, ogbench_goal_ids


def records():
    return [dict(benchmark="ogbench", backbone="gfp", task=f"goal{g}", category="antmaze-large-navigate",
                 training_seed=s, episodes=100, score=s + g, checkpoint_id=f"weights-v1:{s:064x}",
                 cohort="benchmark", t=1, p=.5)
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

    def test_duplicate_or_mixed_cohort(self):
        rows=records()
        with self.assertRaises(ValueError):
            aggregate(rows+[dict(rows[0])])
        with self.assertRaises(ValueError):
            aggregate([dict(rows[0],cohort="matched"),*rows[1:]])
        with self.assertRaises(ValueError):
            aggregate([dict(rows[0],checkpoint_id=f"weights-v1:{1:064x}"),*rows[1:]])

    def test_missing_seed_or_goal(self):
        rows=records()
        with self.assertRaises(ValueError):
            aggregate(rows[:-5])
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])


if __name__ == "__main__":
    unittest.main()
