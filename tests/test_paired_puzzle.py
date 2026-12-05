import copy
import unittest

from experiments.paired_puzzle import summarize


def make_pairs():
    paired = []
    for goal in range(1, 6):
        base = dict(task=f"puzzle-4x4-play-singletask-task{goal}-v0", backbone="gfp",
                    checkpoint_id=f"weights-v1:{goal:064x}", training_seed=0, evaluation_seed=2,
                    critic_repeat=0, radius=.15, margin=.1, distance_weight=.25,
                    episodes=25, p=1, mode="fitted", benchmark="ogbench", cohort="matched")
        fqe = dict(base, t=0, episode_outcomes=[
            dict(episode=i, reset_seed=200000 + i, success=int(i == 0)) for i in range(25)])
        baci = dict(base, t=1, episode_outcomes=[
            dict(episode=i, reset_seed=200000 + i, success=int(i in (1, 2))) for i in reversed(range(25))])
        paired.append((fqe, baci))
    return paired


class PairedPuzzleTest(unittest.TestCase):
    def test_pairing_counts_and_interval_are_reproducible(self):
        data = make_pairs()
        s = summarize(data, resamples=100, seed=7)
        self.assertEqual(s, summarize(data, resamples=100, seed=7))
        self.assertEqual((s["episode_pairs"], s["fqe_success_pct"], s["baci_success_pct"]), (125, 4, 8))
        self.assertEqual((s["only_baci"], s["only_fqe"], s["delta_pp"]), (10, 5, 4))

    def test_equal_outcomes_have_exact_zero_interval(self):
        data = make_pairs()
        for fqe, baci in data:
            baci["episode_outcomes"] = copy.deepcopy(fqe["episode_outcomes"])
        self.assertEqual(summarize(data, resamples=20)["paired_ci95_pp"], [0, 0])

    def test_rejects_wrong_role_checkpoint_or_reset(self):
        for field, wrong in (("t", 0), ("checkpoint_id", "other"), ("p", .5), ("radius", .2)):
            data = make_pairs()
            data[0][1][field] = wrong
            with self.assertRaises(ValueError):
                summarize(data, resamples=10)
        data = make_pairs()
        data[0][0]["checkpoint_id"] = data[0][1]["checkpoint_id"] = "old-path-id"
        with self.assertRaisesRegex(ValueError, "content-based"):
            summarize(data, resamples=10)
        data = make_pairs()
        data[0][1]["episode_outcomes"][0]["reset_seed"] += 1
        with self.assertRaises(ValueError):
            summarize(data, resamples=10)

    def test_rejects_repeated_goal(self):
        data = make_pairs()
        data[1] = data[0]
        with self.assertRaises(ValueError):
            summarize(data, resamples=10)
