import unittest

from experiments.continuation import continuation_gaps


class ContinuationTest(unittest.TestCase):
    def test_restores_for_every_branch_and_detects_flip(self):
        keys = []

        class Env:
            def __init__(self, seed):
                self.seed = seed
                self.first = None

            def step(self, action):
                if self.first is None:
                    self.first = action
                    return action, self.seed, False, False, {}
                return self.first, (2 * action - 1) * self.first, False, True, {}

            def close(self):
                pass

        def restore(seed):
            keys.append(seed)
            return Env(seed), None

        got = continuation_gaps(restore, 0, 1, lambda *_: 0, lambda *_: 1,
                                range(16), discount=.5)
        self.assertEqual((got["actor_gap"], got["selector_gap"]), (-.5, .5))
        self.assertTrue(got["negative_to_positive"])
        self.assertEqual(len(keys), 64)
