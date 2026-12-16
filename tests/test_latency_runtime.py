"""Exercise genuine latency aggregation with synthetic timestamps and metadata."""
from copy import deepcopy
from unittest import TestCase

from experiments.aggregate import MAIN_FIT_SETTINGS
from experiments.aggregate_latency import aggregate


class LatencyRuntimeTest(TestCase):
    def setUp(self):
        self.manifest = {k: [f"task{n}" for n in range(15)] for k in ("gfp", "fac")}
        self.rows = [dict(backbone=k, task=t, warmups=5, calls=100, p=.5,
                          fit_settings=dict(MAIN_FIT_SETTINGS), median_ms={"actor": 1, "flow": 2, "baci": 3},
                          backend="gpu", device_kind="NVIDIA A100",
                          jax_version="0.4.38", jaxlib_version="0.4.38")
                     for k, ids in self.manifest.items() for t in ids]

    def test_same_device_preserves_paper_statistics(self):
        out = aggregate(self.rows, self.manifest)
        self.assertEqual(out["device_kind"], "NVIDIA A100")
        self.assertEqual(out["groups"]["gfp"]["mean_per_task_median_baci_actor_ratio"], 3)

    def test_same_backend_different_model_is_rejected(self):
        rows = deepcopy(self.rows)
        rows[0]["device_kind"] = "NVIDIA H100"
        with self.assertRaisesRegex(ValueError, "mixed timing runtimes"):
            aggregate(rows, self.manifest)

    def test_runtime_mismatch_and_legacy_rows_are_rejected(self):
        for name in ("jax_version", "jaxlib_version"):
            with self.subTest(name=name):
                rows = deepcopy(self.rows)
                rows[0][name] = "0.5.0"
                with self.assertRaisesRegex(ValueError, "mixed timing runtimes"):
                    aggregate(rows, self.manifest)
        rows = deepcopy(self.rows)
        del rows[0]["device_kind"]
        with self.assertRaisesRegex(ValueError, "Missing timing runtime metadata"):
            aggregate(rows, self.manifest)
