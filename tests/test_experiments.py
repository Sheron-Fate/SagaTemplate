from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from saga_sim.config import Config
from saga_sim.experiments import (aggregate, confidence, run_suite, run_validation,
                                  scenario_grid, scenario_id)


class ExperimentTests(unittest.TestCase):
    def test_grid_covers_ranges_without_duplicate_configs(self):
        scenarios = scenario_grid("all")
        self.assertEqual(len({s["id"] for s in scenarios}), len(scenarios))
        for index, scenario in enumerate(scenarios):
            self.assertNotIn(scenario["config"], [s["config"] for s in scenarios[:index]])
        self.assertEqual(scenario_id(Config(arrival_rate=20)), scenario_id(Config(arrival_rate=20.0)))
        self.assertEqual(len([s for s in scenarios if "pilot" in s["groups"]]), 4)
        self.assertEqual(len([s for s in scenarios if "load" in s["groups"]]), 6)
        self.assertEqual(len([s for s in scenarios if "payment" in s["groups"]]), 5)
        self.assertEqual(len([s for s in scenarios if "retries" in s["groups"]]), 6)
        self.assertEqual(len([s for s in scenarios if "interaction" in s["groups"]]), 12)

    def test_student_interval_known_sample(self):
        ci = confidence([1, 2, 3, 4, 5])
        self.assertEqual(ci["mean"], 3)
        self.assertAlmostEqual(ci["ci95_high"] - 3, 1.96324316, places=6)
        self.assertAlmostEqual(3 - ci["ci95_low"], 1.96324316, places=6)

    def test_zero_failures_are_flagged_with_bound(self):
        records = [{"result": {"n": 1000, "counts": {"FAILED": 0},
                               "proportions": {"FAILED": 0}}} for _ in range(5)]
        result = aggregate(records)
        diagnostic = result["rare_failure_diagnostic"]
        self.assertFalse(diagnostic["enough_for_rough_relative_precision"])
        self.assertAlmostEqual(diagnostic["zero_event_upper95"], 1 - .05 ** (1 / 5000))
        self.assertEqual(result["proportions.FAILED"]["ci95_high"], 0)

    def test_parallel_execution_and_exact_resume(self):
        cfg = replace(Config(), horizon=3, warmup=.5)
        with tempfile.TemporaryDirectory() as directory:
            manifest, summary = run_suite(directory, "pilot", 2, 2, 91, cfg)
            self.assertEqual(len(summary), 4)
            paths = list((Path(directory) / "replicas").glob("*.json"))
            self.assertEqual(len(paths), 8)
            original = {p.name: p.read_bytes() for p in paths}
            again_manifest, again_summary = run_suite(directory, "pilot", 2, 1, 91, cfg)
            self.assertEqual(manifest, again_manifest)
            self.assertEqual(summary, again_summary)
            self.assertEqual(original, {p.name: p.read_bytes() for p in paths})
            with self.assertRaises(ValueError):
                run_suite(directory, "pilot", 2, 1, 92, cfg)

    def test_analytic_validation_is_saved_and_cohort_drained(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = run_validation(directory, replicas=3, orders=3000)
            self.assertTrue(payload["passed"])
            self.assertTrue(all(r["result"]["drain_complete"] for r in payload["replicas"]))
            saved = json.loads((Path(directory) / "validation.json").read_text())
            self.assertEqual(payload, saved)


if __name__ == "__main__":
    unittest.main()
