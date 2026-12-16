from dataclasses import replace
import math
import unittest

from saga_sim.config import Config
from saga_sim.domain import Saga, Status
from saga_sim.metrics import analytic_probabilities
from saga_sim.randomness import Randomness, ScriptedRandomness
from saga_sim.simulation import Simulation


def deterministic(script=None, **changes):
    cfg = replace(Config(), horizon=5, warmup=0, broker_mean=0, **changes)
    return Simulation(cfg, randomness=ScriptedRandomness(cfg, script), trace=True)


def operations(model, event="service_started", saga_id=1):
    return [(e["operation"], e["attempt"]) for e in model.events
            if e["event"] == event and e["saga_id"] == saga_id]


class TransitionTests(unittest.TestCase):
    def test_success_has_business_effects(self):
        model = deterministic()
        result = model.run([0])
        saga = model.sagas[0]
        self.assertEqual(saga.status, Status.COMPLETED)
        self.assertTrue(saga.created and saga.reserved and saga.paid and saga.delivery)
        self.assertFalse(saga.cancelled)
        self.assertEqual(result["counts"]["COMPLETED"], 1)
        self.assertAlmostEqual(result["lifetime"]["mean_s"], .04)

    def test_each_failure_compensates_only_previous_steps(self):
        for failed, expected in ((1, []), (2, [("C1", 1)]),
                                 (3, [("C2", 1), ("C1", 1)])):
            with self.subTest(failed=failed):
                model = deterministic({(1, f"T{failed}", 1): (.01, False)})
                model.run([0])
                saga = model.sagas[0]
                self.assertEqual(saga.status, Status.COMPENSATED)
                self.assertEqual([op for op in operations(model) if op[0].startswith("C")], expected)
                self.assertFalse(saga.reserved or saga.paid or saga.delivery)
                self.assertEqual(saga.cancelled, failed > 1)

    def test_delivery_retries_without_compensation(self):
        model = deterministic({(1, "T4", 1): (.01, False), (1, "T4", 2): (.01, False)})
        model.run([0])
        self.assertEqual(model.sagas[0].status, Status.COMPLETED)
        self.assertEqual(model.sagas[0].delivery_retries, 2)
        self.assertFalse(any(op.startswith("C") for op, _ in operations(model)))
        starts = [e["time_s"] for e in model.events
                  if e["event"] == "service_started" and e["operation"] == "T4"]
        self.assertAlmostEqual(starts[1] - starts[0], .21)

    def test_compensation_retry_count_resets_per_operation(self):
        script = {(1, "T3", 1): (.01, False)}
        for op in ("C2", "C1"):
            for attempt in (1, 2):
                script[1, op, attempt] = (.01, False)
        model = deterministic(script)
        model.run([0])
        self.assertEqual(model.sagas[0].status, Status.COMPENSATED)
        self.assertEqual(model.sagas[0].compensation_retries, 4)
        self.assertEqual([x for x in operations(model) if x[0].startswith("C")],
                         [("C2", 1), ("C2", 2), ("C2", 3), ("C1", 1), ("C1", 2), ("C1", 3)])

    def test_exhaustion_preserves_residual_effects(self):
        script = {(1, "T3", 1): (.01, False)}
        script.update({(1, "C2", n): (.01, False) for n in (1, 2, 3)})
        model = deterministic(script)
        result = model.run([0])
        self.assertEqual(model.sagas[0].status, Status.FAILED)
        self.assertTrue(model.sagas[0].reserved)
        self.assertNotIn(("C1", 1), operations(model))
        self.assertEqual(result["residuals"]["FAILED"]["reservations"], 1)
        self.assertEqual(result["recovery"]["n"], 0)

    def test_zero_retries_means_one_attempt(self):
        model = deterministic({(1, "T2", 1): (.01, False), (1, "C1", 1): (.01, False)}, retries=0)
        model.run([0])
        self.assertEqual(model.sagas[0].status, Status.FAILED)
        self.assertEqual([x for x in operations(model) if x[0].startswith("C")], [("C1", 1)])

    def test_timeout_releases_channel_without_late_effect(self):
        model = deterministic({(1, "T3", 1): (2, True)}, timeout=.1)
        result = model.run([0])
        self.assertEqual(model.sagas[0].status, Status.COMPENSATED)
        self.assertFalse(model.sagas[0].paid)
        payment = result["services"]["Payment"]
        self.assertEqual(payment["timeouts_finished"], 1)
        self.assertAlmostEqual(payment["utilization"], .1 / (8 * 5))

    def test_timeout_on_compensation_consumes_attempt(self):
        model = deterministic({(1, "T2", 1): (.01, False), (1, "C1", 1): (2, True)}, timeout=.1)
        model.run([0])
        self.assertEqual(model.sagas[0].status, Status.COMPENSATED)
        self.assertEqual(model.sagas[0].compensation_retries, 1)

    def test_idempotence_after_success_and_concurrent_duplicates(self):
        cfg = replace(Config(), broker_mean=0)
        model = Simulation(cfg, randomness=ScriptedRandomness(cfg))
        saga = Saga(1, 0)
        for op in ("T1", "T2", "T3", "T4", "C2", "C1"):
            service = model.services[int(op[1]) - 1]
            calls = [model.env.process(service.execute(saga, op, 1)) for _ in range(2)]
            model.env.run()
            self.assertTrue(all(call.value for call in calls))
            self.assertFalse(saga.apply(op, model.env.now))
        self.assertEqual(saga.applied, {"T1", "T2", "T3", "T4", "C1", "C2"})
        self.assertFalse(saga.reserved)
        self.assertTrue(saga.cancelled)

    def test_recovery_and_full_window_are_distinct(self):
        model = deterministic({(1, "T3", 1): (.01, False)})
        result = model.run([0])
        self.assertAlmostEqual(result["recovery"]["mean_s"], .02)
        self.assertAlmostEqual(result["inconsistency"]["mean_s"], .04)
        model = deterministic({(1, "T1", 1): (.01, False)})
        result = model.run([0])
        self.assertEqual(result["recovery"]["mean_s"], 0)


class ResourceAndMeasurementTests(unittest.TestCase):
    def test_compensation_shares_fifo_with_forward_operations(self):
        cfg = replace(Config(), horizon=2, warmup=0, broker_mean=0, channels=(1, 1, 1, 1))
        model = Simulation(cfg, randomness=ScriptedRandomness(
            cfg, {(1, "T2", 1): (.1, False)}, default_duration=.1), trace=True)
        result = model.run([0, .05, .06])
        order = [(e["saga_id"], e["operation"]) for e in model.events
                 if e["event"] == "service_started" and e["operation"] in ("T1", "C1")]
        self.assertEqual(order[:4], [(1, "T1"), (2, "T1"), (3, "T1"), (1, "C1")])
        for metrics in result["services"].values():
            self.assertLessEqual(metrics["max_busy"], 1)
            self.assertTrue(0 <= metrics["utilization"] <= 1)

    def test_exact_window_integrals_and_censoring(self):
        cfg = replace(Config(), horizon=3, warmup=.5, broker_mean=0, timeout=None,
                      channels=(1, 1, 1, 1))
        model = Simulation(cfg, randomness=ScriptedRandomness(cfg, default_duration=1))
        result = model.run([0, 0, .5])
        self.assertEqual(result["n"], 1)  # The two warmup sagas still consume resources.
        self.assertEqual(result["counts"]["ACTIVE"], 1)
        self.assertEqual(result["counts"]["FAILED"], 0)
        self.assertEqual(result["lifetime"]["n"], 0)
        self.assertAlmostEqual(result["services"]["Order"]["utilization"], 1)
        # Queue length is 2 on [.5, 1), then 1 on [1, 2): area = 2.
        self.assertAlmostEqual(result["services"]["Order"]["mean_queue"], 2 / 2.5)
        self.assertAlmostEqual(result["services"]["Inventory"]["utilization"], 2 / 2.5)
        self.assertAlmostEqual(result["services"]["Payment"]["utilization"], 1 / 2.5)
        self.assertEqual(result["services"]["Order"]["wait_sample_count"], 2)
        self.assertAlmostEqual(result["services"]["Order"]["mean_wait_s"], 1.25)

    def test_horizon_boundary_event_is_not_executed(self):
        cfg = replace(Config(), horizon=.04, warmup=0, broker_mean=0)
        model = Simulation(cfg, randomness=ScriptedRandomness(cfg))
        result = model.run([0])
        self.assertEqual(result["counts"]["ACTIVE"], 1)
        self.assertFalse(model.sagas[0].delivery)

    def test_drain_completes_cohort_and_keeps_horizon_resources(self):
        cfg = replace(Config(), horizon=.03, warmup=0, broker_mean=0)
        model = Simulation(cfg, randomness=ScriptedRandomness(cfg))
        result = model.run([0], drain=True, drain_limit=1)
        self.assertTrue(result["drain_complete"])
        self.assertEqual(result["counts"]["COMPLETED"], 1)
        self.assertEqual(result["horizon_counts"]["ACTIVE"], 1)
        self.assertEqual(result["services"]["Payment"]["busy_at_horizon"], 1)

    def test_drain_with_permanent_delivery_failure_is_bounded(self):
        cfg = replace(Config(), horizon=.05, warmup=0, broker_mean=0, failure_probs=(0, 0, 0, 1))
        model = Simulation(cfg, seed=1)
        result = model.run([0], drain=True, drain_limit=1)
        self.assertFalse(result["drain_complete"])
        self.assertEqual(result["counts"]["ACTIVE"], 1)

    def test_seed_reproducibility(self):
        cfg = replace(Config(), horizon=10, warmup=1)
        self.assertEqual(Simulation(cfg, seed=123).run(), Simulation(cfg, seed=123).run())
        self.assertNotEqual(Simulation(cfg, seed=123).run(), Simulation(cfg, seed=124).run())

    def test_arrival_stream_independent_of_failures(self):
        cfg = replace(Config(), horizon=5, warmup=0)
        a, b = Simulation(cfg, seed=1), Simulation(cfg.with_payment_failure(.9), seed=1)
        a.run()
        b.run()
        self.assertEqual([s.arrival for s in a.sagas], [s.arrival for s in b.sagas])

    def test_broker_delays_are_in_lifetime(self):
        cfg = replace(Config(), horizon=1, warmup=0)
        randomness = ScriptedRandomness(cfg)
        randomness.message_delay = lambda: .005
        model = Simulation(cfg, randomness=randomness)
        result = model.run([0])
        self.assertAlmostEqual(result["lifetime"]["mean_s"], .04 + 8 * .005)


class ConfigAndAnalyticTests(unittest.TestCase):
    def test_invalid_config(self):
        for changes in ({"arrival_rate": 0}, {"channels": (1, 1, 0, 1)}, {"warmup": 3600},
                        {"failure_probs": (0, 0, 2, 0)}, {"cv": -1}, {"timeout": 0},
                        {"retries": -1}, {"retries": 1.5}, {"horizon": math.inf}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(Config(), **changes)

    def test_analytic_formula(self):
        cfg = replace(Config(), timeout=None)
        p = analytic_probabilities(cfg)
        self.assertAlmostEqual(p["COMPLETED"], .912285)
        q = .05 ** 3
        expected = .99 * .03 * q + .99 * .97 * .05 * (1 - (1 - q) ** 2)
        self.assertAlmostEqual(p["FAILED"], expected)
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertGreater(analytic_probabilities(replace(cfg, retries=0))["FAILED"], p["FAILED"])

    def test_lognormal_parameterization(self):
        cfg = replace(Config(), timeout=None, failure_probs=(0, 0, 0, 0))
        rng = Randomness(cfg, 17)
        durations = [rng.attempt(1, "T3", i).duration for i in range(40000)]
        import statistics
        self.assertAlmostEqual(statistics.mean(durations), .120, delta=.001)
        self.assertAlmostEqual(statistics.stdev(durations) / statistics.mean(durations), .5, delta=.015)


if __name__ == "__main__":
    unittest.main()
