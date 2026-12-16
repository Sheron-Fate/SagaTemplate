from dataclasses import replace
import unittest

from saga_sim.config import Config
from saga_sim.domain import Status
from saga_sim.randomness import ScriptedRandomness
from saga_sim.simulation import Simulation


def model(mode, script=None, **changes):
    cfg = replace(Config(), isolation=mode, inventory_keys=1, horizon=3,
                  warmup=0, broker_mean=0, **changes)
    return Simulation(cfg, randomness=ScriptedRandomness(cfg, script), trace=True)


class IsolationTests(unittest.TestCase):
    def test_overlap_loses_updates_only_without_lock(self):
        for mode in ('none', 'semantic'):
            with self.subTest(mode=mode):
                m = model(mode, {(1, 'T3', 1): (.03, False),
                                 (2, 'T4', 1): (.1, True)})
                r = m.run([0, 0])
                self.assertEqual(r['counts']['COMPLETED'], 1)
                self.assertEqual(r['counts']['COMPENSATED'], 1)
                self.assertEqual(r['inventory']['expected_reservations'], 0)
                if mode == 'none':
                    self.assertGreater(r['inventory']['stale_writes'], 0)
                    self.assertGreater(r['inventory']['inconsistent_writes'], 0)
                else:
                    self.assertEqual(r['inventory']['stale_writes'], 0)
                    self.assertEqual(r['inventory']['absolute_reservation_error'], 0)
                    self.assertGreater(r['inventory']['mean_lock_wait_s'], 0)
                    self.assertEqual(r['inventory']['held_locks'], 0)

    def test_failed_reservation_releases_lock(self):
        m = model('semantic', {(1, 'T2', 1): (.01, False)})
        r = m.run([0, 0])
        self.assertEqual(r['counts']['COMPENSATED'], 1)
        self.assertEqual(r['counts']['COMPLETED'], 1)
        self.assertEqual(r['inventory']['held_locks'], 0)

    def test_failed_compensation_quarantines_key(self):
        script = {(1, 'T3', 1): (.01, False), (1, 'C2', 1): (.01, False)}
        m = model('semantic', script, retries=0)
        r = m.run([0, 0])
        self.assertEqual(m.sagas[0].status, Status.FAILED)
        self.assertEqual(r['counts']['ACTIVE'], 1)
        self.assertEqual(r['inventory']['retained_failed_locks'], 1)
        self.assertEqual(r['inventory']['waiting_at_horizon'], 1)
        self.assertEqual(r['inventory']['absolute_reservation_error'], 0)
        self.assertGreater(r['inventory']['mean_lock_wait_s'], 1)

    def test_successful_compensation_clears_reservation_and_lock(self):
        m = model('semantic', {(1, 'T3', 1): (.01, False)})
        r = m.run([0, 0])
        self.assertEqual(r['counts']['COMPENSATED'], 1)
        self.assertEqual(r['counts']['COMPLETED'], 1)
        self.assertEqual(r['inventory']['recorded_reservations'], 0)
        self.assertEqual(r['inventory']['dirty_reads'], 0)
        self.assertEqual(r['inventory']['held_locks'], 0)

    def test_different_keys_run_concurrently(self):
        m = model('semantic')
        m.inventory.records.append(type(m.inventory.records[0])())
        import simpy
        m.inventory.locks.append(simpy.Resource(m.env, capacity=1))
        first, second = m.submit(), m.submit()
        first.inventory_key, second.inventory_key = 0, 1
        m.env.run(until=1)
        self.assertAlmostEqual(first.end, second.end)
        self.assertEqual(first.lock_wait_s + second.lock_wait_s, 0)

    def test_dirty_read_detected_without_lock(self):
        m = model('none', {(1, 'T3', 1): (.2, False)})
        r = m.run([0, .025])
        self.assertGreater(r['inventory']['dirty_reads'], 0)

    def test_duplicate_shared_commit_has_no_second_effect(self):
        m = model('semantic')
        m.run([0])
        s = m.sagas[0]
        version = m.inventory.records[0].version
        m.inventory.commit(s, 'T2', (0, 0))
        self.assertEqual(m.inventory.records[0].version, version)

    def test_invalid_isolation_parameters(self):
        for kwargs in ({'isolation': 'bad'}, {'inventory_keys': 0}, {'inventory_keys': True}):
            with self.assertRaises(ValueError):
                Config(**kwargs)


if __name__ == '__main__':
    unittest.main()
