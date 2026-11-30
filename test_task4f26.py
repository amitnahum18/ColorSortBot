"""Unit checks for the non-physical 4F.26 feeder/ownership infrastructure."""
import unittest

from task4f26 import (BallStatus, ContinuousFeeder, ContinuousTaskManager,
                      FeederConfig)


class FeederTests(unittest.TestCase):
    def test_seeded_schedule_and_spacing_guard(self):
        cfg = FeederConfig(count=4, interval_s=10, conveyor_speed_m_s=.02,
                           seed=17, max_on_belt=2, arrival_jitter_s=.2)
        a, b = ContinuousFeeder(cfg), ContinuousFeeder(cfg)
        self.assertEqual(a.tickets, b.tickets)
        self.assertEqual(len({x.ball_id for x in a.tickets}), 4)
        self.assertTrue(all(y.arrival_time_s-x.arrival_time_s >= 9.8
                            for x, y in zip(a.tickets, a.tickets[1:])))
        with self.assertRaises(ValueError):
            FeederConfig(count=2, interval_s=1, conveyor_speed_m_s=.02)

    def test_capacity_backpressure_retains_due_ticket(self):
        feeder = ContinuousFeeder(FeederConfig(count=3, interval_s=5,
                                               conveyor_speed_m_s=.02,
                                               seed=1, max_on_belt=1))
        self.assertEqual(len(feeder.emit_due(0, live_ball_count=0)), 1)
        self.assertEqual(feeder.emit_due(5, live_ball_count=1), [])
        self.assertEqual(len(feeder.pending), 1)
        emitted = feeder.emit_due(5.1, live_ball_count=0)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0].sequence, 1)


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.feeder = ContinuousFeeder(FeederConfig(count=2, interval_s=5,
                                                    conveyor_speed_m_s=.02, seed=2))
        self.manager = ContinuousTaskManager(["arm_a", "arm_b", "arm_c"])
        for ticket in self.feeder.tickets:
            self.manager.register(ticket)

    def test_exclusive_ownership_reassign_and_complete(self):
        a, b = self.feeder.tickets
        self.assertTrue(self.manager.assign(a.ball_id, "arm_a", 0, estimated_finish_s=8))
        self.assertFalse(self.manager.assign(b.ball_id, "arm_a", 0))
        self.manager.release_for_reassignment(a.ball_id, 1, "outside_workspace")
        self.assertTrue(self.manager.assign(a.ball_id, "arm_b", 1, estimated_finish_s=7))
        self.manager.complete(a.ball_id, 6)
        self.assertEqual(self.manager.balls[a.ball_id].status, BallStatus.SORTED)
        self.assertIsNone(self.manager.arms["arm_b"].ball_id)
        with self.assertRaises(ValueError):
            self.manager.complete(a.ball_id, 7)

    def test_missed_ticket_releases_owner(self):
        t = self.feeder.tickets[0]
        self.manager.assign(t.ball_id, "arm_c", 0)
        self.manager.mark_missed(t.ball_id, 4, "window_expired")
        self.assertEqual(self.manager.balls[t.ball_id].status, BallStatus.MISSED)
        self.assertTrue(self.manager.arms["arm_c"].available)
        self.assertIsNone(self.manager.arms["arm_c"].ball_id)

    def test_five_sequential_tickets_reuse_arm_without_reset(self):
        feeder = ContinuousFeeder(FeederConfig(count=5, interval_s=8,
                                               conveyor_speed_m_s=.02,
                                               seed=91, max_on_belt=1))
        manager = ContinuousTaskManager(["arm_a", "arm_b"])
        # Model the continuous task ledger: each prior ball reaches an
        # authenticated terminal state before the next ticket is assigned.
        for ticket in feeder.tickets:
            manager.register(ticket)
            self.assertTrue(manager.assign(ticket.ball_id, "arm_a", ticket.arrival_time_s))
            manager.complete(ticket.ball_id, ticket.arrival_time_s + 6.0)
            self.assertTrue(manager.arms["arm_a"].available)
            self.assertIsNone(manager.arms["arm_a"].ball_id)
        self.assertEqual(len(manager.balls), 5)
        self.assertTrue(all(b.status == BallStatus.SORTED for b in manager.balls.values()))
        self.assertEqual(len({b.ball_id for b in manager.balls.values()}), 5)


if __name__ == "__main__":
    unittest.main()
