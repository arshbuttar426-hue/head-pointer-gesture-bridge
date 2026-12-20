import unittest

from smart_click.side_reach import ReachLock, SideReach


class SideReachTests(unittest.TestCase):
    def _continuous(self, reach: SideReach):
        reach.accept(0.50, 0.50, 0.6, "open", 0.0, 1.0)
        return reach.accept(0.47, 0.50, 0.6, "open", 40.0, 1.0)

    def test_continuous_sample_integrates_motion(self):
        reach = SideReach(side=1.0)
        sample = self._continuous(reach)
        self.assertIsNotNone(sample)
        self.assertGreater(sample.frames, 1)
        self.assertLess(sample.z, 0.0)

    def test_discontinuity_resets_sequence(self):
        reach = SideReach()
        self._continuous(reach)
        sample = reach.accept(0.9, 0.9, 0.6, "open", 1000.0, 1.0)
        self.assertEqual(sample.frames, 1)
        self.assertEqual(sample.z, 0.0)

    def test_match_requires_single_fresh_front_hand(self):
        reach = SideReach()
        self._continuous(reach)
        self._continuous(reach)
        front = {"a": {"id_uv": (0.5, 0.5), "seen": 60, "cue": "open"}}
        self.assertEqual(reach.match(60, front), "a")
        front["b"] = {"id_uv": (0.5, 0.5), "seen": 60, "cue": "open"}
        self.assertIsNone(reach.match(60, front))

    def test_blended_depth_eases_toward_target(self):
        reach = SideReach()
        sample = self._continuous(reach)
        lock, state = reach.blended_depth(None, sample, 100.0, -0.2)
        self.assertAlmostEqual(lock, -0.2)
        self.assertEqual(state.seq, sample.seq)

    def test_grip_grace(self):
        reach = SideReach()
        self.assertEqual(reach.grip_grace(False), 380.0)
        self.assertEqual(reach.grip_grace(True), 535.0)
        self.assertEqual(reach.grip_grace(True, linked_closed=True), 760.0)

    def test_cover_y_and_throw_velocity(self):
        reach = SideReach()
        sample = self._continuous(reach)
        goal = reach.cover_y(sample, ReachLock(sample.seq, 0, 0, 0, 0, 0), 0.0, 0.5, 0.0, 0.17, 0.03, 0.016)
        self.assertLess(abs(goal), 0.1)
        velocity = reach.throw_velocity(
            sample,
            ReachLock(sample.seq, 0, 0, 0, 0, 0, closed=True),
            200.0,
            (0.0, 0.0, 0.3),
        )
        self.assertIsNotNone(velocity)


if __name__ == "__main__":
    unittest.main()
