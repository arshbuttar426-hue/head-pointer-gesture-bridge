import unittest

from smart_click.physics import Floater, reset_shapes, step_physics


class PhysicsTests(unittest.TestCase):
    def test_held_object_moves_toward_goal(self):
        item = Floater((0.0, 0.0, -0.2), 0.03, held=True, goal=(0.1, 0.0, -0.2))
        step_physics([item], 0.016, 0.3, 0.17, 0.5)
        self.assertGreater(item.position[0], 0.0)
        self.assertLess(item.position[0], 0.1)

    def test_wall_bounce(self):
        item = Floater((0.29, 0.0, -0.2), 0.02, velocity=(1.0, 0.0, 0.0))
        step_physics([item], 0.016, 0.3, 0.17, 0.5)
        self.assertLessEqual(item.position[0], 0.28)
        self.assertLess(item.velocity[0], 0.0)

    def test_collision_separates_shapes(self):
        first = Floater((0.0, 0.0, -0.2), 0.05)
        second = Floater((0.04, 0.0, -0.2), 0.05)
        step_physics([first, second], 0.016, 0.3, 0.17, 0.5)
        distance = abs(second.position[0] - first.position[0])
        self.assertGreaterEqual(distance, 0.099)

    def test_reset_clears_grab(self):
        item = Floater((0.0, 0.0, -0.2), 0.03, held=True, goal=(0.1, 0.0, -0.2))
        reset_shapes([item])
        self.assertFalse(item.held)
        self.assertIsNone(item.goal)


if __name__ == "__main__":
    unittest.main()
