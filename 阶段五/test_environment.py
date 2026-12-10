"""真实规则测试：方向、四边界、非法输入和状态修改。"""
import unittest

from environment import Action, GridWorld


class EnvironmentTests(unittest.TestCase):
    def test_five_actions_from_center(self):
        env = GridWorld()
        expected = {Action.STAY: (2, 3), Action.UP: (2, 4), Action.DOWN: (2, 2),
                    Action.LEFT: (1, 3), Action.RIGHT: (3, 3)}
        for action, target in expected.items():
            with self.subTest(action=action):
                self.assertEqual(env.transition((2, 3), action), target)

    def test_four_boundaries_on_rectangular_grid(self):
        env = GridWorld(5, 3)
        for state, action in [((0, 1), Action.LEFT), ((4, 1), Action.RIGHT),
                              ((2, 0), Action.DOWN), ((2, 2), Action.UP)]:
            with self.subTest(state=state, action=action):
                self.assertEqual(env.transition(state, action), state)

    def test_transition_is_pure_but_step_updates_position(self):
        env = GridWorld()
        env.reset((2, 3))
        old_state = env.position
        self.assertEqual(env.transition(old_state, Action.RIGHT), (3, 3))
        self.assertEqual(env.position, old_state)
        self.assertEqual(env.step(Action.RIGHT), (3, 3))
        self.assertEqual(old_state, (2, 3))

    def test_invalid_arguments(self):
        for size in (0, 1, 2.5, True):
            with self.assertRaises(ValueError):
                GridWorld(width=size)
        env = GridWorld()
        for action in (-1, 5, 1.5, True):
            with self.assertRaises(ValueError):
                env.step(action)
        for state in ((7, 0), (0, -1), (0.5, 1), (0,)):
            with self.assertRaises(ValueError):
                env.reset(state)


if __name__ == "__main__":
    unittest.main()
