import argparse
import os
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import dino_env
from dino_env import (
    OBSERVATION_KEYS,
    OBSERVED_OBSTACLES,
    DinoEnv,
    obstacles_ahead,
    rule_based_policy,
    state_to_observation,
)
from main import ACTIONS, DUCK, JUMP, RUN, SCREEN_HEIGHT, Obstacle, parse_actions, run_headless

ONE_HOT = len(Obstacle.KINDS)


def run_until_two_obstacles(env):
    """Step until two obstacles are in front of the dino."""
    _, info = env.reset()
    while len(obstacles_ahead(info["state"])) < 2:
        _, _, terminated, _, info = env.step(RUN)
        assert not terminated
    return info["state"]


class DinoEnvTests(unittest.TestCase):
    def test_reset_returns_fixed_size_observation(self):
        env = DinoEnv(seed=1)
        observation, info = env.reset()
        self.assertEqual(len(observation), len(OBSERVATION_KEYS))
        self.assertEqual(len(observation), env.observation_size)
        self.assertEqual(info["steps"], 0)
        self.assertTrue(all(isinstance(value, float) for value in observation))

    def test_observation_values_are_normalized(self):
        env = DinoEnv(seed=3)
        env.reset()
        for action in ([JUMP] + [DUCK] * 30 + [RUN] * 20) * 5:
            observation, _, terminated, _, _ = env.step(action)
            for value in observation:
                self.assertGreaterEqual(value, -1.0)
                self.assertLessEqual(value, 1.0)
            if terminated:
                break

    def test_step_rewards_and_termination(self):
        env = DinoEnv(seed=42, survival_reward=1.0, collision_reward=-10.0)
        env.reset()
        rewards = []
        terminated = False
        while not terminated:
            _, reward, terminated, truncated, _ = env.step(RUN)
            self.assertFalse(truncated)
            rewards.append(reward)
        self.assertEqual(rewards[-1], -10.0)
        self.assertTrue(all(reward == 1.0 for reward in rewards[:-1]))
        with self.assertRaises(RuntimeError):
            env.step(RUN)

    def test_max_steps_truncates_episode(self):
        env = DinoEnv(seed=42, max_steps=5)
        env.reset()
        results = [env.step(JUMP) for _ in range(5)]
        self.assertEqual([result[3] for result in results], [False] * 4 + [True])
        self.assertFalse(any(result[2] for result in results))

    def test_seeded_episodes_are_reproducible(self):
        def rollout(env):
            observation, _ = env.reset()
            trajectory = [observation]
            for action in [RUN, JUMP, RUN, DUCK] * 10:
                observation, _, terminated, _, _ = env.step(action)
                trajectory.append(observation)
                if terminated:
                    break
            return trajectory

        env = DinoEnv(seed=7)
        self.assertEqual(rollout(env), rollout(env))
        self.assertEqual(rollout(env), rollout(DinoEnv(seed=7)))

    def test_invalid_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            DinoEnv(render_mode="ansi")
        with self.assertRaises(ValueError):
            DinoEnv(max_steps=0)
        env = DinoEnv(seed=1)
        env.reset()
        with self.assertRaises(ValueError):
            env.step(99)
        self.assertEqual(env.actions, ACTIONS)

    def test_empty_obstacle_slots(self):
        observation, info = DinoEnv(seed=1).reset()
        self.assertEqual(info["state"]["obstacles"], [])
        for i in range(1, OBSERVED_OBSTACLES + 1):
            self.assertEqual(observation[OBSERVATION_KEYS.index(f"obstacle{i}_distance")], 1.0)
            self.assertEqual(observation[OBSERVATION_KEYS.index(f"obstacle{i}_y")], 0.0)

    def test_observation_describes_the_two_closest_obstacles_in_order(self):
        state = run_until_two_obstacles(DinoEnv(seed=1))
        first, second = obstacles_ahead(state)[:2]
        observation = state_to_observation(state)
        self.assertLess(first["x"], second["x"])
        for i, obstacle in ((1, first), (2, second)):
            y = observation[OBSERVATION_KEYS.index(f"obstacle{i}_y")]
            self.assertAlmostEqual(y, obstacle["y"] / SCREEN_HEIGHT)
            one_hot = observation[OBSERVATION_KEYS.index(f"obstacle{i}_small_cactus"):][:ONE_HOT]
            self.assertEqual(one_hot, [float(obstacle["type"] == k) for k in Obstacle.KINDS])

    def test_rgb_array_render(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        env = DinoEnv(seed=1, render_mode="rgb_array")
        env.reset()
        env.step(RUN)
        frame = env.render()
        self.assertEqual(frame.shape, (600, 1100, 3))
        self.assertEqual(str(frame.dtype), "uint8")
        # the keys are for people watching, not for learning from pixels
        env._keys.update(JUMP)
        self.assertTrue((env.render() == frame).all())


class RuleBasedPolicyTests(unittest.TestCase):
    def test_policy_beats_just_running(self):
        for seed in (0, 1, 2):
            baseline = run_headless(seed, 3000)
            rule = run_headless(seed, 3000, policy=rule_based_policy)
            self.assertGreater(rule["steps_executed"], baseline["steps_executed"])

    def test_policy_reacts_to_bird_heights(self):
        def state_with(obstacle_y, height=68):
            bird = {"type": "bird", "x": 200, "y": obstacle_y, "width": 97, "height": height}
            return {
                "obstacles": [bird],
                "speed": 20,
                "dino_x": 80,
                "dino_width": 88,
                "is_jumping": False,
                "dino_jump_velocity": 0.0,
            }

        self.assertEqual(rule_based_policy(state_with(Obstacle.BIRD_Y["low"])), JUMP)
        self.assertEqual(rule_based_policy(state_with(Obstacle.BIRD_Y["mid"])), DUCK)
        self.assertEqual(rule_based_policy(state_with(Obstacle.BIRD_Y["high"])), RUN)

    def test_policy_returns_valid_actions(self):
        env = DinoEnv(seed=5, max_steps=500)
        _, info = env.reset()
        while True:
            action = rule_based_policy(info["state"])
            self.assertIn(action, ACTIONS)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

    def test_explicit_actions_take_priority_over_policy(self):
        actions = [JUMP, RUN, RUN]
        with_policy = run_headless(4, 3, actions, policy=lambda state: DUCK)
        without_policy = run_headless(4, 3, actions)
        self.assertEqual(with_policy, without_policy)


@unittest.skipIf(dino_env.gym is None, "gymnasium not installed")
class GymnasiumTests(unittest.TestCase):
    def make(self, **kwargs):
        env = dino_env.gym.make("ChromeDino-v0", **kwargs)
        self.addCleanup(env.close)
        return env

    def test_passes_gymnasium_env_checker(self):
        from gymnasium.utils.env_checker import check_env

        check_env(dino_env.DinoGymEnv(), skip_render_check=True)

    def test_spaces(self):
        env = self.make()
        self.assertEqual(env.action_space.n, 3)
        self.assertEqual(env.observation_space.shape, (len(OBSERVATION_KEYS),))
        obs, _ = env.reset(seed=0)
        self.assertTrue(env.observation_space.contains(obs))

    def test_each_reset_gets_a_new_level_but_seeding_is_reproducible(self):
        env = self.make()
        _, first = env.reset(seed=123)
        _, second = env.reset()
        self.assertNotEqual(first["level_seed"], second["level_seed"])
        _, again = env.reset(seed=123)
        self.assertEqual(first["level_seed"], again["level_seed"])

    def test_episode_ends_on_crash(self):
        env = self.make(max_steps=10_000)
        env.reset(seed=0)
        for _ in range(10_000):
            _, reward, terminated, truncated, _ = env.step(RUN)
            if terminated or truncated:
                break
        self.assertTrue(terminated)
        self.assertLess(reward, 0)

    def test_frame_skip_repeats_the_action(self):
        skipping = self.make(frame_skip=4)
        single = self.make()
        skipping.reset(seed=3)
        single.reset(seed=3)
        obs, reward, *_, info = skipping.step(JUMP)
        for _ in range(4):
            expected_obs, *_ = single.step(JUMP)
        self.assertEqual(info["steps"], 4)
        self.assertEqual(reward, 4.0)
        self.assertEqual(obs.tolist(), expected_obs.tolist())
        with self.assertRaises(ValueError):
            dino_env.DinoGymEnv(frame_skip=0)

    def test_rgb_array(self):
        env = self.make(render_mode="rgb_array")
        env.reset(seed=0)
        self.assertEqual(env.render().shape, (600, 1100, 3))


class CommandLineTests(unittest.TestCase):
    def test_parse_actions(self):
        self.assertEqual(parse_actions("0,1, 2,"), [RUN, JUMP, DUCK])
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_actions("0,x")
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_actions("0,3")


if __name__ == "__main__":
    unittest.main()
