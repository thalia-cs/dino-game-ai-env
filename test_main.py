import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from main import (
    DUCK,
    BIRD_MIN_SCORE,
    FIXED_TIMESTEP,
    JUMP,
    MAX_GAME_SPEED,
    MIN_GAP_STEPS_EASY,
    MIN_GAP_STEPS_HARD,
    RUN,
    SCREEN_WIDTH,
    Dinosaur,
    Game,
    KeyDisplay,
    Obstacle,
    get_keyboard_action,
    load_assets,
    load_high_score,
    run_headless,
    save_high_score,
    update_accumulator,
)


class GameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.assets = load_assets()

    @classmethod
    def tearDownClass(cls):
        pygame.quit()

    def simulate(self, seed, actions):
        game = Game(self.assets, seed=seed)
        for action in actions:
            game.update(action)
            if game.is_over:
                break
        return game.get_state()

    def test_seed_and_actions_are_reproducible(self):
        actions = [RUN, RUN, JUMP, RUN, DUCK] * 20
        self.assertEqual(
            self.simulate(42, actions),
            self.simulate(42, actions),
        )

    def test_state_exposes_game_and_obstacle_data(self):
        state = self.simulate(42, [RUN])
        obstacle = state["obstacles"][0]
        self.assertIn("game_over", state)
        self.assertIn("dino_jump_velocity", state)
        self.assertEqual(
            set(obstacle),
            {"type", "x", "y", "width", "height"},
        )
        self.assertEqual(
            state["obstacle_distance"],
            obstacle["x"] - (80 + self.assets["running"][0].get_width()),
        )
        self.assertEqual(state["nearest_obstacle"], obstacle)
        self.assertEqual(state["dino_x"] + state["dino_width"], 80 + self.assets["running"][0].get_width())

    def test_collision_sets_game_over_and_reset_clears_it(self):
        game = Game(self.assets, seed=42)
        game.update(RUN)
        game.obstacles[0].rect.topleft = game.player.rect.topleft
        self.assertTrue(game.update(RUN))
        self.assertTrue(game.get_state()["game_over"])
        game.reset()
        self.assertFalse(game.get_state()["game_over"])
        self.assertEqual(game.get_state()["score"], 0)

    def test_step_count_does_not_depend_on_render_fps(self):
        # Mimic the main loop: one simulated second should give the same
        # number of steps at any frame rate.
        def steps_in_one_second(fps):
            accumulator, steps = 0.0, 0
            for _ in range(fps):
                accumulator = update_accumulator("playing", False, 1 / fps, accumulator)
                while accumulator >= FIXED_TIMESTEP:
                    accumulator -= FIXED_TIMESTEP
                    steps += 1
            return steps

        counts = {fps: steps_in_one_second(fps) for fps in (20, 30, 60, 144)}
        for fps, count in counts.items():
            self.assertIn(count, (29, 30), f"fps={fps}")

    def test_speed_is_capped(self):
        game = Game(self.assets, seed=1)
        game.game_speed = MAX_GAME_SPEED
        game.points = 99
        game.obstacles = []
        game.update(DUCK)
        self.assertEqual(game.game_speed, MAX_GAME_SPEED)

    def spawned_obstacles(self, seed, steps, start_points=0):
        """Run with collisions turned off and record every obstacle spawned."""
        game = Game(self.assets, seed=seed)
        game.points = start_points
        game.player.rect.topleft = (-10_000, -10_000)
        game.player.update = lambda action: None
        seen, max_on_screen = [], 0
        for _ in range(steps):
            before = len(game.obstacles) and game.obstacles[-1]
            speed = game.game_speed
            game.update(RUN)
            if game.obstacles and game.obstacles[-1] is not before:
                seen.append((game.obstacles[-1], speed, game.next_gap))
            on_screen = [o for o in game.obstacles if o.rect.left < SCREEN_WIDTH]
            max_on_screen = max(max_on_screen, len(on_screen))
        return seen, max_on_screen

    def test_no_birds_early_then_birds_at_every_height(self):
        early, _ = self.spawned_obstacles(seed=3, steps=BIRD_MIN_SCORE - 1)
        self.assertNotIn("bird", {o.kind for o, _, _ in early})

        later, _ = self.spawned_obstacles(seed=3, steps=3000, start_points=BIRD_MIN_SCORE)
        bird_heights = {o.rect.y for o, _, _ in later if o.kind == "bird"}
        self.assertEqual(bird_heights, set(Obstacle.BIRD_Y.values()))

    def test_gaps_are_random_and_never_too_small(self):
        seen, max_on_screen = self.spawned_obstacles(seed=5, steps=2000)
        gaps = [gap for _, _, gap in seen]
        for _, speed, gap in seen:
            self.assertGreaterEqual(gap, MIN_GAP_STEPS_HARD * speed)
        # still at starting speed, so the easy minimum applies
        self.assertGreaterEqual(gaps[0], MIN_GAP_STEPS_EASY * seen[0][1])
        self.assertGreater(len(set(gaps)), 10)
        self.assertGreaterEqual(max_on_screen, 2)

    def test_clone_is_independent_and_predicts_the_future(self):
        game = Game(self.assets, seed=11)
        for action in [RUN] * 20 + [JUMP] + [RUN] * 5:
            game.update(action)
        twin = game.clone()
        actions = [RUN, DUCK, JUMP, RUN] * 10
        for action in actions:
            twin.update(action)
        self.assertEqual(game.points, 26)  # untouched by the twin
        for action in actions:
            game.update(action)
        self.assertEqual(game.get_state(), twin.get_state())

    def test_key_display_lights_up_and_fades(self):
        def brightness(keys, key):
            surface = pygame.Surface((200, 200))
            surface.fill((255, 255, 255))
            keys.draw(surface, pygame.font.Font(None, 20))
            return surface.get_at((keys.X + 6, keys.Y[key] + 6))[0]  # beside the arrow

        pygame.font.init()
        keys = KeyDisplay("AI")
        self.assertEqual(brightness(keys, JUMP), 255)
        keys.update(JUMP)
        seen = [brightness(keys, JUMP)]
        self.assertEqual(brightness(keys, DUCK), 255)
        for _ in range(keys.FADE_STEPS):
            keys.update(RUN)
            seen.append(brightness(keys, JUMP))
        self.assertEqual(seen, sorted(seen))
        self.assertLess(seen[0], 100)
        self.assertEqual(seen[-1], 255)
        keys.update(DUCK)
        self.assertLess(brightness(keys, DUCK), 100)
        keys.reset()
        self.assertEqual(brightness(keys, DUCK), 255)

    def test_high_score_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "highscore.txt"
            self.assertEqual(load_high_score(path), 0)
            save_high_score(1234, path)
            self.assertEqual(load_high_score(path), 1234)
            path.write_text("garbage")
            self.assertEqual(load_high_score(path), 0)

    def test_initial_high_score_survives_reset(self):
        game = Game(self.assets, seed=1, high_score=500)
        game.update(RUN)
        game.reset()
        self.assertEqual(game.get_state()["high_score"], 500)

    def test_headless_simulation_matches_game_steps(self):
        actions = [RUN, JUMP, RUN, DUCK] * 10
        expected = self.simulate(9, actions)
        result = run_headless(9, len(actions), actions)
        self.assertEqual(
            {key: result[key] for key in expected},
            expected,
        )
        self.assertEqual(result["steps_executed"], len(actions))
        self.assertEqual(result["termination_reason"], "steps_exhausted")

    def test_headless_missing_actions_default_to_run(self):
        result = run_headless(42, 10, [JUMP])
        expected = run_headless(42, 10, [JUMP] + [RUN] * 9)
        self.assertEqual(result, expected)

    def test_headless_reports_collision_and_validates_inputs(self):
        result = run_headless(42, 100, [RUN])
        self.assertEqual(result["termination_reason"], "collision")
        self.assertLess(result["steps_executed"], 100)
        with self.assertRaises(ValueError):
            run_headless(42, 1, [99])
        with self.assertRaises(TypeError):
            run_headless(42, 1, "JUMP")
        with self.assertRaises(ValueError):
            run_headless(42, -1)

    def test_rng_streams_are_independent_and_resettable(self):
        first = Game(self.assets, seed=42)
        second = Game(self.assets, seed=42)
        first.visual_rng.random()
        first.visual_rng.random()
        first.update(RUN)
        second.update(RUN)
        self.assertEqual(first.obstacles[0].kind, second.obstacles[0].kind)
        self.assertEqual(first.obstacles[0].index, second.obstacles[0].index)
        first.reset()
        second.reset()
        first.update(RUN)
        second.update(RUN)
        self.assertEqual(first.get_state(), second.get_state())

    def test_grounded_jump_velocity_is_zero(self):
        game = Game(self.assets, seed=42)
        self.assertEqual(game.get_state()["dino_jump_velocity"], 0.0)
        game.update(JUMP)
        self.assertEqual(game.get_state()["dino_jump_velocity"], 8.5)

    def test_consecutive_jumps_reach_the_same_height(self):
        dino = Dinosaur(self.assets)
        peaks = []
        for _ in range(3):
            dino.update(JUMP)
            peak = dino.rect.y
            while dino.dino_jump:
                peak = min(peak, dino.rect.y)
                dino.update(RUN)
            peaks.append(peak)
        self.assertEqual(peaks, [peaks[0]] * 3)

    def test_jump_after_duck_restores_initial_velocity_and_posture(self):
        dino = Dinosaur(self.assets)
        dino.update(DUCK)
        dino.update(JUMP)
        self.assertTrue(dino.dino_jump)
        self.assertFalse(dino.dino_duck)
        self.assertEqual(dino.jump_vel, dino.JUMP_VEL)
        self.assertEqual(dino.rect.y, dino.Y_POS)

    def test_jump_after_fast_fall_restores_initial_velocity(self):
        dino = Dinosaur(self.assets)
        dino.update(JUMP)
        while dino.dino_jump:
            dino.update(DUCK)
        dino.update(JUMP)
        self.assertEqual(dino.jump_vel, dino.JUMP_VEL)
        self.assertEqual(dino.rect.y, dino.Y_POS)

    def test_landing_while_holding_down_updates_duck_collision_rect(self):
        dino = Dinosaur(self.assets)
        dino.update(JUMP)
        while dino.dino_jump:
            dino.update(DUCK)
        self.assertTrue(dino.dino_duck)
        self.assertFalse(dino.dino_run)
        self.assertEqual(dino.rect.y, dino.Y_POS_DUCK)
        self.assertEqual(
            dino.rect.size,
            self.assets["ducking"][0].get_rect().size,
        )

    def test_held_jump_repeats_after_landing_transition(self):
        dino = Dinosaur(self.assets)
        dino.update(JUMP)
        while dino.dino_jump:
            dino.update(JUMP)
        self.assertFalse(dino.dino_jump)
        dino.update(JUMP)
        self.assertTrue(dino.dino_jump)
        self.assertEqual(dino.jump_vel, dino.JUMP_VEL)

    def test_jump_sequences_never_move_below_ground(self):
        dino = Dinosaur(self.assets)
        actions = [JUMP, DUCK, DUCK, RUN, DUCK, JUMP, RUN] * 20
        for action in actions:
            dino.update(action)
            self.assertLessEqual(dino.rect.y, dino.Y_POS_DUCK)
            if not dino.dino_duck:
                self.assertLessEqual(dino.rect.y, dino.Y_POS)

    def test_duck_fast_falls_while_airborne(self):
        normal = Game(self.assets, seed=42)
        fast_fall = Game(self.assets, seed=42)
        normal.update(JUMP)
        fast_fall.update(JUMP)
        normal.update(RUN)
        fast_fall.update(DUCK)
        self.assertGreater(fast_fall.player.rect.y, normal.player.rect.y)
        self.assertLess(
            fast_fall.get_state()["dino_jump_velocity"],
            normal.get_state()["dino_jump_velocity"],
        )

    def test_fast_fall_does_not_land_before_reaching_ground(self):
        game = Game(self.assets, seed=42)
        game.update(JUMP)
        game.update(DUCK)
        self.assertTrue(game.player.dino_jump)
        self.assertLess(game.player.rect.y, game.player.Y_POS)

    def test_fast_fall_lands_on_ground(self):
        game = Game(self.assets, seed=42)
        game.update(JUMP)
        for _ in range(30):
            game.update(DUCK)
            if not game.player.dino_jump:
                break
        self.assertFalse(game.player.dino_jump)
        self.assertEqual(game.player.rect.y, game.player.Y_POS_DUCK)
        self.assertEqual(game.get_state()["dino_jump_velocity"], 0.0)

    def test_landing_transitions_to_duck_or_run(self):
        game = Game(self.assets, seed=42)
        game.update(JUMP)
        for _ in range(30):
            game.update(DUCK)
            if not game.player.dino_jump:
                break
        self.assertTrue(game.player.dino_duck)
        self.assertFalse(game.player.dino_run)

        game.update(RUN)
        self.assertTrue(game.player.dino_run)
        self.assertFalse(game.player.dino_duck)

    def test_keyboard_actions_remain_available(self):
        class PressedKeys:
            def __getitem__(self, key):
                return key == pygame.K_UP

        with patch("main.pygame.key.get_pressed", return_value=PressedKeys()):
            self.assertEqual(get_keyboard_action(), JUMP)

        with patch(
            "main.pygame.key.get_pressed",
            return_value=type(
                "SpacePressedKeys",
                (),
                {"__getitem__": lambda self, key: key == pygame.K_SPACE},
            )(),
        ):
            self.assertEqual(get_keyboard_action(), JUMP)

    def test_menu_time_does_not_create_simulation_steps(self):
        self.assertEqual(
            update_accumulator("menu", False, 10.0, 0.0),
            0.0,
        )
        self.assertEqual(
            update_accumulator("playing", True, 10.0, 0.0),
            0.0,
        )
        self.assertEqual(
            update_accumulator("playing", False, 0.1, 0.0),
            0.1,
        )


if __name__ == "__main__":
    unittest.main()
