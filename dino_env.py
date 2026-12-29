"""RL environments around the game, plus a hand-written bot to compare against.

DinoEnv has the same reset()/step() shape as Gymnasium but only needs pygame.
DinoGymEnv is a real gymnasium.Env (needs `pip install -r requirements-rl.txt`)
and can be handed straight to Stable-Baselines3 and friends:

    env = DinoEnv(seed=42)
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step(JUMP)
"""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from main import (
    ACTIONS,
    DUCK,
    JUMP,
    MAX_GAME_SPEED,
    RUN,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    Dinosaur,
    Game,
    KeyDisplay,
    Obstacle,
    load_assets,
)

try:
    import gymnasium as gym
    import numpy as np
except ImportError:  # gymnasium is optional
    gym = None

# How many upcoming obstacles the observation describes.
OBSERVED_OBSTACLES = 2

OBSERVATION_KEYS = (
    "dino_y",
    "dino_jump_velocity",
    "is_jumping",
    "is_ducking",
    "speed",
) + tuple(
    f"obstacle{i}_{name}"
    for i in range(1, OBSERVED_OBSTACLES + 1)
    for name in ("distance", "y", "width", "height", "small_cactus", "large_cactus", "bird")
)


def obstacles_ahead(state):
    """Obstacles that haven't fully passed the dino yet, closest first."""
    return sorted(
        (o for o in state["obstacles"] if o["x"] + o["width"] >= state["dino_x"]),
        key=lambda o: o["x"],
    )


def state_to_observation(state):
    """Turn Game.get_state() into a fixed-length list of floats in [-1, 1].

    Missing obstacles (fewer than OBSERVED_OBSTACLES on screen) are encoded
    as distance 1.0 with every other feature 0.
    """
    obs = [
        state["dino_y"] / SCREEN_HEIGHT,
        state["dino_jump_velocity"] / abs(Dinosaur.MAX_FAST_FALL_VEL),
        float(state["is_jumping"]),
        float(state["is_ducking"]),
        state["speed"] / MAX_GAME_SPEED,
    ]
    dino_right = state["dino_x"] + state["dino_width"]
    ahead = obstacles_ahead(state)[:OBSERVED_OBSTACLES]
    for obstacle in ahead:
        distance = max(0, obstacle["x"] - dino_right)
        obs += [
            min(distance, SCREEN_WIDTH) / SCREEN_WIDTH,
            obstacle["y"] / SCREEN_HEIGHT,
            obstacle["width"] / SCREEN_WIDTH,
            obstacle["height"] / SCREEN_HEIGHT,
        ]
        obs += [float(obstacle["type"] == kind) for kind in Obstacle.KINDS]
    for _ in range(OBSERVED_OBSTACLES - len(ahead)):
        obs += [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return obs


def _needed_move(obstacle):
    """JUMP, DUCK or RUN (= ignore) for a dino standing on the ground."""
    bottom = obstacle["y"] + obstacle["height"]
    if bottom > Dinosaur.Y_POS_DUCK:  # cactus or low bird
        return JUMP
    if bottom > Dinosaur.Y_POS:  # head-height bird
        return DUCK
    return RUN  # high bird, just keep running


def rule_based_policy(state):
    """Jump what needs jumping, duck what needs ducking, land fast.

    Only ever looks at the next dangerous obstacle, and the thresholds came
    from a quick grid search. It's meant to be beaten.
    """
    threats = [o for o in obstacles_ahead(state) if _needed_move(o) != RUN]
    if not threats:
        return DUCK if state["is_jumping"] else RUN

    obstacle = threats[0]
    speed = state["speed"]
    distance = max(0, obstacle["x"] - (state["dino_x"] + state["dino_width"]))

    if state["is_jumping"]:
        # Start fast-falling a little before the peak if nothing is underneath.
        if state["dino_jump_velocity"] <= 3 and distance > 2 * speed:
            return DUCK
        return RUN

    if _needed_move(obstacle) == DUCK:
        return DUCK if distance < 4 * speed else RUN
    return JUMP if distance < 6 * speed + 60 else RUN


class DinoEnv:
    """Plain-Python RL environment around main.Game.

    Reward is +survival_reward for every step survived and collision_reward
    on the step that crashes. `max_steps` (optional) truncates long episodes.
    reset() without a seed replays the same seed; pass a new one each episode
    if you want different obstacle layouts (DinoGymEnv does this for you).
    """

    actions = ACTIONS
    observation_keys = OBSERVATION_KEYS
    observation_size = len(OBSERVATION_KEYS)
    render_modes = (None, "human", "rgb_array")
    render_fps = 30

    def __init__(
        self,
        seed=None,
        max_steps=None,
        survival_reward=1.0,
        collision_reward=-100.0,
        render_mode=None,
    ):
        if render_mode not in self.render_modes:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        if max_steps is not None and (not isinstance(max_steps, int) or max_steps <= 0):
            raise ValueError("max_steps must be a positive integer or None")

        pygame.init()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.survival_reward = survival_reward
        self.collision_reward = collision_reward
        self.game = Game(load_assets(), seed=seed)
        self.steps = 0
        self._keys = KeyDisplay("AI")
        self._surface = None
        self._font = None
        self._clock = None

    def reset(self, seed=None):
        self.game.reset(seed)
        self.steps = 0
        self._keys.reset()
        state = self.game.get_state()
        if self.render_mode == "human":
            self.render()
        return state_to_observation(state), self._info(state)

    def step(self, action):
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")
        if self.game.is_over:
            raise RuntimeError("Episode is over, call reset() first")

        crashed = self.game.update(action)
        self._keys.update(action)
        self.steps += 1
        state = self.game.get_state()

        reward = self.collision_reward if crashed else self.survival_reward
        truncated = (
            not crashed and self.max_steps is not None and self.steps >= self.max_steps
        )
        if self.render_mode == "human":
            self.render()
        return state_to_observation(state), reward, crashed, truncated, self._info(state)

    def get_state(self):
        return self.game.get_state()

    def render(self):
        """Draw a frame. rgb_array mode returns a (height, width, 3) uint8 array."""
        if self.render_mode is None:
            return None
        if self._surface is None:
            if self.render_mode == "human":
                self._surface = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
                pygame.display.set_caption("Chrome Dinosaur - DinoEnv")
                self._clock = pygame.time.Clock()
            else:
                self._surface = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
            self._font = pygame.font.Font("freesansbold.ttf", 20)

        self.game.draw(self._surface, self._font)
        if self.render_mode == "human":
            # Not in rgb_array frames: those are for learning from pixels, and
            # shouldn't give away the last action.
            self._keys.draw(self._surface, self._font)
            pygame.event.pump()  # keeps the window from freezing
            pygame.display.flip()
            self._clock.tick(self.render_fps)
            return None

        import numpy

        return numpy.transpose(pygame.surfarray.array3d(self._surface), (1, 0, 2))

    def close(self):
        if self.render_mode == "human" and self._surface is not None:
            pygame.display.quit()
        self._surface = None

    def _info(self, state):
        return {"steps": self.steps, "state": state}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if gym is not None:

    class DinoGymEnv(gym.Env):
        """gymnasium.Env version of DinoEnv.

        Every reset() picks a fresh obstacle layout from the env's own RNG,
        so training doesn't just memorise one level. Seeding reset() once
        makes the whole run reproducible, as usual in Gymnasium.

        frame_skip repeats each action for that many game steps and sums the
        rewards. At 1 (the default) a jump takes ~22 decisions to play out
        and plain PPO/DQN never figure out the timing; 4 works much better.
        max_steps and info["steps"] still count game steps.
        """

        metadata = {"render_modes": ["human", "rgb_array"], "render_fps": DinoEnv.render_fps}

        def __init__(self, render_mode=None, max_steps=None, frame_skip=1, **reward_kwargs):
            if not isinstance(frame_skip, int) or frame_skip < 1:
                raise ValueError("frame_skip must be a positive integer")
            self.render_mode = render_mode
            self.frame_skip = frame_skip
            self._env = DinoEnv(max_steps=max_steps, render_mode=render_mode, **reward_kwargs)
            self.action_space = gym.spaces.Discrete(len(ACTIONS))
            self.observation_space = gym.spaces.Box(
                low=-1.0, high=1.0, shape=(len(OBSERVATION_KEYS),), dtype=np.float32
            )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            level_seed = int(self.np_random.integers(2**31))
            obs, info = self._env.reset(level_seed)
            info["level_seed"] = level_seed
            return np.asarray(obs, dtype=np.float32), info

        def step(self, action):
            total = 0.0
            for _ in range(self.frame_skip):
                obs, reward, terminated, truncated, info = self._env.step(int(action))
                total += reward
                if terminated or truncated:
                    break
            return np.asarray(obs, dtype=np.float32), total, terminated, truncated, info

        def render(self):
            return self._env.render()

        def close(self):
            self._env.close()

    gym.register(id="ChromeDino-v0", entry_point="dino_env:DinoGymEnv")
