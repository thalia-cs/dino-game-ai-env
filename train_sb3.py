"""Train a PPO agent on ChromeDino-v0 and compare it with the rule-based bot.

    pip install -r requirements-rl.txt stable-baselines3
    python train_sb3.py                      # a couple of minutes on a laptop CPU
    python train_sb3.py --eval-only          # re-evaluate a saved model

Barely tuned. The one setting that really matters is FRAME_SKIP: without it
PPO never learns when to jump.
"""

import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

import dino_env  # noqa: F401  (registers ChromeDino-v0)
from dino_env import rule_based_policy

EVAL_MAX_STEPS = 5000
FRAME_SKIP = 4


def evaluate(choose_action, seeds, frame_skip=1):
    """Average game steps survived over the given level seeds (capped)."""
    env = gym.make("ChromeDino-v0", max_steps=EVAL_MAX_STEPS, frame_skip=frame_skip)
    results = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = env.step(choose_action(obs, info))
            if terminated or truncated:
                break
        results.append(info["steps"])
    env.close()
    return sum(results) / len(results), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--model", default="ppo_dino")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    if args.eval_only:
        model = PPO.load(args.model)
    else:
        # Cap episodes so one great run can't stall a whole rollout.
        env = make_vec_env(
            "ChromeDino-v0",
            n_envs=8,
            env_kwargs={"max_steps": EVAL_MAX_STEPS, "frame_skip": FRAME_SKIP},
        )
        model = PPO(
            "MlpPolicy", env, n_steps=256, batch_size=512, gamma=0.99, ent_coef=0.01, verbose=1
        )
        model.learn(total_timesteps=args.timesteps)
        model.save(args.model)

    seeds = range(1000, 1000 + args.episodes)
    ppo_mean, _ = evaluate(
        lambda obs, info: int(model.predict(obs, deterministic=True)[0]), seeds, FRAME_SKIP
    )
    rule_mean, _ = evaluate(lambda obs, info: rule_based_policy(info["state"]), seeds)
    print(f"PPO       : {ppo_mean:7.1f} steps on average (cap {EVAL_MAX_STEPS})")
    print(f"rule bot  : {rule_mean:7.1f} steps on average")


if __name__ == "__main__":
    main()
