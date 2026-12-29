# dino-game-ai-env

![preview](preview.png)

The Chrome offline dinosaur game in Python/Pygame, forked from
[MaxRohowsky/chrome-dinosaur](https://github.com/MaxRohowsky/chrome-dinosaur).

I wanted a version of this game I could plug bots and RL agents into, so this
fork fixes a few bugs in the original, puts the game on a fixed timestep, makes
it seedable, makes the obstacles a lot less predictable, and adds a Gymnasium
environment. You can still just play it with the keyboard.

There are no trained models in here: just the environment, a rule-based bot
to beat, and a small Stable-Baselines3 script to get you started. I put the
trained ones in their own repos: [train_ai_dino](https://github.com/thalia-cs/train_ai_dino)
learned from a teacher, [train_ai_dino_rl](https://github.com/thalia-cs/train_ai_dino_rl)
with reinforcement learning.

**中文簡介：** 這是 Chrome 離線小恐龍遊戲的 Pygame 版本，從 MaxRohowsky 的專案 fork 而來。
我修了原本的一些 bug，改成固定時間步長、可以指定亂數種子，讓障礙物更多變（不同高度的鳥、隨機間距、同時好幾個障礙物），
並包了一層 Gymnasium 環境，可以直接拿 Stable-Baselines3 之類的工具來訓練。鍵盤一樣可以正常遊玩。
專案裡沒有訓練好的模型，只有環境、一個規則式 bot 當比較基準，跟一個訓練範例腳本；
訓練好的 AI 放在另外兩個 repo：[train_ai_dino](https://github.com/thalia-cs/train_ai_dino)（跟老師學的）和
[train_ai_dino_rl](https://github.com/thalia-cs/train_ai_dino_rl)（強化學習）。

## Setup

Needs Python 3.10+.

```bash
git clone https://github.com/thalia-cs/dino-game-ai-env.git
cd dino-game-ai-env
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

For the Gymnasium environment you also need `pip install -r requirements-rl.txt`.

## Controls

| Key           | What it does                   |
| ------------- | ------------------------------ |
| Up / Space    | Jump                           |
| Down          | Duck (in the air: fall faster) |
| P             | Pause                          |
| Esc           | Quit                           |
| anything else | Start / restart                |

Your best score is saved to `highscore.txt` next to `main.py`.

Want to see the bot play?

```bash
python main.py --agent rule
```

## Changes from the original

- Fixed-timestep simulation (30 steps/s), so game speed no longer depends on
  how fast your machine renders. Time spent on the menu or paused doesn't count.
- Seeded randomness: same seed + same inputs = same game, every time.
- Jump physics fixes: every jump has the same height, landing while holding
  Down switches to the ducking hitbox correctly, the dino can't sink below
  the ground.
- Down in mid-air does a fast fall.
- Speed caps at 50. Before, it kept going up forever and eventually obstacles
  came faster than a jump could land.
- Obstacles are more varied. Birds (from 300 points on) fly low, at head
  height or high up: jump the low ones, duck the middle ones, and don't jump
  into the high ones. Gaps are random and get tighter as you speed up, so
  there are often two or three obstacles on screen.
- Every layout is still clearable. I checked that by brute force over all
  jump/duck timings for 30 seeds; the tightest gaps do need a fast fall,
  though.
- Short delay before you can restart after dying, so mashing jump doesn't
  skip the game-over screen.
- Pause, Esc to quit, saved high score.
- The up and down keys are drawn in the top left corner and light up when
  they're pressed, so you can see what you, or the AI, are doing.

## Using it from code

Actions are just ints: `RUN = 0`, `JUMP = 1`, `DUCK = 2`.

```python
import pygame
from main import Game, load_assets, JUMP

pygame.init()
game = Game(load_assets(), seed=42)
crashed = game.update(JUMP)      # advances exactly one step
state = game.get_state()
```

`get_state()` returns a plain dict:

| Key                                                     | Meaning                                                   |
| ------------------------------------------------------- | --------------------------------------------------------- |
| `score`, `high_score`, `speed`, `game_over`     | what it sounds like                                       |
| `dino_x`, `dino_y`, `dino_width`, `dino_height` | dino hitbox (changes when ducking)                        |
| `dino_jump_velocity`                                  | positive going up, 0 on the ground                        |
| `is_jumping`, `is_ducking`                          | posture                                                   |
| `obstacles`                                           | list of `{type, x, y, width, height}`                   |
| `nearest_obstacle`                                    | the closest one not yet passed, or `None`               |
| `obstacle_distance`                                   | pixels from the dino's right edge to it (0 when touching) |

Coordinates are Pygame screen pixels, so y grows downward.

`game.clone()` gives you an independent copy of the whole game, random
state included, so you can try moves ahead of time (tree search, MCTS...)
without touching the real game.

### Headless mode

Runs the exact same simulation with no window and prints the final state as
JSON (plus `steps_executed` and `termination_reason`):

```bash
python main.py --headless --seed 42 --steps 10000
python main.py --headless --seed 42 --steps 10000 --agent rule
python main.py --headless --seed 1 --steps 20 --actions 0,0,1,0,2
```

From Python: `run_headless(seed, steps, actions=None, policy=None)`. Explicit
`actions` are used first, then `policy(state)` if you gave one, otherwise
the dino just runs.

### Gymnasium

`dino_env.py` registers `ChromeDino-v0`:

```python
import gymnasium as gym
import dino_env  # registers the env

env = gym.make("ChromeDino-v0", max_steps=5000)   # render_mode="human" to watch
obs, info = env.reset(seed=0)
```

- Actions: `Discrete(3)`, run / jump / duck.
- Observations: `Box(-1, 1, (19,), float32)`. Five numbers about the dino
  (height, vertical speed, jumping, ducking, game speed), then seven for each
  of the next two obstacles (distance, y, width, height, one-hot type). The
  names are in `dino_env.OBSERVATION_KEYS`.
- Reward: +1 per step alive, -100 on the crash.
- `terminated` = crashed, `truncated` = hit `max_steps`.
- Each `reset()` starts a new random layout (`info["level_seed"]`), so the
  agent can't just memorise one level. Seed the first reset for reproducible
  runs.
- `render_mode="rgb_array"` returns 600×1100×3 frames if you want to learn
  from pixels.
- `info["state"]` is the full `get_state()` dict.
- `frame_skip=N` repeats each action N game steps (see below).

To train something:

```bash
pip install stable-baselines3
python train_sb3.py
```

It trains PPO for 2M steps (about two minutes on my laptop's CPU) and then
compares it with the rule bot on the same 20 levels. Last time I ran it:

```
PPO       :   695.9 steps on average (cap 5000)
rule bot  :  4858.6 steps on average
```

So PPO learns to clear a fair number of obstacles but is nowhere near the
rule bot with this script. PPO can get past it though, see below.

One thing I learned the hard way: use `frame_skip`.
`gym.make("ChromeDino-v0", frame_skip=4)` repeats each action for 4 game steps.
Without it, a jump takes ~22 decisions to play out, and both PPO (1.5M steps)
and DQN (300k steps) stayed stuck at around 100 steps.

Later I found out that the scale of the observations matters even more.
A low bird and a high bird look almost the same to the network. Rescaling the
numbers and showing it the last 3 frames got PPO past the rule bot. The whole
story is in
[train_ai_dino_rl](https://github.com/thalia-cs/train_ai_dino_rl).

If you don't want Gymnasium at all, `dino_env.DinoEnv` has the same
`reset()` / `step()` API with plain Python lists and only needs pygame.

### The rule-based bot

`rule_based_policy(state)` is a dozen lines: jump cacti and low birds, duck
the middle ones, ignore high ones, fast-fall when it's safe. Over 30 seeds
it dies in 17 of them before 20,000 steps, anywhere from ~3,000 to ~19,500,
which makes it a decent first target. Since every layout is clearable,
there's plenty of room above it for an agent that times its jumps better.

## Tests

```bash
python -m unittest discover -v
```

They use SDL's dummy video driver, so no display is needed. GitHub Actions
runs them on Python 3.10–3.13, plus once with only pygame installed to make
sure Gymnasium stays optional.

## Credits

Original game, assets and the
[YouTube tutorial series](https://www.youtube.com/watch?v=wnBGG7JLrkg)
by [MaxRohowsky](https://github.com/MaxRohowsky/chrome-dinosaur).
The dinosaur game itself is Google's.
