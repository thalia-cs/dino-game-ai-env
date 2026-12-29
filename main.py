import argparse
import copy
import json
import os
import random
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

SCREEN_WIDTH = 1100
SCREEN_HEIGHT = 600
FPS = 30
SIMULATION_FPS = 30
FIXED_TIMESTEP = 1 / SIMULATION_FPS

START_SPEED = 20
# Without a cap the speed grows forever and the game becomes physically
# unwinnable somewhere past 6000 points (obstacles arrive mid-jump).
MAX_GAME_SPEED = 50
# Gap between two obstacles, measured in "steps of travel" so it scales with
# speed. The minimum shrinks from EASY to HARD as the game speeds up. 13 is
# about as tight as it gets while every layout stays clearable -- checked by
# brute force over all jump/duck timings -- but only if you fast-fall.
MIN_GAP_STEPS_EASY = 20
MIN_GAP_STEPS_HARD = 13
GAP_SPREAD_STEPS = 22
# Birds only show up once you've warmed up a bit, like in Chrome.
BIRD_MIN_SCORE = 300
# Ignore key presses for a moment after dying, otherwise mashing jump
# restarts the game before you even see your score.
RESTART_DELAY_MS = 500

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "Assets"
HIGH_SCORE_FILE = BASE_DIR / "highscore.txt"

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (83, 83, 83)

RUN = 0
JUMP = 1
DUCK = 2
ACTIONS = (RUN, JUMP, DUCK)


def load_assets():
    def load(folder, filename):
        return pygame.image.load(str(ASSETS_DIR / folder / filename))

    return {
        "running": [load("Dino", "DinoRun1.png"), load("Dino", "DinoRun2.png")],
        "jumping": load("Dino", "DinoJump.png"),
        "ducking": [load("Dino", "DinoDuck1.png"), load("Dino", "DinoDuck2.png")],
        "small_cactus": [load("Cactus", f"SmallCactus{i}.png") for i in (1, 2, 3)],
        "large_cactus": [load("Cactus", f"LargeCactus{i}.png") for i in (1, 2, 3)],
        "bird": [load("Bird", "Bird1.png"), load("Bird", "Bird2.png")],
        "cloud": load("Other", "Cloud.png"),
        "track": load("Other", "Track.png"),
    }


def load_high_score(path=HIGH_SCORE_FILE):
    try:
        return max(0, int(Path(path).read_text().strip()))
    except (OSError, ValueError):
        return 0


def save_high_score(score, path=HIGH_SCORE_FILE):
    try:
        Path(path).write_text(f"{score}\n")
    except OSError:
        pass  # not worth crashing the game over


class Dinosaur:
    X_POS = 80
    Y_POS = 310
    Y_POS_DUCK = 340
    JUMP_VEL = 8.5
    GRAVITY = 0.8
    FAST_FALL_ACCEL = 1.6
    MAX_FAST_FALL_VEL = -16.0

    def __init__(self, assets):
        self.assets = assets
        self.dino_duck = False
        self.dino_run = True
        self.dino_jump = False
        self.step_index = 0
        self.jump_vel = self.JUMP_VEL
        self.image = assets["running"][0]
        self.rect = self.image.get_rect(topleft=(self.X_POS, self.Y_POS))

    def _set_grounded_posture(self, action):
        if action == DUCK:
            self.dino_duck = True
            self.dino_run = False
            self.image = self.assets["ducking"][self.step_index // 5]
            self.rect = self.image.get_rect(topleft=(self.X_POS, self.Y_POS_DUCK))
        else:
            self.dino_duck = False
            self.dino_run = True
            self.image = self.assets["running"][self.step_index // 5]
            self.rect = self.image.get_rect(topleft=(self.X_POS, self.Y_POS))

    def update(self, action=RUN):
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")

        was_jumping = self.dino_jump
        if self.dino_jump:
            self.image = self.assets["jumping"]
            if action == DUCK:
                # holding down in the air pulls the dino back faster
                self.jump_vel = max(
                    self.jump_vel - self.FAST_FALL_ACCEL, self.MAX_FAST_FALL_VEL
                )
            self.rect.y -= self.jump_vel * 4
            if self.rect.y >= self.Y_POS:
                self.dino_jump = False
                self.jump_vel = 0.0
                self.rect.y = self.Y_POS
            else:
                self.jump_vel = max(
                    self.jump_vel - self.GRAVITY, self.MAX_FAST_FALL_VEL
                )

        # was_jumping: the landing step itself can't start a new jump,
        # a held jump key fires again on the next step.
        if action == JUMP and not was_jumping and not self.dino_jump:
            self.dino_duck = False
            self.dino_run = False
            self.dino_jump = True
            self.jump_vel = self.JUMP_VEL
            self.image = self.assets["jumping"]
            self.rect = self.image.get_rect(topleft=(self.X_POS, self.Y_POS))
        elif not self.dino_jump:
            self._set_grounded_posture(action)
            self.step_index = (self.step_index + 1) % 10

    def draw(self, surface):
        surface.blit(self.image, self.rect)

    @property
    def vertical_velocity(self):
        return self.jump_vel if self.dino_jump else 0.0


class Cloud:
    def __init__(self, image, rng):
        self.image = image
        self.rng = rng
        self.x = SCREEN_WIDTH + rng.randint(800, 1000)
        self.y = rng.randint(50, 100)

    def update(self, speed):
        self.x -= speed
        if self.x < -self.image.get_width():
            self.x = SCREEN_WIDTH + self.rng.randint(2500, 3000)
            self.y = self.rng.randint(50, 100)

    def draw(self, surface):
        surface.blit(self.image, (self.x, self.y))


class Obstacle:
    KINDS = ("small_cactus", "large_cactus", "bird")
    CACTUS_Y = {"small_cactus": 325, "large_cactus": 300}
    # low: hits you even when ducking, jump it
    # mid: head height, duck under it
    # high: harmless unless you jump into it
    BIRD_Y = {"low": 320, "mid": 250, "high": 180}

    def __init__(self, kind, images, rng):
        self.kind = kind
        self.images = images
        self.animation_index = 0
        if kind == "bird":
            self.index = 0
            y = self.BIRD_Y[rng.choice(tuple(self.BIRD_Y))]
        else:
            self.index = rng.randint(0, 2)
            y = self.CACTUS_Y[kind]
        self.rect = images[self.index].get_rect(topleft=(SCREEN_WIDTH, y))

    def update(self, speed):
        """Move left; returns True once the obstacle is off screen."""
        self.rect.x -= speed
        if self.kind == "bird":
            self.animation_index = (self.animation_index + 1) % 10
        return self.rect.right < 0

    def draw(self, surface):
        index = self.animation_index // 5 if self.kind == "bird" else self.index
        surface.blit(self.images[index], self.rect)


class Game:
    def __init__(self, assets, seed=None, high_score=0):
        self.assets = assets
        self.seed = seed
        # Two streams so that cloud movement never changes which obstacles
        # show up -- the obstacle sequence only depends on the seed.
        self.gameplay_rng = random.Random(seed)
        self.visual_rng = random.Random(seed)
        self.high_score = high_score
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.seed = seed
        self.gameplay_rng.seed(self.seed)
        self.visual_rng.seed(self.seed)
        self.player = Dinosaur(self.assets)
        self.cloud = Cloud(self.assets["cloud"], self.visual_rng)
        self.obstacles = []
        self.next_gap = 0
        self.game_speed = START_SPEED
        self.points = 0
        self.background_x = 0
        self.is_over = False

    def update(self, action=RUN):
        """Advance one fixed step. Returns True if the dino crashed."""
        if self.is_over:
            return True

        self.player.update(action)

        if self._room_for_next_obstacle():
            self._spawn_obstacle()

        for obstacle in self.obstacles[:]:
            off_screen = obstacle.update(self.game_speed)
            if self.player.rect.colliderect(obstacle.rect):
                self.is_over = True
                return True
            if off_screen:
                self.obstacles.remove(obstacle)

        self.background_x -= self.game_speed
        if self.background_x <= -self.assets["track"].get_width():
            self.background_x = 0
        self.cloud.update(self.game_speed)

        self.points += 1
        self.high_score = max(self.high_score, self.points)
        if self.points % 100 == 0:
            self.game_speed = min(self.game_speed + 1, MAX_GAME_SPEED)
        return False

    def _room_for_next_obstacle(self):
        if not self.obstacles:
            return True
        return self.obstacles[-1].rect.right < SCREEN_WIDTH - self.next_gap

    def _spawn_obstacle(self):
        rng = self.gameplay_rng
        kinds = Obstacle.KINDS if self.points >= BIRD_MIN_SCORE else Obstacle.KINDS[:2]
        kind = rng.choice(kinds)
        self.obstacles.append(Obstacle(kind, self.assets[kind], rng))
        progress = (self.game_speed - START_SPEED) / (MAX_GAME_SPEED - START_SPEED)
        min_steps = MIN_GAP_STEPS_EASY - (MIN_GAP_STEPS_EASY - MIN_GAP_STEPS_HARD) * min(progress, 1)
        gap_steps = rng.uniform(min_steps, min_steps + GAP_SPREAD_STEPS)
        self.next_gap = int(gap_steps * self.game_speed)

    def clone(self):
        """Independent copy for look-ahead search. Shares the loaded images."""
        twin = copy.copy(self)
        twin.gameplay_rng = random.Random()
        twin.gameplay_rng.setstate(self.gameplay_rng.getstate())
        twin.visual_rng = random.Random()
        twin.visual_rng.setstate(self.visual_rng.getstate())
        twin.player = copy.copy(self.player)
        twin.player.rect = self.player.rect.copy()
        twin.obstacles = []
        for obstacle in self.obstacles:
            obstacle = copy.copy(obstacle)
            obstacle.rect = obstacle.rect.copy()
            twin.obstacles.append(obstacle)
        twin.cloud = copy.copy(self.cloud)
        twin.cloud.rng = twin.visual_rng
        return twin

    def get_state(self):
        """Plain-dict snapshot of the game, no pygame objects inside.

        Coordinates are screen pixels (y grows downward). obstacle_distance is
        the gap between the dino's right edge and the nearest obstacle still
        in front of it, clamped to 0 while they overlap.
        """

        def describe(obstacle):
            return {
                "type": obstacle.kind,
                "x": obstacle.rect.x,
                "y": obstacle.rect.y,
                "width": obstacle.rect.width,
                "height": obstacle.rect.height,
            }

        dino = self.player.rect
        ahead = [o for o in self.obstacles if o.rect.right >= dino.left]
        nearest = min(ahead, key=lambda o: max(0, o.rect.left - dino.right), default=None)

        return {
            "score": self.points,
            "high_score": self.high_score,
            "speed": self.game_speed,
            "game_over": self.is_over,
            "dino_x": dino.x,
            "dino_y": dino.y,
            "dino_width": dino.width,
            "dino_height": dino.height,
            "dino_jump_velocity": self.player.vertical_velocity,
            "is_jumping": self.player.dino_jump,
            "is_ducking": self.player.dino_duck,
            "obstacles": [describe(o) for o in self.obstacles],
            "nearest_obstacle": describe(nearest) if nearest else None,
            "obstacle_distance": (
                max(0, nearest.rect.left - dino.right) if nearest else None
            ),
        }

    def draw(self, surface, font):
        surface.fill(WHITE)
        self.player.draw(surface)
        for obstacle in self.obstacles:
            obstacle.draw(surface)
        track = self.assets["track"]
        surface.blit(track, (self.background_x, 380))
        surface.blit(track, (track.get_width() + self.background_x, 380))
        self.cloud.draw(surface)
        high_score_label = font.render(f"High Score: {self.high_score}", True, BLACK)
        surface.blit(high_score_label, high_score_label.get_rect(center=(1000, 20)))
        score_label = font.render(f"Points: {self.points}", True, BLACK)
        surface.blit(score_label, score_label.get_rect(center=(1000, 50)))


class KeyDisplay:
    """The up and down keys in the corner, showing what the player is pressing.

    An AI often taps a key for a single step, too short to see. So a key goes
    dark while it's pressed and then fades out over a few steps.
    """

    FADE_STEPS = 6
    SIZE = 48
    X = 20  # left of the dino, so a jump never covers it
    Y = {JUMP: 42, DUCK: 96}

    def __init__(self, player):
        self.player = player  # "You" or "AI"
        self.reset()

    def reset(self):
        self.steps_ago = {JUMP: self.FADE_STEPS, DUCK: self.FADE_STEPS}

    def update(self, action):
        """Call once per game step with the action that was used."""
        for key in self.steps_ago:
            released = min(self.steps_ago[key] + 1, self.FADE_STEPS)
            self.steps_ago[key] = 0 if key == action else released

    def draw(self, surface, font):
        label = font.render(self.player, True, GRAY)
        surface.blit(label, label.get_rect(center=(self.X + self.SIZE // 2, 24)))
        for key, y in self.Y.items():
            steps_ago = self.steps_ago[key]
            strength = 1 if steps_ago == 0 else 0.6 * (1 - steps_ago / self.FADE_STEPS)
            fill = [round(255 + (gray - 255) * strength) for gray in GRAY]
            rect = pygame.Rect(self.X, y, self.SIZE, self.SIZE)
            pygame.draw.rect(surface, fill, rect, border_radius=8)
            pygame.draw.rect(surface, GRAY, rect, width=2, border_radius=8)
            tip = -9 if key == JUMP else 9
            x, y = rect.center
            arrow = [(x, y + tip), (x - 11, y - tip), (x + 11, y - tip)]
            pygame.draw.polygon(surface, WHITE if strength > 0.5 else GRAY, arrow)


def draw_centered(surface, font, text, dy=0):
    label = font.render(text, True, BLACK)
    surface.blit(label, label.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + dy)))


def draw_menu(surface, assets, font, death_count, score, high_score=None):
    surface.fill(WHITE)
    if death_count == 0:
        draw_centered(surface, font, "Press any Key to Start")
    else:
        draw_centered(surface, font, "Press any Key to Restart")
        draw_centered(surface, font, f"Your Score: {score}", 50)
        draw_centered(surface, font, f"High Score: {high_score or score}", 90)
    surface.blit(assets["running"][0], (SCREEN_WIDTH // 2 - 20, SCREEN_HEIGHT // 2 - 140))


def get_keyboard_action():
    pressed = pygame.key.get_pressed()
    if pressed[pygame.K_UP] or pressed[pygame.K_SPACE]:
        return JUMP
    if pressed[pygame.K_DOWN]:
        return DUCK
    return RUN


def update_accumulator(state, entered_playing, elapsed, accumulator):
    """Only count time while actually playing.

    Time spent on the menu or paused is thrown away, and a single long frame
    (window dragged, laptop asleep) is capped at 0.25s so we don't try to
    catch up with hundreds of steps at once.
    """
    if state != "playing":
        return 0.0
    if entered_playing:
        return accumulator
    return accumulator + min(elapsed, 0.25)


def run_headless(seed=None, steps=0, actions=None, policy=None):
    """Simulate up to `steps` steps without a window and return the final state.

    Actions are taken from `actions` first; after that `policy(state)` picks
    them, or the dino just runs if there is no policy.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    if actions is not None:
        if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
            raise TypeError("actions must be a sequence or None")
        for action in actions:
            if action not in ACTIONS:
                raise ValueError(f"Unknown action: {action}")

    pygame.init()
    try:
        game = Game(load_assets(), seed=seed)
        steps_executed = 0
        termination_reason = "steps_exhausted"
        for step in range(steps):
            if actions is not None and step < len(actions):
                action = actions[step]
            elif policy is not None:
                action = policy(game.get_state())
            else:
                action = RUN
            game.update(action)
            steps_executed += 1
            if game.is_over:
                termination_reason = "collision"
                break
        state = game.get_state()
        state["steps_executed"] = steps_executed
        state["termination_reason"] = termination_reason
        return state
    finally:
        pygame.quit()


def main(seed=None, render_fps=FPS, agent=None):
    """Play in a window. Pass `agent(state) -> action` to let code play instead."""
    pygame.init()
    surface = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("Chrome Dinosaur")
    clock = pygame.time.Clock()
    assets = load_assets()
    score_font = pygame.font.Font("freesansbold.ttf", 20)
    menu_font = pygame.font.Font("freesansbold.ttf", 30)
    game = Game(assets, seed=seed, high_score=load_high_score())
    saved_high_score = game.high_score
    keys = KeyDisplay("AI" if agent else "You")

    state = "menu"  # menu / playing / paused / game_over
    death_count = 0
    died_at = 0
    accumulator = 0.0
    running = True

    while running:
        entered_playing = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type != pygame.KEYDOWN:
                continue
            elif event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_p and state in ("playing", "paused"):
                state = "paused" if state == "playing" else "playing"
                entered_playing = state == "playing"
            elif state == "menu" or (
                state == "game_over"
                and pygame.time.get_ticks() - died_at >= RESTART_DELAY_MS
            ):
                game.reset()
                keys.reset()
                state = "playing"
                entered_playing = True

        if not running:
            break

        accumulator = update_accumulator(
            state, entered_playing, clock.get_time() / 1000, accumulator
        )
        while state == "playing" and accumulator >= FIXED_TIMESTEP:
            action = agent(game.get_state()) if agent else get_keyboard_action()
            keys.update(action)
            if game.update(action):
                death_count += 1
                died_at = pygame.time.get_ticks()
                state = "game_over"
                if game.high_score > saved_high_score:
                    save_high_score(game.high_score)
                    saved_high_score = game.high_score
                break
            accumulator -= FIXED_TIMESTEP

        if state == "playing":
            game.draw(surface, score_font)
            keys.draw(surface, score_font)
        elif state == "paused":
            game.draw(surface, score_font)
            keys.draw(surface, score_font)
            draw_centered(surface, menu_font, "Paused - press P to resume")
        else:
            draw_menu(surface, assets, menu_font, death_count, game.points, game.high_score)

        pygame.display.flip()
        clock.tick(render_fps)

    if game.high_score > saved_high_score:
        save_high_score(game.high_score)
    pygame.quit()


def parse_actions(text):
    """'0,1,2' -> [RUN, JUMP, DUCK]"""
    try:
        actions = [int(item) for item in text.split(",") if item.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("actions must be comma-separated integers")
    for action in actions:
        if action not in ACTIONS:
            raise argparse.ArgumentTypeError(f"unknown action: {action}")
    return actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chrome Dinosaur game")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument(
        "--steps", type=int, default=0, help="steps to simulate in headless mode"
    )
    parser.add_argument(
        "--render-fps", type=int, default=FPS, help="frame rate of the window"
    )
    parser.add_argument(
        "--agent",
        choices=("keyboard", "rule"),
        default="keyboard",
        help="who plays: you (keyboard) or the rule-based bot",
    )
    parser.add_argument(
        "--actions",
        type=parse_actions,
        default=None,
        help="headless only: comma-separated actions, 0=run 1=jump 2=duck",
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    if args.render_fps <= 0:
        parser.error("--render-fps must be positive")

    policy = None
    if args.agent == "rule":
        from dino_env import rule_based_policy

        policy = rule_based_policy

    if args.headless:
        result = run_headless(args.seed, args.steps, args.actions, policy)
        print(json.dumps(result, sort_keys=True))
    else:
        main(seed=args.seed, render_fps=args.render_fps, agent=policy)
