"""Play MinAtar Breakout yourself, under the agent's exact conditions, to get a human baseline.

Same simulator as training and evaluation (`src/simworld/minatar.py`): sticky actions with p = 0.1 and the minimal
action set noop / left / right. Each episode's return is appended to the output JSON with the mode and speed.

Controls: hold ← / → to move (nothing held = noop). Space starts an episode (after a short countdown). Esc quits.
With --turn-based the game waits for you: ← / → move one step, ↓ or space is noop.

usage: python -m diagnostics.human_play [--episodes 10] [--fps 8] [--turn-based] [--out diagnostics/plots/demo/human_baseline.json]
"""
import argparse
import json
import time
import tkinter as tk
from pathlib import Path

import numpy as np

from diagnostics.agent import ROOT  # noqa: F401  (puts the repo root on sys.path)
from src.simworld.minatar import MinAtarSimulator

COLORS = ["#3399ff", "#ffffff", "#8c8c8c", "#ff8c33"]  # paddle, ball, trail, brick (as in episode_gif.py)
CELL = 56
NOOP, LEFT, RIGHT = 0, 1, 2


class Game:
    def __init__(self, args):
        self.args = args
        self.sim = MinAtarSimulator("breakout", seed=args.seed)
        self.out = Path(args.out)
        self.record = json.loads(self.out.read_text()) if self.out.exists() else dict(episodes=[])
        self.held = set()
        self.release_at = {}
        self.playing = False
        self.score = 0.0
        self.steps = 0
        self.done_episodes = 0
        self.session_scores = []

        self.root = tk.Tk()
        self.root.title("MinAtar Breakout: human baseline")
        self.root.configure(bg="black")
        self.canvas = tk.Canvas(self.root, width=10 * CELL, height=10 * CELL, bg="black", highlightthickness=0)
        self.canvas.pack(padx=12, pady=(12, 4))
        self.label = tk.Label(self.root, fg="white", bg="black", font=("Helvetica", 16))
        self.label.pack(pady=(0, 12))
        self.root.bind("<KeyPress>", self.key_down)
        self.root.bind("<KeyRelease>", self.key_up)
        self.obs = self.sim.reset()
        self.draw()
        self.status("press space to start")

    def status(self, msg):
        n = self.args.episodes
        self.label.config(text=f"episode {self.done_episodes + 1}/{n}   score {self.score:.0f}   {msg}")

    def draw(self):
        self.canvas.delete("all")
        obs = np.asarray(self.obs)
        for c in (2, 3, 0, 1):  # draw the ball last
            for y, x in zip(*np.nonzero(obs[..., c])):
                self.canvas.create_rectangle(x * CELL + 1, y * CELL + 1, (x + 1) * CELL - 1, (y + 1) * CELL - 1,
                                             fill=COLORS[c], outline="")

    def key_down(self, e):
        k = e.keysym
        if k == "Escape":
            self.root.destroy()
            return
        if not self.playing:
            if k == "space" and self.done_episodes < self.args.episodes:
                self.start()
            return
        if self.args.turn_based:
            action = {"Left": LEFT, "Right": RIGHT, "Down": NOOP, "space": NOOP}.get(k)
            if action is not None:
                self.step(action)
        else:
            self.release_at.pop(k, None)
            self.held.add(k)

    def key_up(self, e):
        # X11 auto-repeat sends release+press pairs while a key is held: drop the key only if no press follows soon
        k = e.keysym
        self.release_at[k] = time.time()
        self.root.after(40, lambda: self.held.discard(k) if self.release_at.get(k, 0) and time.time() - self.release_at[k] >= 0.035 else None)

    def start(self):
        self.obs = self.sim.reset()
        self.score, self.steps, self.playing = 0.0, 0, True
        self.t0 = time.time()
        self.draw()
        if self.args.turn_based:
            self.status("your move")
        else:
            self.countdown(3)

    def countdown(self, n):
        """Show the first frame for a moment before the clock starts (the agent sees it too before its first move)."""
        if n == 0:
            self.t0 = time.time()
            self.status("playing")
            self.root.after(int(1000 / self.args.fps), self.tick)
        else:
            self.status(f"starting in {n}")
            self.root.after(600, lambda: self.countdown(n - 1))

    def tick(self):
        if not self.playing:
            return
        left, right = "Left" in self.held, "Right" in self.held
        self.step(LEFT if left and not right else RIGHT if right and not left else NOOP)
        if self.playing:
            self.root.after(int(1000 / self.args.fps), self.tick)

    def step(self, action):
        self.obs, reward = self.sim(action)
        self.score += reward
        self.steps += 1
        self.draw()
        if self.sim.terminated or self.steps >= self.args.max_steps:
            self.end()
        else:
            self.status("playing")

    def end(self):
        self.playing = False
        self.held.clear()
        self.done_episodes += 1
        self.record["episodes"].append(dict(score=self.score, steps=self.steps, seconds=round(time.time() - self.t0, 1),
                                            mode="turn-based" if self.args.turn_based else "real-time",
                                            fps=None if self.args.turn_based else self.args.fps,
                                            sticky_action_prob=0.1, max_steps=self.args.max_steps))
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text(json.dumps(self.record, indent=1))
        self.session_scores.append(self.score)
        mine = self.session_scores
        print(f"game {self.done_episodes}: score {self.score:.0f} in {self.steps} steps   "
              f"(your {len(mine)} games: mean {np.mean(mine):.1f}, best {max(mine):.0f}; MuZero with 32 simulations: 34.7)")
        msg = "press space for the next one" if self.done_episodes < self.args.episodes else "done, Esc to quit"
        self.label.config(text=f"episode {self.done_episodes}/{self.args.episodes} over: score {self.score:.0f}   {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--fps", type=float, default=8.0, help="environment steps per second in real-time mode")
    ap.add_argument("--turn-based", action="store_true", help="the game waits for a key at every step")
    ap.add_argument("--max-steps", type=int, default=5000, help="same step cap as the agent's evaluation")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="diagnostics/plots/demo/human_baseline.json")
    Game(ap.parse_args()).root.mainloop()


if __name__ == "__main__":
    main()
