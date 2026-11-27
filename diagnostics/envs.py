"""Computationally trivial environments that plug into the repo's SimWorld registry unchanged.

The repo's networks are hard-wired to env_type "atari" (96x96xC frames, /16 downsampling to 6x6),
so both envs emit 96x96x1 float32 frames in [0, 1].
"""
import numpy as np
from gymnasium.spaces import Discrete

from src.simworld.simworld import SimWorld
from src.simworld.simulator.simulator import Simulator

H = W = 96


class _Sim(Simulator):
    """Minimal simulator exposing the attributes the repo's SimWorlds rely on."""

    def __init__(self, core, seed):
        self.core = core
        self.rng = np.random.default_rng(seed)
        self.action_space = Discrete(core.n_actions, seed=seed)
        self.terminated = False
        self.truncated = False
        self.info = None

    def reset(self):
        self.terminated = False
        self.truncated = False
        return self.core.reset(self.rng), {}

    def __call__(self, action):
        obs, r, term = self.core.step(int(action), self.rng)
        return obs, float(r), term, False, {}


class _BanditCore:
    """Constant observation; action 2 pays +1, others 0. Fixed length."""
    n_actions = 3
    good_action = 2

    def __init__(self, length=12):
        self.length = length
        self.frame = np.full((H, W, 1), 0.5, dtype=np.float32)

    def reset(self, rng):
        self.t = 0
        return self.frame

    def step(self, a, rng):
        self.t += 1
        return self.frame, (1.0 if a == self.good_action else 0.0), self.t >= self.length


class _CatchCore:
    """6x6 grid, 16px per cell (one cell == one hidden-state cell).

    Ball falls one row per step from a random column; paddle on bottom row moves
    left/stay/right (actions 0/1/2). When the ball reaches the bottom row: +1 if the
    paddle is under it, else -1; a new ball spawns at the top. Fixed episode length.
    """
    n_actions = 3
    G = 6
    CELL = 16

    def __init__(self, length=20):
        self.length = length

    def _obs(self):
        f = np.zeros((H, W, 1), dtype=np.float32)
        c = self.CELL
        f[self.by * c:(self.by + 1) * c, self.bx * c:(self.bx + 1) * c] = 1.0
        f[(self.G - 1) * c:, self.px * c:(self.px + 1) * c] = 0.5
        return f

    def _spawn(self, rng):
        self.bx, self.by = int(rng.integers(self.G)), 0

    def reset(self, rng):
        self.t = 0
        self.px = self.G // 2
        self._spawn(rng)
        return self._obs()

    def step(self, a, rng):
        self.t += 1
        self.px = int(np.clip(self.px + (a - 1), 0, self.G - 1))
        self.by += 1
        r = 0.0
        if self.by == self.G - 1:
            r = 1.0 if self.px == self.bx else -1.0
            self._spawn(rng)
        return self._obs(), r, self.t >= self.length


class _TinyWorld(SimWorld):
    core_cls = None
    seed = 0  # set by the harness before Program construction

    def init_simulator(self, **kwargs):
        return _Sim(self.core_cls(), self.seed)

    def clone(self, index):
        """Independent copy with its own RNG stream (seed derived from the run seed and the copy index)."""
        w = object.__new__(type(self))
        w.seed = self.seed * 100_003 + index
        SimWorld.__init__(w, self.full_action_space, self.grayscale)
        return w

    def reset_simulator(self, **kwargs):
        # keep one simulator (and its RNG stream) for the whole run
        if not hasattr(self, "simulator") or self.simulator is None:
            self.simulator = self.init_simulator()

    def generate_initial_state(self):
        obs, self.info = self.simulator.reset()
        self.cur_state = obs

    def get_legal_actions(self):
        return self.simulator.action_space

    def get_action_space_size(self):
        return self.simulator.action_space.n

    def get_observation_space_shape(self):
        return (H, W, 1)

    def is_final(self):
        return self.simulator.terminated or self.simulator.truncated

    def step(self, action):
        s, r, self.simulator.terminated, self.simulator.truncated, self.info = self.simulator(action)
        self.cur_state = s
        return s, r

    def train_mode(self):
        self.reset_simulator()

    def eval_mode(self, no_human_render=False):
        self.reset_simulator()

    def get_env_type(self):
        return "atari"


class RepeatBandit(_TinyWorld):
    core_cls = _BanditCore


class Catch(_TinyWorld):
    core_cls = _CatchCore


def random_baseline(env_cls, episodes=2000, seed=123):
    rng = np.random.default_rng(seed)
    core = env_cls.core_cls()
    tot = []
    for _ in range(episodes):
        core.reset(rng)
        R, done = 0.0, False
        while not done:
            _, r, done = core.step(int(rng.integers(core.n_actions)), rng)
            R += r
        tot.append(R)
    return float(np.mean(tot)), float(np.std(tot))


def optimal_return(env_cls):
    core = env_cls.core_cls()
    if env_cls is RepeatBandit:
        return float(core.length)
    # Catch: every ball that lands within the episode is catchable except possibly the first
    # (paddle starts at col 3, ball needs <= 5 moves; always reachable). balls land every 5 steps.
    return float(core.length // (core.G - 1))


def world_random_baseline(world, episodes=500, max_steps=10_000, seed=123):
    """Random-policy return of any SimWorld (uniform over its action space), estimated by simulation."""
    rng = np.random.default_rng(seed)
    n = world.get_action_space_size()
    tot = []
    for _ in range(episodes):
        world.generate_initial_state()
        R, k = 0.0, 0
        while not world.is_final() and k < max_steps:
            _, r = world.step(int(rng.integers(n)))
            R += r
            k += 1
        tot.append(R)
    return float(np.mean(tot)), float(np.std(tot))
