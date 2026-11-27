from .simworld import SimWorld
from .simulator.simulator import Simulator
from gymnasium.spaces import Discrete
import numpy as np


class MinAtarSimulator(Simulator):
    """MinAtar game (10x10 grid, one binary channel per object type) with its minimal action set."""

    def __init__(self, game: str, seed=None, sticky_action_prob: float = 0.1):
        super().__init__()
        from minatar import Environment
        self.env = Environment(game, sticky_action_prob=sticky_action_prob)
        if seed is not None:
            self.env.seed(seed)
        self.actions = list(self.env.minimal_action_set())
        self.action_space = Discrete(len(self.actions), seed=seed)
        self.terminated = False
        self.truncated = False

    def observation(self):
        return self.env.state().astype(np.float32)

    def reset(self):
        self.env.reset()
        self.terminated = False
        return self.observation()

    def __call__(self, action):
        reward, terminal = self.env.act(self.actions[int(action)])
        self.terminated = bool(terminal)
        return self.observation(), float(reward)


class MinAtarWorld(SimWorld):
    """Base class for MinAtar games (Young & Tian, 2019): standard settings, sticky actions with p=0.1."""
    game = None
    seed = 0  # seed of the first instance; clones derive theirs from it

    def init_simulator(self, **kwargs):
        return MinAtarSimulator(self.game, seed=self.seed)

    def reset_simulator(self, **kwargs):
        # keep one simulator (and its RNG stream) for the whole run
        if getattr(self, "simulator", None) is None:
            self.simulator = self.init_simulator()

    def clone(self, index: int):
        w = object.__new__(type(self))
        w.seed = self.seed * 100_003 + index
        SimWorld.__init__(w, self.full_action_space, self.grayscale)
        return w

    def generate_initial_state(self):
        self.cur_state = self.simulator.reset()

    def get_legal_actions(self):
        return self.simulator.action_space

    def get_action_space_size(self):
        return len(self.simulator.actions)

    def get_observation_space_shape(self):
        return tuple(self.simulator.env.state_shape())

    def is_final(self):
        return self.simulator.terminated

    def step(self, action):
        next_state, reward = self.simulator(action)
        self.cur_state = next_state
        return next_state, reward

    def train_mode(self):
        self.reset_simulator()

    def eval_mode(self, no_human_render=False):
        self.reset_simulator()

    def get_env_type(self):
        return "minatar"


class MinAtarBreakout(MinAtarWorld):
    game = "breakout"
