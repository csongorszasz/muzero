from .simworld import SimWorld
from .simulator.gymsimulator import GymSimulator
from gymnasium.wrappers import AtariPreprocessing, ResizeObservation, RescaleObservation, DtypeObservation, GrayscaleObservation
import ale_py
import numpy as np

class Breakout(SimWorld):
    def init_simulator(self, **kwargs):
        id = "ALE/Breakout-v5"
        simulator_kwargs = {
            "mode": 0,
            "difficulty": 0,
            "frameskip": 1,
            "repeat_action_probability": 0.0,
            "full_action_space": self.full_action_space,
            "render_mode": "rgb_array", # "human" | "rgb_array"
        }
        for key, value in kwargs.items():
            simulator_kwargs[key] = value
        sim = GymSimulator(id, **simulator_kwargs)
        # sim.apply(GrayscaleObservation, keep_dim=True)
        # sim.apply(ResizeObservation, shape=(96, 96))
        # sim.apply(DtypeObservation, dtype=np.float32)
        # sim.apply(RescaleObservation, min_obs=0, max_obs=1)
        sim.apply(AtariPreprocessing,
            noop_max = 0,
            frame_skip = 4,
            screen_size = 96,
            terminal_on_life_loss = False,
            grayscale_obs = self.grayscale,
            grayscale_newaxis = self.grayscale,
            scale_obs = True,
        )
        return sim

    def generate_initial_state(self):
        obs, self.info = self.simulator.reset()
        self.cur_state = obs

    def get_legal_actions(self):
        return self.simulator.action_space
    
    def get_action_space_size(self):
        return self.simulator.action_space.n
    
    def get_observation_space_shape(self):
        raise self.simulator.observation_space.shape
    
    def is_final(self):
        return self.simulator.terminated or self.simulator.truncated

    def step(self, action):
        next_state, reward, self.simulator.terminated, self.simulator.truncated, self.info = self.simulator(action)
        # self.map_history.append((self.cur_state, action, next_state, reward)) # not used
        self.cur_state = next_state
        return next_state, reward

    def train_mode(self):
        self.reset_simulator(render_mode="rgb_array")

    def eval_mode(self, no_human_render=False):
        if no_human_render:
            self.reset_simulator(render_mode="rgb_array")
        else:
            self.reset_simulator(render_mode="human")

    def get_env_type(self):
        return "atari"