from .simworld import SimWorld
from .simulator.gymsimulator import GymSimulator
import ale_py

class Breakout(SimWorld):
    def init_simulator(self, **kwargs):
        id = "ALE/Breakout-v5"
        simulator_kwargs = {
            "mode": 0,
            "difficulty": 0,
            "frameskip": 1,
            "repeat_action_probability": 0.0,
            "full_action_space": True,
            "render_mode": "rgb_array", # "human" | "rgb_array"
        }
        for key, value in kwargs.items():
            simulator_kwargs[key] = value
        return GymSimulator(id, **simulator_kwargs)

    def generate_initial_state(self):
        obs, self.info = self.simulator.reset()
        self.cur_state = obs

    def get_legal_actions(self):
        return self.simulator.action_space

    def policy(self, state=None, random=False):
        if random:
            return self.get_legal_actions().sample()
        # TODO: trained policy network, a.k.a. actor
        #       -> policy part of the prediction function
        raise NotImplementedError

    def is_final(self):
        return self.simulator.terminated or self.simulator.truncated

    def value(self, state):
        # TODO: value part of the prediction function
        raise NotImplementedError

    def step(self, action):
        next_state, reward, self.simulator.terminated, self.simulator.truncated, self.info = self.simulator(action)
        self.map_history.append((self.cur_state, action, next_state, reward))
        self.cur_state = next_state
        return next_state, reward

    def train_mode(self):
        self.reset_simulator(render_mode="rgb_array")

    def eval_mode(self):
        self.reset_simulator(render_mode="human")