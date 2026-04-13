from .simulator import Simulator
import gymnasium as gym

class GymSimulator(Simulator):
    """Simulator that uses the Gymnasium API."""

    def __init__(self, id, **kwargs):
        super().__init__()
        self._instance = gym.make(id, **kwargs)
        
        self.terminated = False # has the agent reached a goal state
        self.truncated = False # has the episode ended prematurely (e.g.: time limit reached)
        self.info = None # auxiliary info about the current state
        self.history = [] # caching of mapping results (next_state, reward) tuples

    def reinit(self):
        self.sim.terminated = False
        self.sim.truncated = False
        self.sim.info = None
        self.sim.history = []

    def __call__(self, action):
        return self._instance.step(action)
        

