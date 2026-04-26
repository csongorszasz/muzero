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
        
    def reset(self):
        self.terminated = False
        self.truncated = False
        self.info = None
        self.history = []
        return self._instance.reset()

    def __call__(self, action):
        return self._instance.step(action)
        
    @property
    def action_space(self):
        return self._instance.action_space
    
    @property
    def instance(self):
        return self._instance
    
    def apply(self, wrapper, **kwargs):
        self._instance = wrapper(self._instance, **kwargs)