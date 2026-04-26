from abc import abstractmethod, ABC
from .simulator.simulator import Simulator

class SimWorld(ABC):
    """Base class for a simulated world.
    
    Includes an environment simulator.

    May recognize goal states.
    
    Caches mappings in a mapping history.
    """
    registry = {}

    def __init__(self):
        super().__init__()
        self.simulator = self.init_simulator()
        self.map_history = list() # list of (state, action, new_state, reward)
        self.cur_state = None

    def __init_subclass__(cls):
        """Registers a subclass in the registry."""
        super().__init_subclass__()
        cls.registry[cls.__name__] = cls

    @classmethod
    def load(cls, sim_id: str):
        return cls.registry[sim_id]()
    
    @abstractmethod
    def init_simulator(self, **kwargs) -> Simulator:
        pass

    def reset_simulator(self, **kwargs):
        self.simulator = self.init_simulator(**kwargs)

    @abstractmethod
    def generate_initial_state(self):
        pass

    @abstractmethod
    def get_legal_actions(self):
        """Returns the set of legal actions that can be taken from the current state."""
        pass

    @abstractmethod
    def policy(self, state, random=False):
        """Returns one optimal action or a probability distribution over actions."""
        pass
    
    @abstractmethod
    def is_final(self):
        """Returns whether the current state is a final state."""
        pass

    @abstractmethod
    def value(self, state):
        """Returns the expected reward achievable from the current state until the end of the episode."""
        pass

    @abstractmethod
    def step(self, action):
        """Returns the next state and reward. For non-deterministic environments, this may return a distribution over next states and rewards."""
        pass

    @abstractmethod
    def train_mode(self):
        """Puts the environment in training mode, if applicable."""
        pass

    @abstractmethod
    def eval_mode(self):
        """Puts the environment in evaluation mode, if applicable."""
        pass