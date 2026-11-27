from abc import abstractmethod, ABC
from .simulator.simulator import Simulator
import jax
import numpy as np

class SimWorld(ABC):
    """Base class for a simulated world.
    
    Includes an environment simulator.

    May recognize goal states.
    
    Caches mappings in a mapping history.
    """
    registry = {}

    def __init__(self, full_action_space: bool, grayscale: bool):
        super().__init__()
        self.full_action_space = full_action_space
        self.grayscale = grayscale
        self.simulator = self.init_simulator()
        self.map_history = list() # list of (state, action, new_state, reward)
        self.cur_state = None

    def __init_subclass__(cls):
        """Registers a subclass in the registry."""
        super().__init_subclass__()
        cls.registry[cls.__name__] = cls

    @abstractmethod
    def get_env_type(self):
        """E.g.: atari, frozenlake, chess, etc."""
        pass

    @classmethod
    def load(cls, sim_id: str, full_action_space: bool, grayscale: bool):
        return cls.registry[sim_id](full_action_space, grayscale)
    
    @abstractmethod
    def init_simulator(self, **kwargs) -> Simulator:
        pass

    def clone(self, index: int):
        """A fresh, independent instance of this world (used to play several games in parallel).
        `index` distinguishes the copies; subclasses with seeded simulators should derive their seed from it."""
        return type(self)(self.full_action_space, self.grayscale)

    def reset_simulator(self, **kwargs):
        self.simulator = self.init_simulator(**kwargs)

    @abstractmethod
    def generate_initial_state(self):
        pass

    @abstractmethod
    def get_legal_actions(self):
        """Returns the set of legal actions that can be taken from the current state.
        
        Returns:
            An object representing the action space. Must have a `sample()` method.
            The `sample()` method should take an optional `probability` argument, which is a list of probabilities for each action, 
            and return a random action according to the distribution. If `probability` is not provided, it should return a uniformly random action.
        """
        pass

    @abstractmethod
    def get_action_space_size(self):
        pass

    @abstractmethod
    def get_observation_space_shape(self):
        pass

    def policy(self, state, random=False, asm=None):
        """Given a state, returns an action by following some policy.
        
        Args:
            state: can be either of:
                - one single state
                - tuple of (state_history, action_history) where `action[i]` has led to `state[i]`
            random: whether to use a random policy
            asm: AbstractStateManager, mapping state to action by a policy, working in abstract space (e.g.: via neural networks)
        """
        if random:
            return self.get_legal_actions().sample()
        
        if isinstance(state, tuple):
            state_history, action_history = state
            if not isinstance(state_history, list) or not isinstance(action_history, list):
                raise ValueError("state tuple must contain lists (state_history, action_history)")
            if asm is None:
                raise ValueError("ASM (AbstractStateManager) must be provided when state is a tuple of (state_history, action_history)")
            abs_state = asm.do_representation(state_history, action_history=action_history)
            policy, _ = asm.do_prediction(abs_state)
            policy = policy.squeeze() # remove batch dimension if present
            # Cast and re-normalize policy
            policy_array = np.array(policy, dtype=np.float64)
            policy_array = policy_array / policy_array.sum()
            action = self.get_legal_actions().sample(probability=policy_array)
            return action
            
        raise ValueError("Expected state to be either a single state or a tuple of (state_history, action_history).")
    
    def value(self, state):
        """Returns the expected reward achievable from the current state until the end of the episode."""
        # same as policy, but only returns the value prediction instead of the action
        raise NotImplementedError

    @abstractmethod
    def is_final(self):
        """Returns whether the current state is a final state."""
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
    def eval_mode(self, no_human_render=False):
        """Puts the environment in evaluation mode, if applicable.
        
        Args:
            no_human_render: whether to disable human render mode
        """
        pass