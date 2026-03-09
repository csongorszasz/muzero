from abc import abstractmethod, ABC

class SimWorld(ABC):
    """Base class for a simulated world.
    
    Performs mapping `(current_state, action) -> (next_state, reward)`.
    
    May recognize goal states.
    
    Caches mappings in a mapping history.
    
    Example usage:
    ```python
    simworld_ = SimWorld.registry[simulator_id](train=True)
    ```
    """
    registry = {}

    def __init__(self, render_human: bool):
        """
        Attributes:
            render_human: whether to render the simulator in human readable mode (e.g. a window pops up and shows the game)
            sim: simulator, able to map (current_state, action) to (next_state, reward).
        """
        super().__init__()
        self.render_human = render_human
        self.sim = self._init_sim()

    def __init_subclass__(cls):
        """Registers a subclass in the registry."""
        super().__init_subclass__()
        cls.registry[cls.__name__] = cls

    @abstractmethod
    def _init_sim(self):
        """Initializes the simulator."""
        pass

    @abstractmethod
    def generate_initial_state(self):
        pass

    @abstractmethod
    def get_legal_actions(self):
        """Returns the set of legal actions that can be taken from the current state."""
        pass

    @abstractmethod
    def policy(self, state):
        """Returns one good action to take or a probability distribution over actions."""
        pass
    
    @abstractmethod
    def is_final(self):
        """Returns whether the current state is a final state."""
        pass

    @abstractmethod
    def value(self, state):
        """Returns an evaluation of the state, i.e. the expected reward to receive from the state until the end of the episode."""
        pass

    @abstractmethod
    def step(self, action):
        """Returns the next state and reward. For non-deterministic environments, this may return a distribution over next states and rewards."""
        pass