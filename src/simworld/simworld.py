from abc import abstractmethod, ABC

class SimWorld(ABC):
    """Base class for a simulated world.
    
    Performs mapping `(current_state, action) -> (next_state, reward)`
    
    Example usage:
    ```python
    simworld_ = SimWorld.registry[simulator](train=True)
    ```
    """
    registry = {}

    def __init__(self, train: bool):
        """
        Attributes:
            train: whether the SimWorld is used for training or evaluation.
            env: the simulator environment itself
        """
        super().__init__()
        self.train = train
        self.env = self._init_env()

    def __init_subclass__(cls):
        """Registers a subclass in the registry."""
        super().__init_subclass__()
        cls.registry[cls.__name__] = cls

    @abstractmethod
    def _init_env(self):
        """Initializes the environment."""
        pass

    @abstractmethod
    def __call__(self, current_state, action):
        """Returns the next state and reward."""
        pass
