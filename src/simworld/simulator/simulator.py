from abc import ABC, abstractmethod

class Simulator(ABC):
    """Base class for environment simulator.
    
    Maps `(current_state, action) -> (next_state, reward)`.

    E.g.: Gymnasium based, MuJoCo based, custom environment, etc.
    """

    @abstractmethod
    def __call__(self, action):
        """Returns (next_state, reward)."""
        pass
    

