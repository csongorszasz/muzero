from abc import ABC, abstractmethod

class NeuralNetwork(ABC):
    """Wrapper for any type of neural network implementation (JAX, Flax, PyTorch, etc.)."""

    @abstractmethod
    def save_params(self):
        pass
    
    @abstractmethod
    def load_params(self, path=None):
        pass

    @abstractmethod
    def preprocess(self, x):
        pass
    
    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def postprocess(self, y):
        pass
