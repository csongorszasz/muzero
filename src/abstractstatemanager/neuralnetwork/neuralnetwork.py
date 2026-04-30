from abc import ABC, abstractmethod

class NeuralNetwork(ABC):
    """Interface to complement any type of neural network implementation (JAX, PyTorch, etc.)."""

    @abstractmethod
    def save_params(self, path):
        pass
    
    @abstractmethod
    def load_params(self, path):
        pass

    @abstractmethod
    def preprocess(self, x):
        pass
    
    @abstractmethod
    def postprocess(self, y):
        pass
