from flax import nnx
from ..neuralnetwork import NeuralNetwork

class Dynamics(nnx.Module, NeuralNetwork):
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        
    def __call__(self, x):
        pass

    def save_params(self):
        raise NotImplementedError

    def load_params(self, path=None):
        raise NotImplementedError

    def preprocess(self, x):
        raise NotImplementedError

    def postprocess(self, y):
        raise NotImplementedError