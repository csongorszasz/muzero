from ..neuralnetwork import NeuralNetwork
from flax import nnx

class FlaxNN(NeuralNetwork):
    def __init__(self, net: nnx.Module):
        super().__init__()
        self.net = net

    def save_params(self):
        raise NotImplementedError

    def load_params(self, path=None):
        raise NotImplementedError

    def preprocess(self, x):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

    def postprocess(self, y):
        raise NotImplementedError

