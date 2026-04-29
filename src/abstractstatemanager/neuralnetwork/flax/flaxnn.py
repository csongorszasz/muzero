from ..neuralnetwork import NeuralNetwork
from flax import nnx, serialization

class FlaxNN(nnx.Module, NeuralNetwork):
    def save_params(self, path):
        state = nnx.state(self)
        bytes_data = serialization.to_bytes(state)
        with open(path, 'wb') as f:
            f.write(bytes_data)

    def load_params(self, path):
        with open(path, 'rb') as f:
            bytes_data = f.read()
        state = nnx.state(self)
        state = serialization.from_bytes(state, bytes_data)
        nnx.update(self, state)