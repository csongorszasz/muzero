from .neuralnetwork import NeuralNetwork
from .flax import Representation, Dynamics, Prediction
from ...config import NNManagerConfig
from flax import nnx

class NeuralNetworkManager:
    """Facilitates joint learning of a composite neural network."""

    def __init__(self, representation: NeuralNetwork, dynamics: NeuralNetwork, prediction: NeuralNetwork):
        """
        Args:
            representation: maps a sequence of game states to an abstract state
            dynamics: maps an abstract state and action to next abstract state and reward
            prediction: maps an abstract state to policy and value
        """
        self.representation = representation
        self.dynamics = dynamics
        self.prediction = prediction

    @classmethod
    def from_config(cls, config: NNManagerConfig, action_space_size: int, grayscale: bool):
        rngs = nnx.Rngs(config.rng_seed)
        r = Representation(config.look_back, 1 if grayscale else 3, action_space_size, rngs=rngs)
        d = Dynamics(r, rngs=rngs)
        p = Prediction(r, rngs=rngs)
        # TODO load params from file
        return cls(r, d, p)

    def train(self, minibatch):
        pass
