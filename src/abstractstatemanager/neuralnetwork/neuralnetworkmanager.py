from .neuralnetwork import NeuralNetwork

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

    def train(self, minibatch):
        pass
