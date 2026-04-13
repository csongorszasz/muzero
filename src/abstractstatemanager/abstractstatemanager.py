from .neuralnetwork.neuralnetworkmanager import NeuralNetworkManager

class AbstractStateManager:
    def __init__(self, nnmanager: NeuralNetworkManager):
        self.nnmanager = nnmanager
    
    def represent(self, state_sequence):
        pass

    def dynamics(self, abs_state, action):
        pass

    def predict(self, abs_state):
        pass

    def get_legal_actions(self):
        pass