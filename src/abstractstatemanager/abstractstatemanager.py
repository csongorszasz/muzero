from .neuralnetwork.neuralnetworkmanager import NeuralNetworkManager
from typing import Optional

class AbstractStateManager:
    """Manager for operating in abstract space.
    
    Most common implementation is via neural networks.
    """

    def __init__(self, nnmanager: Optional[NeuralNetworkManager] = None):
        self.nnmanager = nnmanager

        if nnmanager is None:
            raise NotImplementedError
    
    def represent(self, state_sequence):
        pass

    def dynamics(self, abs_state, action):
        pass

    def predict(self, abs_state):
        pass

    def get_legal_actions(self):
        pass