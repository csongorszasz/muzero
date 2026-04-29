from ..config import NNManagerConfig
from .neuralnetwork import NeuralNetworkManager
from typing import Optional

class AbstractStateManager:
    """Manager for operating in abstract space.
    
    Current mappings are performed via neural networks.
    """

    def __init__(self, action_space_size: int, grayscale: bool, nn_config: Optional[NNManagerConfig] = None):
        if nn_config is None:
            raise ValueError("Must provide a NNManagerConfig config to use an AbstractStateManager.")
        
        self.action_space_size = action_space_size
        self.nnmanager = NeuralNetworkManager.from_config(nn_config, action_space_size, grayscale)

    @property    
    def look_back(self):
        return self.nnmanager.representation.look_back
    
    def do_representation(self, state_history, action_history=None):
        """

        Args:
            state_history: list of the last q+1 states (q being the look back). Can be passed as a batch.
            action_history: list of the last q+1 actions that led to the states in `state_history`. Optional because not every environment craves to include actions in their history. Can be passed as a batch.

        Returns:
            abs_state: the abstract state representation of the given history

        Includes preprocessing. Does not include postprocessing.
        """
        x = self.nnmanager.representation.preprocess(state_history, action_history=action_history)
        y = self.nnmanager.representation(x)
        return y

    def do_dynamics(self, abs_state, action):
        """
        
        Returns:
            state, reward: the next abstract state and immediate reward resulting from taking the given hypothetical action in given abstract state. Can be passed as a batch.

        Includes preprocessing. Does not include postprocessing.
        """
        x = self.nnmanager.dynamics.preprocess(abs_state, action)
        y = self.nnmanager.dynamics(x)
        return y

    def do_prediction(self, abs_state):
        """
        
        Returns:
            policy, value: the policy and value predictions for the given abstract state. Can be passed as a batch.

        Includes preprocessing and postprocessing.
        """
        x = self.nnmanager.prediction.preprocess(abs_state)
        y = self.nnmanager.prediction(x)
        y = self.nnmanager.prediction.postprocess(y)
        return y

    def get_legal_actions(self):
        pass