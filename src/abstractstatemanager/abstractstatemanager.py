from ..config import NNManagerConfig
from .neuralnetwork import NeuralNetworkManager, Representation, Dynamics, Prediction
from typing import Optional
from flax import nnx

class AbstractStateManager:
    """Manager for operating in abstract space.
    
    Current mappings are performed via neural networks.
    """

    def __init__(self, nn_config: Optional[NNManagerConfig] = None, rng_seed=0):
        if nn_config is None:
            raise ValueError("Must provide a NNManagerConfig config to use an AbstractStateManager.")
        
        self._look_back = 5 # number of history timesteps for representation function input

        rngs = nnx.Rngs(rng_seed)
        # TODO: instantiate NNs via the config object to enable flexibility between different types of simworlds, like switching from atari to chess
        #       (the 3 NNs for chess slightly differ from those made for atari due to differing ways of representing state and action)
        self.nnmanager = NeuralNetworkManager(
            Representation(rngs=rngs),
            Dynamics(rngs=rngs),
            Prediction(rngs=rngs)
        )
        # TODO load params from file
    
    @property
    def look_back(self):
        return self._look_back
    
    def do_representation(self, state_history, action_history=None):
        """

        Args:
            state_history: list of the last q+1 actions (q being the look back).
            action_history: list of the last q+1 actions that led to the states in `state_history`. Optional because not every environment craves to include actions in their history.

        Returns:
            abs_state: the abstract state representation of the given history

        Includes preprocessing and postprocessing steps.
        """
        x = self.nnmanager.representation.preprocess(state_history, action_history=action_history)
        y = self.nnmanager.representation(x)
        return self.nnmanager.representation.postprocess(y)

    def do_dynamics(self, abs_state, action):
        pass

    def do_prediction(self, abs_state):
        """
        
        Returns:
            policy, value: the policy and value predictions for the given abstract state

        Does not include preprocessing and postprocessing steps for the prediction function. They can be performed separately by the caller.
        """
        return self.nnmanager.prediction(abs_state)

    def get_legal_actions(self):
        pass