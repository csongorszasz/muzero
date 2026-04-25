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
        
        rngs = nnx.Rngs(rng_seed)
        self.nnmanager = NeuralNetworkManager(
            Representation(rngs=rngs),
            Dynamics(rngs=rngs),
            Prediction(rngs=rngs)
        )
        # TODO load params from file
    
    def do_representation(self, state_sequence):
        x = self.nnmanager.representation.preprocess(state_sequence)
        y = self.nnmanager.representation(x)
        y_post = self.nnmanager.representation.postprocess(y)
        return y_post

    def do_dynamics(self, abs_state, action):
        pass

    def do_prediction(self, abs_state):
        return self.nnmanager.prediction(abs_state)

    def get_legal_actions(self):
        pass