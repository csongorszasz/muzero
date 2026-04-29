from flax import nnx
from ..neuralnetwork import NeuralNetwork
from .representation import Representation
import jax.numpy as jnp

class Prediction(nnx.Module, NeuralNetwork):
    """A prediction network implementation crafted for Atari 2600 environments."""
    def __init__(self, representation: Representation, rngs: nnx.Rngs):
        super().__init__()

        self.n_input_planes = representation.n_output_planes

        self.conv1 = nnx.Conv(self.n_input_planes, 2, (1,1), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(2, rngs=rngs)
        self.fc1 = nnx.Linear(72, representation.action_space_size, rngs=rngs)

        self.conv2 = nnx.Conv(self.n_input_planes, 1, (1,1), 1, padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(1, rngs=rngs)
        self.fc2 = nnx.Linear(36, 256, rngs=rngs)
        self.fc3 = nnx.Linear(256, 1, rngs=rngs)

    def __call__(self, x):
        """Returns policy logits and the value of the abstract state.
        
        Args:
            x: (batch_size, 6, 6, input_planes) - an abstract state representation
                
                input_planes = output planes of the representation network
        """
        policy = nnx.relu(self.bn1(self.conv1(x)))
        policy = policy.reshape((policy.shape[0], -1))
        policy = self.fc1(policy)
        value = nnx.relu(self.bn2(self.conv2(x)))
        value = value.reshape((value.shape[0], -1))
        value = nnx.relu(self.fc2(value))
        value = nnx.tanh(self.fc3(value))
        return policy, value

    def save_params(self):
        raise NotImplementedError

    def load_params(self, path=None):
        raise NotImplementedError

    def preprocess(self, x):
        if len(x.shape) == 3:
            return jnp.expand_dims(x, 0) # add batch dimension
        return x

    def postprocess(self, y):
        """Converts logits to probabilities and leaves the value unchanged.
        
        Args:
            y: (policy, value)=(vector of logits, scalar)

        Returns:
            policy, value: (vector of probabilities, unchanged)
        """
        policy, value = y
        return nnx.softmax(policy), value