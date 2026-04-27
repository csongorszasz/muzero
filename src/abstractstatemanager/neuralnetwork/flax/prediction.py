from flax import nnx
from ..neuralnetwork import NeuralNetwork

class Prediction(nnx.Module, NeuralNetwork):
    """A prediction network implementation crafted for Atari 2600 environments."""
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        self.conv1 = nnx.Conv(256, 128, (3,3), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(128, rngs=rngs)
        
        self.conv2 = nnx.Conv(128, 1, (1,1), 1, padding="SAME", rngs=rngs)
        self.fc1 = nnx.Linear(36, 18, rngs=rngs)

        self.conv3 = nnx.Conv(128, 1, (1,1), 1, padding="SAME", rngs=rngs)
        self.fc2 = nnx.Linear(36, 1, rngs=rngs)

    def __call__(self, x):
        """Returns policy logits and the value of the abstract state."""
        x = nnx.relu(self.bn1(self.conv1(x))) # 6x6x128
        policy = nnx.relu(self.conv2(x)) # 6x6x1
        # policy = policy.reshape((policy.shape[0], -1)) # !! THIS SHOULD BE USED WHEN THE 'BATCH' DIMENSION EXISTS !!
        policy = policy.reshape((36,)) # flatten # TODO make BATCH-compatible
        policy = self.fc1(policy)
        value = nnx.relu(self.conv3(x)) # 6x6x1
        # value = value.reshape((value.shape[0], -1)) # flatten # !! THIS SHOULD BE USED WHEN THE 'BATCH' DIMENSION EXISTS !!
        value = value.reshape((36,))
        value = nnx.tanh(self.fc2(value)) # scalar # TODO make BATCH-compatible
        return policy, value

    def save_params(self):
        raise NotImplementedError

    def load_params(self, path=None):
        raise NotImplementedError

    def preprocess(self, x):
        return x # TODO: remove? unnecessary?

    def postprocess(self, y):
        """
        
        Args:
            y: (policy, value)=(vector of logits, scalar)

        Returns:
            policy, value: (vector of probabilities, unchanged)
        """
        policy, value = y
        return nnx.softmax(policy), value