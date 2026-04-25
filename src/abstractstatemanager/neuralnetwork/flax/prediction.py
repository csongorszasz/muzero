from flax import nnx
from .resblock import ResBlock
from ..neuralnetwork import NeuralNetwork

class Prediction(nnx.Module, NeuralNetwork):
    """A prediction network implementation crafted for Atari 2600 environments."""
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        self.conv1 = nnx.Conv(3, 256, (3,3), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(256, rngs=rngs)
        self.res = nnx.List([ResBlock(256, 256, rngs=rngs) for _ in range(15)])
        
        self.conv2 = nnx.Conv(256, 256, (3,3), 1, padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(256, rngs=rngs)
        self.conv3 = nnx.Conv(256, 1, (1,1), 1, padding="SAME", rngs=rngs)

        self.conv4 = nnx.Conv(256, 1, (1,1), 1, padding="SAME", rngs=rngs)
        self.bn3 = nnx.BatchNorm(1, rngs=rngs)
        self.fc1 = nnx.Linear(36, 256, rngs=rngs)
        self.fc2 = nnx.Linear(256, 1, rngs=rngs)

    def __call__(self, x):
        x = nnx.relu(self.bn1(self.conv1(x))) # 6x6x256
        for r in self.res:
            x = r(x)
        policy = self.conv3(nnx.relu(self.bn2(self.conv2(x)))) # 6x6x1
        value = nnx.relu(self.bn3(self.conv4(x))) # 6x6x1
        value = value.reshape((value.shape[0], -1)) # flatten
        value = nnx.tanh(self.fc2(nnx.relu(self.fc1(value)))) # scalar
        return policy, value

    def save_params(self):
        raise NotImplementedError

    def load_params(self, path=None):
        raise NotImplementedError

    def preprocess(self, x):
        raise NotImplementedError

    def postprocess(self, y):
        raise NotImplementedError