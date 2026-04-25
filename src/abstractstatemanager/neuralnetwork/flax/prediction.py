from flax import nnx
from .resblock import ResBlock

class Prediction(nnx.Module):
    """A prediction network implementation crafted for Atari 2600 environments."""
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        self.conv1 = nnx.Conv(3, 256, (3,3), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(256, rngs=rngs)
        self.res = nnx.List([
            ResBlock(256, 256) for _ in range(15)
        ])
        
        self.conv2 = nnx.Conv(256, 256, (3,3), 1, padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(256, rngs=rngs)
        self.conv3 = nnx.Conv(256, 1, (1,1), 1, padding="SAME", rngs=rngs)

        self.conv4 = nnx.Conv(256, 1, (1,1), 1, padding="SAME", rngs=rngs)
        self.bn3 = nnx.BatchNorm(256, rngs=rngs)
        self.fc1 = nnx.Linear(9216, 256, rngs=rngs)
        self.fc2 = nnx.Linear(256, 1, rngs=rngs)

    def __call__(self, x):
        x = nnx.relu(self.bn1(self.conv1(x))) # 6x6x256
        x = self.res(x)
        policy = self.conv3(nnx.relu(self.bn2(self.conv2(x)))) # 6x6x1
        value = nnx.relu(self.bn3(self.conv4(x)))
        value = nnx.tanh(self.fc2(nnx.relu(self.fc1(value))))
        return policy, value