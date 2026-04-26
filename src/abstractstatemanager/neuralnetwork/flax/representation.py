from flax import nnx
from functools import partial
from .resblock import ResBlock
from ..neuralnetwork import NeuralNetwork

class Representation(nnx.Module, NeuralNetwork):
    """A representation network implementation crafted for Atari 2600 environments."""
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        self.conv1 = nnx.Conv(128, 128, (3,3), 2, padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(128, 256, (3,3), 2, padding="SAME", rngs=rngs)
        self.res1 = nnx.List([ResBlock(128, 128, rngs=rngs) for _ in range(2)])
        self.res2 = nnx.List([ResBlock(256, 256, rngs=rngs) for _ in range(3)])
        self.res3 = nnx.List([ResBlock(256, 256, rngs=rngs) for _ in range(3)])
        self.avg_pool = partial(nnx.avg_pool, window_shape=(2,2), strides=(2,2), padding="SAME")

    def __call__(self, x):
        """
        Args:
            x: 96x96x128 (32 RGB history frames + 32 actions of resolution 96x96)
        """
        x = nnx.relu(self.conv1(x)) # 48x48x128
        for r in self.res1:
            x = r(x)
        x = nnx.relu(self.conv2(x)) # 24x24x256
        for r in self.res2:
            x = r(x)
        x = self.avg_pool(x) # 12x12x256
        for r in self.res3:
            x = r(x)
        x = self.avg_pool(x) # 6x6x256
        return x

    def save_params(self):
        raise NotImplementedError

    def load_params(self, path=None):
        raise NotImplementedError

    def preprocess(self, state_history, action_history):
        """
        Args:
            state_history: list of most recent states. Each state is a 210x160 RGB frame.
            action_history: list of most recent actions, that led to the states in `state_history`. Each action is an integer.
        """
        # take 210x160 RGB frames and downsample to 96x96, then concatenate with action planes
        #TODO: continue from here
        raise NotImplementedError

    def postprocess(self, y):
        raise NotImplementedError