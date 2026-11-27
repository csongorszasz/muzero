"""MuZero networks for MinAtar (10x10 inputs).

Same structure as the Atari networks (ResBlocks, 601-bin value/reward support, zero-initialised value/reward
output layers, per-channel min-max normalised hidden states) but without downsampling: the hidden state keeps
the 10x10 grid. Width (`channels`) and depth (`blocks`) are configurable.
"""
from flax import nnx
import jax.numpy as jnp
from ..resblock import ResBlock
from ..flaxnn import FlaxNN
from ..atari import representation as atari_representation
from ..atari import dynamics as atari_dynamics
from ..atari import prediction as atari_prediction

H = W = 10


class Representation(atari_representation.Representation):
    """(look_back+1) stacked MinAtar frames (4 object channels each) + action bias planes -> hidden state (10,10,channels).

    Pre/postprocessing (history stacking, per-channel min-max normalisation) is inherited from the Atari version.
    """

    def __init__(self, look_back: int, color_channels: int, action_space_size: int, rngs: nnx.Rngs, channels: int = 32, blocks: int = 2):
        FlaxNN.__init__(self)
        self.look_back = look_back
        self.color_channels = color_channels
        self.action_space_size = action_space_size
        self.n_input_planes = (look_back + 1) * color_channels + (look_back + 1)
        self.n_output_planes = channels
        self.conv1 = nnx.Conv(self.n_input_planes, channels, (3, 3), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(channels, rngs=rngs)
        self.res = nnx.List([ResBlock(channels, channels, rngs=rngs) for _ in range(blocks)])
        self.blank_state = jnp.zeros((H, W, color_channels), dtype=jnp.float32)

    def __call__(self, x):
        x = nnx.relu(self.bn1(self.conv1(x)))
        for r in self.res:
            x = r(x)
        return x


class Dynamics(atari_dynamics.Dynamics):
    """(hidden state, one-hot action planes) -> (next hidden state, reward distribution over 601 bins)."""

    def __init__(self, representation: Representation, rngs: nnx.Rngs, channels: int = 32, blocks: int = 2):
        FlaxNN.__init__(self)
        self.n_input_state_planes = representation.n_output_planes
        self.n_action_planes = representation.action_space_size
        self.n_input_planes = self.n_input_state_planes + self.n_action_planes
        self.conv1 = nnx.Conv(self.n_input_planes, self.n_input_state_planes, (3, 3), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(self.n_input_state_planes, rngs=rngs)
        self.res = nnx.List([ResBlock(self.n_input_state_planes, self.n_input_state_planes, rngs=rngs) for _ in range(blocks)])
        self.conv2 = nnx.Conv(self.n_input_state_planes, 1, (1, 1), 1, padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(1, rngs=rngs)
        # zero-init: uniform softmax over the symmetric support -> untrained reward prediction is exactly 0
        self.fc1 = nnx.Linear(H * W, 601, kernel_init=nnx.initializers.zeros_init(), bias_init=nnx.initializers.zeros_init(), rngs=rngs)


class Prediction(atari_prediction.Prediction):
    """hidden state -> (policy logits, value distribution over 601 bins)."""

    def __init__(self, representation: Representation, rngs: nnx.Rngs, channels: int = 32, blocks: int = 2):
        FlaxNN.__init__(self)
        self.n_input_planes = representation.n_output_planes
        self.conv1 = nnx.Conv(self.n_input_planes, 2, (1, 1), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(2, rngs=rngs)
        self.fc1 = nnx.Linear(2 * H * W, representation.action_space_size, rngs=rngs)
        self.conv2 = nnx.Conv(self.n_input_planes, 1, (1, 1), 1, padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(1, rngs=rngs)
        # zero-init: uniform softmax over the symmetric support -> untrained value prediction is exactly 0
        self.fc2 = nnx.Linear(H * W, 601, kernel_init=nnx.initializers.zeros_init(), bias_init=nnx.initializers.zeros_init(), rngs=rngs)
