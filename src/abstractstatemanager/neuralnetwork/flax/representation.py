from flax import nnx
from functools import partial
from .resblock import ResBlock
from ..neuralnetwork import NeuralNetwork
import jax.numpy as jnp
import jax

class Representation(nnx.Module, NeuralNetwork):
    LOOK_BACK = 31
    ACTION_SPACE_SIZE = 18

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
        """Concatenates the state and action history into a single tensor that can be fed into the representation network.
        
        Args:
            state_history: list of most recent states in shape. Each state is a 96x96 RGB frame, with pixel values scaled between [0,1]. `None` states are blank states, which should be replaced with zero-arrays.
            action_history: list of most recent actions, that led to the states in `state_history`. Each action is an integer. `None` actions are no-ops, which should be replaced with the corresponding action.
        """
        blank_state = jnp.zeros((96, 96, 3), dtype=jnp.float32)
        state_history_filled = [blank_state if s is None else s for s in state_history]
        states = jnp.array(state_history_filled)
        F, H, W, C = states.shape
        states = jnp.permute_dims(states, (1, 2, 0, 3)) # (F,H,W,C) -> (H,W,F,C)
        states = jnp.reshape(states, (H, W, F*C)) # stacked frames
        action_history_filled = [0 if a is None else a for a in action_history]
        actions = jnp.stack([jnp.zeros((H, W), dtype=jnp.float32) + a/self.ACTION_SPACE_SIZE for a in action_history_filled], axis=-1) # stacked bias planes
        x = jnp.concatenate((states, actions), axis=-1)
        return x

    def postprocess(self, y):
        raise NotImplementedError