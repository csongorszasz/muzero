from flax import nnx
from functools import partial
from ..resblock import ResBlock
from ..flaxnn import FlaxNN
import jax.numpy as jnp
import jax

class Representation(FlaxNN):
    """A representation network implementation crafted for Atari 2600 environments."""

    def __init__(self, look_back: int, color_channels: int, action_space_size: int, rngs: nnx.Rngs):
        super().__init__()

        self.look_back = look_back
        self.color_channels = color_channels
        self.action_space_size = action_space_size

        self.n_input_planes = (self.look_back+1) * color_channels + (self.look_back+1)
        self.n_output_planes = 2*self.n_input_planes

        self.conv1 = nnx.Conv(self.n_input_planes, self.n_input_planes, (3,3), 2, padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(self.n_input_planes, self.n_output_planes, (3,3), 2, padding="SAME", rngs=rngs)
        self.res1 = nnx.List([ResBlock(self.n_input_planes, self.n_input_planes, rngs=rngs) for _ in range(2)])
        self.res2 = nnx.List([ResBlock(self.n_output_planes, self.n_output_planes, rngs=rngs) for _ in range(3)])
        self.res3 = nnx.List([ResBlock(self.n_output_planes, self.n_output_planes, rngs=rngs) for _ in range(3)])
        self.avg_pool = partial(nnx.avg_pool, window_shape=(2,2), strides=(2,2), padding="SAME")

        self.blank_state = jnp.zeros((96, 96, self.color_channels), dtype=jnp.float32)

    def __call__(self, x):
        """Returns an abstract state representation of the input.
        
        Args:
            x: (batch_size, 96, 96, input_planes)

                input_planes = ('look_back+1' * 'color_channels' history frames + 'look_back+1' actions) of resolution 96x96
        """
        x = nnx.relu(self.conv1(x)) # 48x48
        for r in self.res1:
            x = r(x)
        x = nnx.relu(self.conv2(x)) # 24x24
        for r in self.res2:
            x = r(x)
        x = self.avg_pool(x) # 12x12
        for r in self.res3:
            x = r(x)
        x = self.avg_pool(x) # 6x6
        return x

    def preprocess(self, state_history, action_history):
        """Concatenates the state and action history into a single tensor that can be fed into the representation network.
        
        Args:
            state_history: list of most recent states in shape. Each state is a 96x96 resolution frame, with pixel values scaled between [0,1]. `None` states are blank states, which should be replaced with zero-arrays. Can be passed as a batch.
            action_history: list of most recent actions, that led to the states in `state_history`. Each action is an integer. `None` actions are no-ops, which should be replaced with the corresponding action. Can be passed as a batch.
        """
        if isinstance(state_history[0], list):
            # TODO parallelize
            batch_size = len(state_history)
            return jnp.stack([self._preprocess_one(state_history[i], action_history[i]) for i in range(batch_size)], axis=0)
        return self._preprocess_one(state_history, action_history)
    
    def _preprocess_one(self, state_history, action_history):
        state_history_filled = [self.blank_state if s is None else s for s in state_history]
        states = jnp.array(state_history_filled)
        F, H, W, C = states.shape
        states = jnp.permute_dims(states, (1, 2, 0, 3)) # (F,H,W,C) -> (H,W,F,C)
        states = jnp.reshape(states, (H, W, F*C)) # stacked frames
        action_history_filled = [0 if a is None else a for a in action_history]
        actions = jnp.stack([jnp.zeros((H, W), dtype=jnp.float32) + a/self.action_space_size for a in action_history_filled], axis=-1) # stacked bias planes
        x = jnp.concatenate((states, actions), axis=-1)
        return x

    def postprocess(self, y):
        """Scales values to [0,1] per channel, over the spatial axes (H,W).

        Works for both (H,W,C) and (B,H,W,C) inputs, matching Dynamics.postprocess.
        """
        min_ = jnp.min(y, axis=(-3,-2), keepdims=True)
        maxs_ = jnp.max(y, axis=(-3,-2), keepdims=True)
        y = (y - min_) / (maxs_ - min_ + 1e-8)
        return y