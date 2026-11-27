from flax import nnx
from .representation import Representation
from ..flaxnn import FlaxNN
from ..resblock import ResBlock
import jax.numpy as jnp
from ..scaling import *

class Dynamics(FlaxNN):
    def __init__(self, representation: Representation, rngs: nnx.Rngs):
        super().__init__()

        self.n_input_state_planes = representation.n_output_planes
        self.n_action_planes = representation.action_space_size
        self.n_input_planes = self.n_input_state_planes + self.n_action_planes

        self.conv1 = nnx.Conv(self.n_input_planes, self.n_input_state_planes, (3,3), 1, padding="SAME", rngs=rngs)
        self.bn1 = nnx.BatchNorm(self.n_input_state_planes, rngs=rngs)
        self.res = nnx.List([ResBlock(self.n_input_state_planes, self.n_input_state_planes, rngs=rngs) for _ in range(16)])

        self.conv2 = nnx.Conv(self.n_input_state_planes, 1, (1,1), 1, padding="SAME", rngs=rngs)
        self.bn2 = nnx.BatchNorm(1, rngs=rngs)
        # zero-init: uniform softmax -> untrained reward prediction is exactly 0
        self.fc1 = nnx.Linear(36, 601, kernel_init=nnx.initializers.zeros_init(), bias_init=nnx.initializers.zeros_init(), rngs=rngs)
        
    def __call__(self, x):
        """
        
        Returns:
            (hidden_state, reward probabilities)
        """
        x = nnx.relu(self.bn1(self.conv1(x)))
        for r in self.res:
            x = r(x)
        state = x
        reward = nnx.relu(self.bn2(self.conv2(x)))
        reward = reward.reshape((reward.shape[0], -1))
        reward = nnx.softmax(self.fc1(reward))
        return state, reward

    def preprocess(self, abs_state, action):
        if abs_state.ndim == 4:
            batch_size = abs_state.shape[0]
            action_planes = jnp.zeros((batch_size, abs_state.shape[1], abs_state.shape[2], self.n_action_planes), dtype=jnp.float32)
            action_planes = action_planes.at[jnp.arange(batch_size), :, :, action].set(1.0)
            return jnp.concatenate([abs_state, action_planes], axis=-1)

        abs_state = jnp.expand_dims(abs_state, 0)
        action_planes = jnp.zeros((1, abs_state.shape[1], abs_state.shape[2], self.n_action_planes), dtype=jnp.float32)
        action_planes = action_planes.at[0, :, :, action].set(1.0)
        return jnp.concatenate([abs_state, action_planes], axis=-1)

    def postprocess(self, y):
        """Scales states values to [0,1]; inverts reward scaling and transformation.
        
        Args:
            y: (state, reward)=(abstract state, scalar)

        Returns:
            state, reward: (abstract state, scalar)
        """
        """"""
        state, reward = y
        min_ = jnp.min(state, axis=(1,2), keepdims=True)
        max_ = jnp.max(state, axis=(1,2), keepdims=True)
        state = (state - min_) / (max_ - min_ + 1e-8)
        reward = invert_scale(invert_transform(reward))
        return state, reward