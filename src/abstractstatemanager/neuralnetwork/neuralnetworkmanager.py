from .neuralnetwork import NeuralNetwork
from .flax import Representation, Dynamics, Prediction
from ...config import NNManagerConfig
from flax import nnx
import jax.numpy as jnp
import optax
from .flax.scaling import scale, transform

class NeuralNetworkManager:
    """Facilitates joint learning of a composite neural network."""

    def __init__(self, representation: NeuralNetwork, dynamics: NeuralNetwork, prediction: NeuralNetwork, optimizer=None):
        """
        Args:
            representation: maps a sequence of game states to an abstract state
            dynamics: maps an abstract state and action to next abstract state and reward
            prediction: maps an abstract state to policy and value
            optimizer: the optimizer to use for training the networks
        """
        self.representation = representation
        self.dynamics = dynamics
        self.prediction = prediction
        self.optimizer = optimizer

    @classmethod
    def from_config(cls, config: NNManagerConfig, action_space_size: int, grayscale: bool):
        rngs = nnx.Rngs(config.rng_seed)
        r = Representation(config.look_back, 1 if grayscale else 3, action_space_size, rngs=rngs)
        d = Dynamics(r, rngs=rngs)
        p = Prediction(r, rngs=rngs)
        # TODO load params from file

        optimizer = nnx.Optimizer((r, d, p), optax.adam(learning_rate=3e-4))
        return cls(r, d, p, optimizer)
    
    def compute_loss_and_update(self, roll_ahead_fn, target_policies, target_values, target_rewards, prioritized_sampling):
        def loss_fn(r, d, p):
            pred_policies, pred_values, pred_rewards = roll_ahead_fn()
            loss = 0.0
            for k in range(len(pred_policies)):
                loss += jnp.mean((target_policies[k] * jnp.log(pred_policies[k] + 1e-8)))
                loss += jnp.mean((transform(scale(target_values[k])) * jnp.log(pred_values[k] + 1e-8)))
                loss += jnp.mean((transform(scale(target_rewards[k])) * jnp.log(pred_rewards[k] + 1e-8)))
            return loss

        loss, grads = nnx.value_and_grad(loss_fn)(
            self.representation, self.dynamics, self.prediction
        )
        
        self.optimizer.update(grads)
        
        return loss