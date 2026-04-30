from .neuralnetwork import NeuralNetwork
from .flax import Representation, Dynamics, Prediction
from ...config import NNManagerConfig
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from .flax.scaling import scale, transform
from pathlib import Path

class _ModelContainer(nnx.Module):
    """Internal container to safely track multiple NNX modules under one graph."""
    def __init__(self, r, d, p):
        self.r = r
        self.d = d
        self.p = p

class NeuralNetworkManager:
    """Facilitates joint learning of a composite neural network."""

    def __init__(self, representation: NeuralNetwork, dynamics: NeuralNetwork, prediction: NeuralNetwork, optimizer=None, container: _ModelContainer=None):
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
        self._container = container

    @classmethod
    def from_config(cls, config: NNManagerConfig, action_space_size: int, grayscale: bool):
        rngs = nnx.Rngs(config.rng_seed)
        r = Representation(config.look_back, 1 if grayscale else 3, action_space_size, rngs=rngs)
        d = Dynamics(r, rngs=rngs)
        p = Prediction(r, rngs=rngs)
        # TODO load params from file

        container = _ModelContainer(r, d, p)
        optimizer = nnx.Optimizer(container, optax.adamw(learning_rate=3e-4, weight_decay=1e-4), wrt=nnx.Param)
        return cls(r, d, p, optimizer, container)

    def compute_loss_and_update(self, roll_ahead_fn, target_policies, target_values, target_rewards, prioritized_sampling):
        def loss_fn(container):
            orig_r, orig_d, orig_p = self.representation, self.dynamics, self.prediction
            self.representation, self.dynamics, self.prediction = container.r, container.d, container.p

            pred_policies, pred_values, pred_rewards = roll_ahead_fn()

            p_loss, v_loss, r_loss = 0.0, 0.0, 0.0
            steps = len(pred_policies)
            for k in range(steps):
                p_loss += -jnp.mean((target_policies[k] * jnp.log(pred_policies[k] + 1e-8))) / steps
                v_loss += -jnp.mean((transform(scale(target_values[k])) * jnp.log(pred_values[k] + 1e-8))) / steps
                if k < len(pred_rewards):
                    r_loss += -jnp.mean((transform(scale(target_rewards[k])) * jnp.log(pred_rewards[k] + 1e-8))) / steps
            
            self.representation, self.dynamics, self.prediction = orig_r, orig_d, orig_p

            total_loss = p_loss + v_loss + r_loss
            metrics = {
                "loss/total": total_loss,
                "loss/policy": p_loss,
                "loss/value": v_loss,
                "loss/reward": r_loss
            }

            return total_loss, metrics

        (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(self._container)
        
        self.optimizer.update(self._container, grads)
        
        return metrics

    def training_start(self, run_dir: Path, weights_old_dir_name: str):
        for module in [self.representation, self.dynamics, self.prediction]:
            module.save_params(run_dir / weights_old_dir_name)

    def training_checkpoint(self, run_dir: Path, weights_new_dir_name: str):
        for module in [self.representation, self.dynamics, self.prediction]:
            module.save_params(run_dir / weights_new_dir_name)

    def training_end(self, run_dir: Path, weights_new_dir_name: str):
        for module in [self.representation, self.dynamics, self.prediction]:
            module.save_params(run_dir / weights_new_dir_name)