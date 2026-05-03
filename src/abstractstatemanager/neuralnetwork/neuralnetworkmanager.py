from .neuralnetwork import NeuralNetwork
from .flax.scaling import scale, transform
from .flax import get_network_classes
from ...config import NNManagerConfig
from flax import nnx
import jax
import jax.numpy as jnp
import optax
from pathlib import Path

class _ModelContainer(nnx.Module):
    """Internal container to safely track multiple NNX modules under one graph."""
    def __init__(self, r, d, p):
        self.r = r
        self.d = d
        self.p = p

@nnx.jit(static_argnames=['roll_ahead'])
def _train_step(container, optimizer, history, future_actions, target_policies, target_values, target_rewards, roll_ahead: int):
    def loss_fn(container, history):
        pred_policies, pred_values, pred_rewards = [], [], []
        abs_state = container.r(history)
        abs_state = container.r.postprocess(abs_state)
        for k in range(roll_ahead):
            abs_state = container.p.preprocess(abs_state)
            policy, value_proba = container.p(abs_state)
            policy = nnx.softmax(policy)
            pred_policies.append(policy.squeeze())
            pred_values.append(value_proba.squeeze())
            if k < roll_ahead - 1:
                next_action = future_actions[k]
                abs_state_action = container.d.preprocess(abs_state, next_action)
                abs_state, reward_proba = container.d(abs_state_action)
                abs_state, _ = container.d.postprocess((abs_state, reward_proba))
                pred_rewards.append(reward_proba.squeeze())
        
        p_loss, v_loss, r_loss = 0.0, 0.0, 0.0
        steps = len(pred_policies)
        for k in range(steps):
            p_loss += -jnp.mean((target_policies[k] * jnp.log(pred_policies[k] + 1e-8))) / steps
            v_loss += -jnp.mean((transform(scale(target_values[k])) * jnp.log(pred_values[k] + 1e-8))) / steps
            if k < len(pred_rewards):
                r_loss += -jnp.mean((transform(scale(target_rewards[k])) * jnp.log(pred_rewards[k] + 1e-8))) / steps
        
        total_loss = p_loss + v_loss + r_loss
        metrics = {
            "loss/total": total_loss,
            "loss/policy": p_loss,
            "loss/value": v_loss,
            "loss/reward": r_loss
        }

        return total_loss, metrics

    (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(container, history)
    optimizer.update(container, grads)
    return metrics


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
    def from_config(cls, config: NNManagerConfig, action_space_size: int, grayscale: bool, env_type: str):
        rngs = nnx.Rngs(config.rng_seed)
        r, d, p = get_network_classes(env_type)
        r = r(config.look_back, 1 if grayscale else 3, action_space_size, rngs=rngs)
        d = d(r, rngs=rngs)
        p = p(r, rngs=rngs)
        r.load_params(config.representation)
        d.load_params(config.dynamics)
        p.load_params(config.prediction)

        container = _ModelContainer(r, d, p)
        optimizer = nnx.Optimizer(container, optax.adamw(learning_rate=3e-4, weight_decay=1e-4), wrt=nnx.Param)
        return cls(r, d, p, optimizer, container)

    def train_step(self, state_history, action_history, future_actions, target_policies, target_values, target_rewards, roll_ahead: int, prioritized_sampling: bool):
        history = self.representation.preprocess(state_history, action_history=action_history)
        
        metrics = _train_step(
            self._container, 
            self.optimizer, 
            history, 
            future_actions, 
            target_policies, 
            target_values, 
            target_rewards, 
            roll_ahead
        )
        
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