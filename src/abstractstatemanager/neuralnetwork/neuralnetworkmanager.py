from .neuralnetwork import NeuralNetwork
from .flax.scaling import scale, transform
from .flax import get_network_classes
from ...config import NNManagerConfig
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from functools import partial
from pathlib import Path

class _ModelContainer(nnx.Module):
    """Internal container to safely track multiple NNX modules under one graph."""
    def __init__(self, r, d, p):
        self.r = r
        self.d = d
        self.p = p

def _train_step_impl(container, optimizer, history, future_actions, target_policies, target_values, target_rewards, roll_ahead: int, value_loss_weight=1.0):
    """One batched update.

    Shapes (B = batch size, K = roll_ahead, A = number of actions):
        history (B, 96, 96, planes), future_actions (K, B) int, target_policies (K, B, A),
        target_values (K, B), target_rewards (K, B)

    Loss = batch mean of the per-sample sum over unroll steps of the true cross-entropies, each step scaled by 1/K.
    """
    to_bins = jax.vmap(lambda v: transform(scale(v)))  # (B,) scalars -> (B, 601) two-hot targets

    def cross_entropy(target, proba):
        return jnp.mean(-jnp.sum(target * jnp.log(proba + 1e-8), axis=-1))  # sum over bins/actions, mean over batch

    def loss_fn(container, history):
        abs_state = container.r(history)
        abs_state = container.r.postprocess(abs_state)
        p_loss, v_loss, r_loss = 0.0, 0.0, 0.0
        for k in range(roll_ahead):
            abs_state = container.p.preprocess(abs_state)
            policy_logits, value_proba = container.p(abs_state)
            p_loss += cross_entropy(target_policies[k], nnx.softmax(policy_logits)) / roll_ahead
            v_loss += cross_entropy(to_bins(target_values[k]), value_proba) / roll_ahead
            if k < roll_ahead - 1:
                abs_state_action = container.d.preprocess(abs_state, future_actions[k])
                abs_state, reward_proba = container.d(abs_state_action)
                abs_state, _ = container.d.postprocess((abs_state, reward_proba))
                r_loss += cross_entropy(to_bins(target_rewards[k]), reward_proba) / roll_ahead

        total_loss = p_loss + value_loss_weight * v_loss + r_loss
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


_train_step = nnx.jit(_train_step_impl, static_argnames=['roll_ahead'])


@partial(jax.jit, static_argnums=(0, 7))
def _train_steps_scan(graphdef, state, histories, future_actions, target_policies, target_values, target_rewards, roll_ahead, value_loss_weight):
    """M consecutive updates in one compiled call (lax.scan over M pre-sampled batches, each laid out as for
    _train_step with a leading M axis). Same sequence of updates as M _train_step calls; only the per-call
    overhead (graph handling, dispatch, host transfers) is paid once."""
    def body(state, batch):
        container, optimizer = nnx.merge(graphdef, state)
        metrics = _train_step_impl(container, optimizer, *batch, roll_ahead, value_loss_weight)
        _, state = nnx.split((container, optimizer))
        return state, metrics
    return jax.lax.scan(body, state, (histories, future_actions, target_policies, target_values, target_rewards))


class NeuralNetworkManager:
    """Facilitates joint learning of a composite neural network."""

    def __init__(self, representation: NeuralNetwork, dynamics: NeuralNetwork, prediction: NeuralNetwork, optimizer=None, container: _ModelContainer=None, value_loss_weight: float = 1.0):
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
        self.value_loss_weight = value_loss_weight
        self.version = 0  # bumped whenever parameters/batch statistics change (invalidates compiled-inference splits)

    @classmethod
    def from_config(cls, config: NNManagerConfig, action_space_size: int, grayscale: bool, env_type: str):
        rngs = nnx.Rngs(config.rng_seed)
        r, d, p = get_network_classes(env_type)
        if env_type == "minatar":
            size = dict(channels=config.channels, blocks=config.blocks)
            r = r(config.look_back, 4, action_space_size, rngs=rngs, **size)  # 4 object channels per MinAtar frame
            d = d(r, rngs=rngs, **size)
            p = p(r, rngs=rngs, **size)
        else:
            r = r(config.look_back, 1 if grayscale else 3, action_space_size, rngs=rngs)
            d = d(r, rngs=rngs)
            p = p(r, rngs=rngs)
        r.load_params(config.representation)
        d.load_params(config.dynamics)
        p.load_params(config.prediction)

        container = _ModelContainer(r, d, p)
        for _, module in nnx.iter_graph(container):
            if isinstance(module, nnx.BatchNorm):
                module.momentum = config.bn_momentum
        container.eval()  # acting/search use BatchNorm running averages; train_step switches to train mode
        learning_rate = config.learning_rate
        if config.lr_decay_steps:
            learning_rate = optax.exponential_decay(config.learning_rate, transition_steps=config.lr_decay_steps, decay_rate=config.lr_decay_rate)
        optimizer = nnx.Optimizer(container, optax.adamw(learning_rate=learning_rate, weight_decay=config.weight_decay), wrt=nnx.Param)
        return cls(r, d, p, optimizer, container, value_loss_weight=config.value_loss_weight)

    def train_step(self, state_history, action_history, future_actions, target_policies, target_values, target_rewards, roll_ahead: int, prioritized_sampling: bool):
        """One batched update. Every argument except roll_ahead/prioritized_sampling is a list with one entry per sample."""
        history = self.representation.preprocess(state_history, action_history=action_history)  # (B, 96, 96, planes)
        # built on the host with numpy and transferred once per array
        future_actions = np.asarray(future_actions, dtype=np.int32).T                             # (K, B)
        target_policies = np.stack([np.stack([np.asarray(p, dtype=np.float32) for p in sample])
                                    for sample in target_policies], axis=1)                      # (K, B, A)
        target_values = np.asarray(target_values, dtype=np.float32).T                             # (K, B)
        target_rewards = np.asarray(target_rewards, dtype=np.float32).T                           # (K, B)

        self._container.train()  # BatchNorm: batch statistics + running-average updates
        try:
            metrics = _train_step(
                self._container, 
                self.optimizer, 
                history, 
                future_actions, 
                target_policies, 
                target_values, 
                target_rewards, 
                roll_ahead,
                np.float32(self.value_loss_weight),
            )
        finally:
            self._container.eval()
            self.version += 1
        
        return metrics
    
    def _host_batch(self, state_history, action_history, future_actions, target_policies, target_values, target_rewards):
        history = self.representation.preprocess(state_history, action_history=action_history)
        return (history, np.asarray(future_actions, dtype=np.int32).T,
                np.stack([np.stack([np.asarray(p, dtype=np.float32) for p in sample]) for sample in target_policies], axis=1),
                np.asarray(target_values, dtype=np.float32).T, np.asarray(target_rewards, dtype=np.float32).T)

    def train_steps(self, batches, roll_ahead: int):
        """Several consecutive updates in one compiled call. `batches` is a list of (state_history, action_history,
        future_actions, target_policies, target_values, target_rewards) tuples as taken by train_step.
        Returns a list of per-update metric dicts (host floats)."""
        host = [self._host_batch(*b) for b in batches]
        stacked = [np.stack(parts) for parts in zip(*host)]
        self._container.train()
        try:
            graphdef, state = nnx.split((self._container, self.optimizer))
            state, metrics = _train_steps_scan(graphdef, state, *stacked, roll_ahead, np.float32(self.value_loss_weight))
            nnx.update((self._container, self.optimizer), state)
        finally:
            self._container.eval()
            self.version += 1
        metrics = {k: np.asarray(v) for k, v in metrics.items()}
        return [{k: float(v[i]) for k, v in metrics.items()} for i in range(len(batches))]

    def training_start(self, run_dir: Path, weights_old_dir_name: str):
        for module in [self.representation, self.dynamics, self.prediction]:
            module.save_params(run_dir / weights_old_dir_name)

    def training_checkpoint(self, run_dir: Path, weights_new_dir_name: str):
        for module in [self.representation, self.dynamics, self.prediction]:
            module.save_params(run_dir / weights_new_dir_name)

    def training_end(self, run_dir: Path, weights_new_dir_name: str):
        for module in [self.representation, self.dynamics, self.prediction]:
            module.save_params(run_dir / weights_new_dir_name)