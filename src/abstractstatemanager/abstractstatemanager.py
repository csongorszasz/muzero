from ..config import NNManagerConfig
from .neuralnetwork import NeuralNetworkManager
from typing import Optional
from pathlib import Path
from functools import partial
import jax
import numpy as np
from flax import nnx


# Compiled inference. Modules are passed as (graphdef, state) so that a call costs one jax.jit dispatch;
# graphdefs are static (they only change when BatchNorm switches between train/eval mode).
@partial(jax.jit, static_argnums=(0,))
def _representation(gr, sr, x):
    r = nnx.merge(gr, sr)
    return r.postprocess(r(x))


@partial(jax.jit, static_argnums=(0,))
def _dynamics(gd, sd, abs_state, action):
    d = nnx.merge(gd, sd)
    y_raw = d(d.preprocess(abs_state, action))
    return d.postprocess(y_raw), y_raw[1]


@partial(jax.jit, static_argnums=(0,))
def _prediction(gp, sp, abs_state):
    p = nnx.merge(gp, sp)
    y_raw = p(p.preprocess(abs_state))
    return p.postprocess(y_raw), y_raw[1]


@partial(jax.jit, static_argnums=(0, 2))
def _initial_inference(gr, sr, gp, sp, x):
    """observation planes (B,H,W,planes) -> hidden state, policy probabilities, value."""
    r, p = nnx.merge(gr, sr), nnx.merge(gp, sp)
    hidden = r.postprocess(r(x))
    policy, value = p.postprocess(p(p.preprocess(hidden)))
    return hidden, policy, value


@partial(jax.jit, static_argnums=(0, 2))
def _recurrent_inference(gd, sd, gp, sp, hidden, actions):
    """hidden states (B,...) and actions (B,) -> next hidden state, reward, policy probabilities, value."""
    d, p = nnx.merge(gd, sd), nnx.merge(gp, sp)
    next_hidden, reward = d.postprocess(d(d.preprocess(hidden, actions)))
    policy, value = p.postprocess(p(p.preprocess(next_hidden)))
    return next_hidden, reward, policy, value

class AbstractStateManager:
    """Manager for operating in abstract space.
    
    Current mappings are performed via neural networks.
    """

    def __init__(self, env_type: str, action_space_size: int, grayscale: bool, nn_config: Optional[NNManagerConfig] = None):
        if nn_config is None:
            raise ValueError("Must provide a NNManagerConfig config to use an AbstractStateManager.")
        
        self.action_space_size = action_space_size
        self.nnmanager = NeuralNetworkManager.from_config(nn_config, action_space_size, grayscale, env_type)
        self._split_version = None

    def _modules(self):
        """(graphdef, state) of representation, dynamics, prediction; re-split after every training update."""
        version = self.nnmanager.version
        if self._split_version != version:
            nn = self.nnmanager
            self._split = tuple(nnx.split(m) for m in (nn.representation, nn.dynamics, nn.prediction))
            self._split_version = version
        return self._split

    def initial_inference(self, state_histories, action_histories):
        """Batched root inference for B real histories. Returns numpy (hidden (B,...), policy (B,A), value (B,))."""
        x = self.nnmanager.representation.preprocess_batch(state_histories, action_histories)
        (gr, sr), _, (gp, sp) = self._modules()
        hidden, policy, value = _initial_inference(gr, sr, gp, sp, x)
        return np.asarray(hidden), np.asarray(policy), np.asarray(value)

    def recurrent_inference(self, hidden, actions):
        """Batched dynamics + prediction. Returns numpy (next hidden, reward (B,), policy (B,A), value (B,))."""
        _, (gd, sd), (gp, sp) = self._modules()
        out = _recurrent_inference(gd, sd, gp, sp, np.asarray(hidden), np.asarray(actions, dtype=np.int32))
        return tuple(np.asarray(o) for o in out)

    @property    
    def look_back(self):
        return self.nnmanager.representation.look_back
    
    def do_representation(self, state_history, action_history=None):
        """

        Args:
            state_history: list of the last q+1 states (q being the look back). Can be passed as a batch.
            action_history: list of the last q+1 actions that led to the states in `state_history`. Optional because not every environment craves to include actions in their history. Can be passed as a batch.

        Returns:
            abs_state: the abstract state representation of the given history

        Includes preprocessing and postprocessing.
        """
        x = self.nnmanager.representation.preprocess(state_history, action_history=action_history)
        (gr, sr), _, _ = self._modules()
        return _representation(gr, sr, x)

    def do_dynamics(self, abs_state, action, training=False):
        """
        
        :param training: if True, return an additional un-postprocessed reward prediction

        Returns:
            state, reward: the next abstract state and immediate reward resulting from taking the given hypothetical action in given abstract state. Can be passed as a batch.

        Includes preprocessing and postprocessing.
        """
        _, (gd, sd), _ = self._modules()
        y_post, raw_reward = _dynamics(gd, sd, abs_state, action)
        if training:
            return y_post[0], y_post[1], raw_reward
        else:
            return y_post

    def do_prediction(self, abs_state, training=False):
        """
        
        :param training: if True, return an additional un-postprocessed value prediction

        Returns:
            policy, value: the policy and value predictions for the given abstract state. Can be passed as a batch.

        Includes preprocessing and postprocessing.
        """
        _, _, (gp, sp) = self._modules()
        y_post, raw_value = _prediction(gp, sp, abs_state)
        if training:
            return y_post[0], y_post[1], raw_value
        else:
            return y_post

    def get_legal_actions(self):
        pass

    def train_step(self, state_history, action_history, future_actions, target_policies, target_values, target_rewards, roll_ahead: int, prioritized_sampling: bool):
        return self.nnmanager.train_step(state_history, action_history, future_actions, target_policies, target_values, target_rewards, roll_ahead, prioritized_sampling)

    def train_steps(self, batches, roll_ahead: int):
        return self.nnmanager.train_steps(batches, roll_ahead)

    def training_start(self, run_dir: Path, weights_old_dir_name: str):
        self.nnmanager.training_start(run_dir, weights_old_dir_name)

    def training_checkpoint(self, run_dir: Path, weights_new_dir_name: str):
        self.nnmanager.training_checkpoint(run_dir, weights_new_dir_name)

    def training_end(self, run_dir: Path, weights_new_dir_name: str):
        self.nnmanager.training_end(run_dir, weights_new_dir_name)