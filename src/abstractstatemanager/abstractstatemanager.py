from ..config import NNManagerConfig
from .neuralnetwork import NeuralNetworkManager
from typing import Optional
from pathlib import Path

class AbstractStateManager:
    """Manager for operating in abstract space.
    
    Current mappings are performed via neural networks.
    """

    def __init__(self, action_space_size: int, grayscale: bool, nn_config: Optional[NNManagerConfig] = None):
        if nn_config is None:
            raise ValueError("Must provide a NNManagerConfig config to use an AbstractStateManager.")
        
        self.action_space_size = action_space_size
        self.nnmanager = NeuralNetworkManager.from_config(nn_config, action_space_size, grayscale)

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
        y = self.nnmanager.representation(x)
        y = self.nnmanager.representation.postprocess(y)
        return y

    def do_dynamics(self, abs_state, action, training=False):
        """
        
        :param training: if True, return an additional un-postprocessed reward prediction

        Returns:
            state, reward: the next abstract state and immediate reward resulting from taking the given hypothetical action in given abstract state. Can be passed as a batch.

        Includes preprocessing and postprocessing.
        """
        x = self.nnmanager.dynamics.preprocess(abs_state, action)
        y_raw = self.nnmanager.dynamics(x)
        y_post = self.nnmanager.dynamics.postprocess(y_raw)
        if training:
            return y_post[0], y_post[1], y_raw[1]
        else:
            return y_post

    def do_prediction(self, abs_state, training=False):
        """
        
        :param training: if True, return an additional un-postprocessed value prediction

        Returns:
            policy, value: the policy and value predictions for the given abstract state. Can be passed as a batch.

        Includes preprocessing and postprocessing.
        """
        x = self.nnmanager.prediction.preprocess(abs_state)
        y_raw = self.nnmanager.prediction(x)
        y_post = self.nnmanager.prediction.postprocess(y_raw)
        if training:
            return y_post[0], y_post[1], y_raw[1]
        else:
            return y_post

    def get_legal_actions(self):
        pass

    def train_step(self, state_history, action_history, future_actions, target_policies, target_values, target_rewards, roll_ahead: int, prioritized_sampling: bool):
        def do_roll_ahead():
            pred_policies, pred_values, pred_rewards = [], [], []
            abs_state = self.do_representation(state_history, action_history=action_history)
            for k in range(roll_ahead):
                policy, _, value_proba = self.do_prediction(abs_state, training=True)
                pred_policies.append(policy.squeeze())
                pred_values.append(value_proba.squeeze())
                if k < roll_ahead - 1:
                    next_action = future_actions[k]
                    abs_state, _, reward_proba = self.do_dynamics(abs_state, next_action, training=True)
                    pred_rewards.append(reward_proba.squeeze())
            return pred_policies, pred_values, pred_rewards
        
        metrics = self.nnmanager.compute_loss_and_update(
            roll_ahead_fn=do_roll_ahead,
            target_policies=target_policies,
            target_values=target_values,
            target_rewards=target_rewards,
            prioritized_sampling=prioritized_sampling
        )

        return metrics

    def training_start(self, run_dir: Path, weights_old_dir_name: str):
        self.nnmanager.training_start(run_dir, weights_old_dir_name)

    def training_checkpoint(self, run_dir: Path, weights_new_dir_name: str):
        self.nnmanager.training_checkpoint(run_dir, weights_new_dir_name)

    def training_end(self, run_dir: Path, weights_new_dir_name: str):
        self.nnmanager.training_end(run_dir, weights_new_dir_name)