from .simworld.simworld import SimWorld
from .abstractstatemanager.abstractstatemanager import AbstractStateManager
from .abstractstatemanager import scaling
from .mcts.mcts import Mcts
from .episode.episodebuffer import EpisodeBuffer, Episode
import jax 
import jax.numpy as jnp
import time
from .config import TrainingConfig
from tensorboardX import SummaryWriter
import os
from pathlib import Path
from collections import deque

class RlManager:
    """Reinforcement Learning Manager.
    
    Works almost exclusively with game states except when providing u-MCTS with a root abstract state.
    """

    def __init__(self, simworld: SimWorld, asm: AbstractStateManager):
        self.simworld = simworld
        self.asm = asm

    def train(self, config: TrainingConfig, run_dir: Path, weights_old_dir_name: str, weights_new_dir_name: str):
        """Runs the episode loop in training mode."""
        seed=config.seed
        n_episodes=config.episodes
        n_steps=config.episode_steps
        training_interval=config.training_interval
        prioritized_sampling=config.prioritized_sampling
        roll_ahead=config.roll_ahead
        n_tree_searches=config.mcts_searches
        max_search_depth=config.max_search_depth
        discount=config.discount
        td_steps=config.td_steps
        minibatch_size=config.batch_size

        rngkey = jax.random.key(seed)

        # TODO: PASS RNGKEY
        self.asm.training_start(run_dir, weights_old_dir_name)

        # TODO: PASS RNGKEY
        self.simworld.train_mode()

        mcts = Mcts(self.asm.action_space_size)
        eb = EpisodeBuffer()
        mean_reward = 0
        total_frames = 0
        mean_mcts_depth = 0
        mean_episode_length = 0 

        writer = SummaryWriter(log_dir=run_dir)

        try:

            episode_keys = jax.random.split(rngkey, n_episodes)

            for episode_nr in range(n_episodes):
                print(f"Data generation | Episode [{episode_nr+1}/{n_episodes}]")
                self.simworld.generate_initial_state()
                state_history = [None] * (self.asm.look_back+1) # None = blank state
                action_history = [None] * (self.asm.look_back+1) # None = no-op
                state_history[-1] = self.simworld.cur_state
                epidata = Episode()
                total_episode_reward = 0
                mcts_depths = []
                action_counts = {a: 0 for a in range(self.asm.action_space_size)}
                step_count = n_steps
                start_time = time.time()

                step_keys = jax.random.split(episode_keys[episode_nr], n_steps)
                for k in range(n_steps):
                    print(f"Step [{k+1}/{n_steps}]")
                    if self.simworld.is_final():
                        print(f"Early termination of episode at step {k} (instead of {n_steps})")
                        step_count = k+1
                        break
                    
                    abs_state = self.asm.do_representation(state_history, action_history=action_history)
                    mcts.init_root(abs_state)
                    mcts.expand(mcts.root, self.asm.do_dynamics, self.asm.do_prediction)
                    action_key, noise_key, *tree_search_keys = jax.random.split(step_keys[k], n_tree_searches+2)
                    mcts.add_root_dirichlet_noise(alpha=0.3, epsilon=0.25, rngkey=noise_key)

                    for m in range(n_tree_searches):
                        # print(f"MCTS sim[{m}]")
                        leaf, depth = mcts.search_leaf()
                        # print(f"tree size before expansion: {mcts.size}")
                        value = mcts.expand(leaf, self.asm.do_dynamics, self.asm.do_prediction)
                        # print(f"tree size after expansion: {mcts.size}")
                        rollout_depth = max_search_depth - depth
                        if rollout_depth > 0:
                            rewards = mcts.rollout(leaf, rollout_depth, self.asm.do_dynamics, self.asm.do_prediction, tree_search_keys[m])
                        else:
                            rewards = deque([value])
                        mcts.backprop(leaf, rewards, discount)
                        mcts_depths.append(depth)
                        # print(" depth:", depth)
                    
                    policy, root_value = mcts.predict()
                    action = jax.random.choice(action_key, self.asm.action_space_size, p=policy).item()
                    action_counts[action] += 1
                    cur_state = self.simworld.cur_state
                    next_state, reward = self.simworld.step(action)

                    # shift history to the left
                    for j in range(self.asm.look_back):
                        state_history[j] = state_history[j+1]
                        action_history[j] = action_history[j+1]
                    # save new (state, action_to_state) pair to history
                    state_history[-1] = next_state
                    action_history[-1] = action

                    total_episode_reward += reward
                    epidata.append(cur_state, action, policy, root_value, reward)
                
                end_time = time.time()
                # fps = n_steps / (end_time - start_time)
                mean_reward = (mean_reward * episode_nr + total_episode_reward) / (episode_nr + 1)
                mean_mcts_depth = (mean_mcts_depth * episode_nr + sum(mcts_depths) / len(mcts_depths)) / (episode_nr + 1)
                mean_episode_length = (mean_episode_length * episode_nr + step_count) / (episode_nr + 1)
                total_frames += step_count
                
                writer.add_scalar("episode_reward", total_episode_reward, total_frames)
                writer.add_scalar("mean_reward", mean_reward, total_frames)
                # writer.add_scalar("fps", fps, total_frames)
                writer.add_scalar("mean_mcts_search_depth", mean_mcts_depth, total_frames)
                writer.add_scalar("mean_episode_length(steps)", mean_episode_length, total_frames)
                for a, count in action_counts.items():
                    writer.add_scalar(f"action_distribution/action_{a}", count / step_count, total_frames)
                
                eb.append(epidata)

                if (episode_nr + 1) % training_interval == 0:
                    metrics = self.train_step(eb, roll_ahead, td_steps, discount, minibatch_size, prioritized_sampling)
                    if metrics:
                        for k, v in metrics.items():
                            writer.add_scalar(k, v, total_frames)
                    self.asm.training_checkpoint(run_dir, weights_new_dir_name)

        except KeyboardInterrupt:
            print("Training interrupted by user.")

        writer.close()
        self.asm.training_end(run_dir, weights_new_dir_name)

        return total_frames, mean_reward

    def train_step(self, eb: EpisodeBuffer, roll_ahead: int, td_steps: int, discount: float, minibatch_size: int, prioritized_sampling: bool):
        agg_metrics = {}
        print("Training")
        for m in range(minibatch_size):
            print(f"Minibatch sample [{m+1}/{minibatch_size}]")
            episode = eb.sample_episode()
            state_hist, action_hist, future_actions, target_policies, target_values, target_rewards = episode.sample_training_data(self.asm.look_back, roll_ahead, td_steps, discount, prioritized=prioritized_sampling)
            metrics = self.asm.train_step(state_hist, action_hist, future_actions, target_policies, target_values, target_rewards, roll_ahead, prioritized_sampling)
            
            for k, v in metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + float(v)
                
        return agg_metrics

    def act(self, episodes: int, random_policy: bool, no_human_render: bool):
        """Runs the episode loop in evaluation mode."""
        self.simworld.eval_mode(no_human_render=no_human_render)
        
        mean_reward = 0
        
        
        for e in range(episodes):
            jax.debug.print("Starting episode nr. {e}", e=e)
            self.simworld.generate_initial_state()
            # fresh history every episode
            state_history = [None] * (self.asm.look_back+1) # None = blank state
            action_history = [None] * (self.asm.look_back+1) # None = no-op
            state_history[-1] = self.simworld.cur_state # init history with starting state
            # jax.debug.print("Initial state: {s}", s=self.simworld.cur_state.shape)
            total_episode_reward = 0
            total_steps = 0
            start_time = time.time()
            while not self.simworld.is_final():
                action = self.simworld.policy((state_history, action_history), random=random_policy, asm=self.asm)
                
                next_state, reward = self.simworld.step(action)
                print(f"Step [{total_steps+1}] | Action: {action} | Reward: {reward}")
                # shift history to the left
                for j in range(self.asm.look_back):
                    state_history[j] = state_history[j+1]
                    action_history[j] = action_history[j+1]
                # save new (state, action_to_state) pair to history
                state_history[-1] = next_state
                action_history[-1] = action

                total_episode_reward += reward
                total_steps += 1
            end_time = time.time()
            fps = total_steps / (end_time - start_time)
            mean_reward += total_episode_reward
            jax.debug.print("Episode ended.\nTotal reward: {tr}\nTotal steps: {ts}\nFPS: {fps:.2f}", tr=total_episode_reward, ts=total_steps, fps=fps)
        
        

        mean_reward /= episodes
        jax.debug.print("Mean reward over {episodes} episodes: {mean_reward}", episodes=episodes, mean_reward=mean_reward)

        