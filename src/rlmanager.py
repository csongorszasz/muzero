from .simworld.simworld import SimWorld
from .abstractstatemanager.abstractstatemanager import AbstractStateManager
from .abstractstatemanager import scaling
from .mcts.mcts import Mcts
from .episode.episodebuffer import EpisodeBuffer, Episode
import jax 
import jax.numpy as jnp
import time
from .config import TrainingConfig

class RlManager:
    """Reinforcement Learning Manager.
    
    Works almost exclusively with game states except when providing u-MCTS with a root abstract state.
    """

    def __init__(self, simworld: SimWorld, asm: AbstractStateManager):
        self.simworld = simworld
        self.asm = asm

        self.rngkey = jax.random.PRNGKey(0)

    def train(self, config: TrainingConfig):
        """Runs the episode loop in training mode."""
        self.simworld.train_mode()

        n_episodes=config.episodes
        n_steps=config.episode_steps
        training_interval=config.training_interval
        prioritized_sampling=config.prioritized_sampling
        roll_ahead=config.roll_ahead
        n_tree_searches=config.mcts_searches
        max_search_depth=config.max_search_depth
        discount=config.discount
        minibatch_size=config.batch_size

        mcts = Mcts(self.asm.action_space_size, self.rngkey)
        eb = EpisodeBuffer()
        state_history = [None] * (self.asm.look_back+1) # None = blank state
        action_history = [None] * (self.asm.look_back+1) # None = no-op
        mean_reward = 0

        for episode_nr in range(n_episodes):
            jax.debug.print("Episode [{episode_nr}]", episode_nr=episode_nr)
            self.simworld.generate_initial_state()
            state_history[-1] = self.simworld.cur_state
            epidata = Episode()
            total_reward = 0
            start_time = time.time()

            for k in range(n_steps):
                if self.simworld.is_final():
                    jax.debug.print("Early termination of episode at step {k} (instead of {n})", k=k+1, n=n_steps)
                    break
                
                abs_state = self.asm.do_representation(state_history, action_history=action_history)
                mcts.init_root(abs_state)
                for m in range(n_tree_searches):
                    jax.debug.print("MCTS simulation [{s}]", s=m)
                    leaf, depth = mcts.search_leaf()
                    mcts.expand(leaf, self.asm.do_dynamics, self.asm.do_prediction)
                    random_child = mcts.get_random_child(leaf)
                    rewards = mcts.rollout(random_child, max_search_depth - depth, self.asm.do_dynamics, self.asm.do_prediction)
                    mcts.backprop(random_child, mcts.root, rewards, discount)
                
                policy, root_value = mcts.predict()
                action = jax.random.choice(self.rngkey, self.asm.action_space_size, p=policy).item()
                cur_state = self.simworld.cur_state
                next_state, reward = self.simworld.step(action)

                # shift history to the left
                for j in range(self.asm.look_back):
                    state_history[j] = state_history[j+1]
                    action_history[j] = action_history[j+1]
                # save new (state, action_to_state) pair to history
                state_history[-1] = next_state
                action_history[-1] = action

                total_reward += reward
                epidata.append(cur_state, action, policy, root_value, reward)
            
            end_time = time.time()
            fps = n_steps / (end_time - start_time)
            mean_reward = (mean_reward * episode_nr + total_reward) / (episode_nr + 1)
            jax.debug.print("End of episode. [total_reward_episode={tr}|mean_reward_running={mr}|fps={fps:.2f}]", tr=total_reward, mr=mean_reward, fps=fps)
            
            eb.append(epidata)

            if episode_nr % training_interval == 0:
                self.train_step(eb, roll_ahead, minibatch_size, prioritized_sampling)

    def train_step(self, eb: EpisodeBuffer, roll_ahead: int, minibatch_size: int, prioritized_sampling: bool):
        jax.debug.print("Training [roll_ahead={ra}|minibatch_size={mbs}]", ra=roll_ahead, mbs=minibatch_size)
        for m in range(minibatch_size):
            episode = eb.sample_episode()
            state_hist, action_hist, future_actions, target_policies, target_values, target_rewards = episode.sample_training_data(self.asm.look_back, roll_ahead, prioritized=prioritized_sampling)
            loss = self.asm.train_step(state_hist, action_hist, future_actions, target_policies, target_values, target_rewards, roll_ahead, prioritized_sampling)
            jax.debug.print("Minibatch {m}/{mbs} [loss={loss:.4f}]", m=m+1, mbs=minibatch_size, loss=loss)

    def act(self, episodes: int, random_policy: bool, no_human_render: bool):
        """Runs the episode loop in evaluation mode."""
        self.simworld.eval_mode(no_human_render=no_human_render)
        
        state_history = [None] * (self.asm.look_back+1) # None = blank state
        action_history = [None] * (self.asm.look_back+1) # None = no-op
        mean_reward = 0
        
        
        for e in range(episodes):
            jax.debug.print("Starting episode nr. {e}", e=e)
            self.simworld.generate_initial_state()
            state_history[-1] = self.simworld.cur_state # init history with starting state
            # jax.debug.print("Initial state: {s}", s=self.simworld.cur_state.shape)
            total_reward = 0
            total_steps = 0
            start_time = time.time()
            while not self.simworld.is_final():
                action = self.simworld.policy((state_history, action_history), random=random_policy, asm=self.asm)
                
                next_state, reward = self.simworld.step(action)
                # shift history to the left
                for j in range(self.asm.look_back):
                    state_history[j] = state_history[j+1]
                    action_history[j] = action_history[j+1]
                # save new (state, action_to_state) pair to history
                state_history[-1] = next_state
                action_history[-1] = action

                total_reward += reward
                total_steps += 1
            end_time = time.time()
            fps = total_steps / (end_time - start_time)
            mean_reward += total_reward
            jax.debug.print("Episode ended.\nTotal reward: {tr}\nTotal steps: {ts}\nFPS: {fps:.2f}", tr=total_reward, ts=total_steps, fps=fps)
        
        

        mean_reward /= episodes
        jax.debug.print("Mean reward over {episodes} episodes: {mean_reward}", episodes=episodes, mean_reward=mean_reward)

        