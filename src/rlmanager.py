from .simworld.simworld import SimWorld
from .abstractstatemanager.abstractstatemanager import AbstractStateManager
from .mcts import Mcts
from .episode.episodebuffer import EpisodeBuffer, Episode
import jax 
import time

class RlManager:
    """Reinforcement Learning Manager.
    
    Works almost exclusively with game states except when providing u-MCTS with a root abstract state.
    """

    def __init__(self, simworld: SimWorld, asm: AbstractStateManager):
        self.simworld = simworld
        self.asm = asm

    def train(self, training_interval, n_episodes, n_steps, n_tree_searches, max_search_depth, action_set, minibatch_size):
        """Runs the episode loop in training mode."""
        self.simworld.train_mode()

        mcts = Mcts()
        eb = EpisodeBuffer()
        state_history = [None] * (self.asm.look_back+1) # None = blank state
        action_history = [None] * (self.asm.look_back+1) # None = no-op
        for episode_nr in range(n_episodes):
            self.simworld.generate_initial_state()
            epidata = Episode()
            for k in range(n_steps):
                
                # shift history to the left
                for j in range(self.asm.look_back):
                    state_history[j] = state_history[j+1]
                    action_history[j] = action_history[j+1]
                # add new event to history
                state_history[self.asm.look_back] = self.simworld.cur_state
                action_history[self.asm.look_back] = ...
                abs_state = self.asm.do_representation(state_history, action_history=action_history)

                # intialize u-Tree root with `abs_state` [while maintaining existing subtree of `abs_state`]
                ...
                for m in range(n_tree_searches):
                    # select
                    ...
                    # expand
                    ...
                    # backup
                    ...
                
                # get normalized policy pi_k of u-Tree across all arcs emanating from root
                policy = ...

                # get value of root node
                root_value = ...

                # sample action from policy pi_k
                action = ...

                # simulate one game step using sampled action
                cur_state = self.simworld.cur_state
                next_state, reward = ...
                ...

                epidata.append(cur_state, action, policy, root_value, reward)
            
            eb.append(epidata)

            if episode_nr % training_interval == 0:
                # do_bptt_training()
                ...
    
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

        