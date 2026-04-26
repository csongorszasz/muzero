from .simworld.simworld import SimWorld
from .abstractstatemanager.abstractstatemanager import AbstractStateManager
from .mcts import Mcts
from .episode.episodebuffer import EpisodeBuffer, Episode
from loguru import logger

class RlManager:
    """Reinforcement Learning Manager.
    
    Works almost exclusively with game states except when providing u-MCTS with a root abstract state.
    """

    def __init__(self, simworld: SimWorld, asm: AbstractStateManager):
        self.simworld = simworld
        self.asm = asm

    def train(self, training_interval, n_episodes, n_steps, n_tree_searches, max_search_depth, action_set, minibatch_size, look_back=3):
        self.simworld.train_mode()

        mcts = Mcts()
        eb = EpisodeBuffer()
        state_history = [None] * (look_back+1) # None = blank state
        action_history = [None] * (look_back+1) # None = no-op
        for episode_nr in range(n_episodes):
            self.simworld.generate_initial_state()
            epidata = Episode()
            for k in range(n_steps):
                
                # shift history to the left
                for j in range(look_back):
                    state_history[j] = state_history[j+1]
                    action_history[j] = action_history[j+1]
                # add new event to history
                state_history[look_back] = self.simworld.cur_state
                action_history[look_back] = ...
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
    
    def act(self, episodes: int, random_policy: bool):
        """Plays one episode."""
        self.simworld.eval_mode()
        mean_reward = 0
        for e in range(episodes):
            self.simworld.generate_initial_state()
            total_reward = 0
            while not self.simworld.is_final():
                action = self.simworld.policy(random=random_policy)
                next_state, reward = self.simworld.step(action)
                total_reward += reward
                logger.info(f"action={action}  reward={reward}")
            mean_reward += total_reward
            logger.info("Episode ended")
            logger.info(f"Total reward: {total_reward}")
        mean_reward /= episodes
        logger.info(f"Mean reward over {episodes} episodes: {mean_reward}")

        