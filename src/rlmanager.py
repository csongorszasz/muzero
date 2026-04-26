from .simworld.simworld import SimWorld
from .abstractstatemanager.abstractstatemanager import AbstractStateManager
from .mumcts import MuMcts
from .episode.episodebuffer import EpisodeBuffer, Episode
from loguru import logger

class RlManager:
    """Reinforcement Learning Manager.
    
    Works almost exclusively with game states except when providing u-MCTS with a root abstract state.
    """

    def __init__(self, simworld: SimWorld, asm: AbstractStateManager):
        self.simworld = simworld
        self.asm = asm

    def run_episodes(self, training_interval, n_episodes, n_steps, n_tree_searches, max_search_depth, action_set, minibatch_size, look_back=3):
        eb = EpisodeBuffer()
        self.simworld.generate_initial_state()

        # TODO: episode loop
        for i in range(n_episodes):
            epidata = Episode()
            real_states = [None] * (look_back+1)
            for k in range(n_steps):
                for q in range(min(k+1, look_back+1)):
                    real_states[look_back-1-q] = self.simworld.map_history[k-q][0]
                abs_state = self.asm.represent(real_states)
            # mumcts = MuMcts()

            eb.append(epidata)
            if i % training_interval == 0:
                # do_bptt_training()
                ...
    
    def act(self, episodes: int, random_policy: bool):
        # TODO REMOVE and only keep `run_episodes`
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

        