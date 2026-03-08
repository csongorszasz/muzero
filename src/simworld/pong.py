from .simworld import SimWorld
import gymnasium as gym

class Pong(SimWorld):
    def __init__(self, train):
        super().__init__(train)

    def _init_sim(self):
        return gym.make(
            'ALE/Pong-v5',
            mode=0,
            difficulty=0,
            frameskip=1,
            repeat_action_probability=0.0,
            full_action_space=False, # TODO: is MuZero aware of the set of legal actions?
            render_mode="human" if self.train else "rgb_array",
        )

    def generate_initial_state(self):
        raise NotImplementedError

    def get_legal_actions(state):
        raise NotImplementedError

    def policy(state):
        raise NotImplementedError

    def is_final(state):
        raise NotImplementedError

    def value(state):
        raise NotImplementedError

    def step(self, current_state, action):
        raise NotImplementedError


    