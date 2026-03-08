from .simworld import SimWorld
import gymnasium as gym

class Pong(SimWorld):
    def __init__(self, train):
        super().__init__(train)

    def _init_env(self):
        return gym.make(
            'ALE/Pong-v5',
            mode=0,
            difficulty=0,
            frameskip=1,
            repeat_action_probability=0.0,
            full_action_space=False, # TODO: is MuZero aware of the set of legal actions?
            render_mode="human" if self.train else "rgb_array",
        )
    
    def __call__(self, current_state, action):
        raise NotImplementedError