from .simworld import SimWorld
import gymnasium as gym

class Pong(SimWorld):
    def __init__(self, render_human):
        super().__init__(render_human)

    def _init_sim(self):
        self._terminated = False # has the agent reached a goal state
        self._truncated = False # has the episode ended prematurely (e.g.: time limit reached)
        self._info = None # auxiliary info about the current state
        self._history = [] # caching of mapping results (next_state, reward) tuples
        return gym.make(
            'ALE/Pong-v5',
            mode=0,
            difficulty=0,
            frameskip=1,
            repeat_action_probability=0.0,
            full_action_space=False, # TODO: is MuZero aware of the set of legal actions?
            render_mode="human" if self.render_human else "rgb_array",
        )

    def generate_initial_state(self):
        self._terminated = False
        self._truncated = False
        self._info = None
        self._history = []
        
        obs, self._info = self.sim.reset()
        return obs

    def get_legal_actions(self):
        return self.sim.action_space

    def policy(self, state):
        # TODO: replace random policy
        return self.get_legal_actions().sample()

    def is_final(self):
        return self._terminated or self._truncated

    def value(self, state):
        raise NotImplementedError

    def step(self, action):
        obs, reward, self._terminated, self._truncated, self._info = self.sim(action)
        self._history.append((obs, reward))
        return obs, reward

