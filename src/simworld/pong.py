from .simworld import SimWorld
from .simulator.gymsimulator import GymSimulator

class Pong(SimWorld):
    def __init__(self):
        super().__init__(
            GymSimulator(
                "ALE/Pong-v5",
                mode=0,
                difficulty=0,
                frameskip=1,
                repeat_action_probability=0.0,
                full_action_space=False, # TODO: is MuZero aware of the set of legal actions?
                render_mode="human" if self.render_human else "rgb_array",
            )
        )      

    def generate_initial_state(self):
        self.sim.reinit()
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

