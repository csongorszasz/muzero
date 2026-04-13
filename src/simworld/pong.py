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
        obs, self.info = self.sim.reset()
        self.cur_state = obs

    def get_legal_actions(self):
        return self.sim.action_space

    def policy(self, state):
        # TODO: replace random policy with trained policy network, a.k.a. actor
        #       -> policy part of the prediction function
        return self.get_legal_actions().sample()

    def is_final(self):
        return self.sim.terminated or self.sim.truncated

    def value(self, state):
        # TODO: value part of the prediction function
        raise NotImplementedError

    def step(self, action):
        next_state, reward, self.sim.terminated, self.sim.truncated, self.info = self.sim(action)
        self.map_history.append((self.cur_state, action, next_state, reward))
        self.cur_state = next_state
        return next_state, reward
