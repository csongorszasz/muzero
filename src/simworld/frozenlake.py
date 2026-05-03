from .simworld import SimWorld
from .simulator.gymsimulator import GymSimulator

class FrozenLake(SimWorld):
    def init_simulator(self, **kwargs):
        id = "FrozenLake-v1"
        simulator_kwargs = dict(
            desc=None,
            map_name="4x4",
            is_slippery=False,
            success_rate=1.0/3.0,
            reward_schedule=(1, 0, 0),
            render_mode="rgb_array", # "human" | "rgb_array" | "ansi"
        )
        for key, value in kwargs.items():
            simulator_kwargs[key] = value
        return GymSimulator(id, **simulator_kwargs)

    def generate_initial_state(self):
        obs, self.info = self.simulator.reset()
        self.cur_state = obs

    def get_legal_actions(self):
        return self.simulator.action_space

    def is_final(self):
        return self.simulator.terminated or self.simulator.truncated

    def step(self, action):
        next_state, reward, self.simulator.terminated, self.simulator.truncated, self.info = self.simulator(action)
        # self.map_history.append((self.cur_state, action, next_state, reward))
        self.cur_state = next_state
        return next_state, reward

    def train_mode(self, no_human_render):
        self.reset_simulator(render_mode="rgb_array")

    def eval_mode(self, no_human_render=False):
        if no_human_render:
            self.reset_simulator(render_mode="rgb_array")
        else:
            self.reset_simulator(render_mode="human")

    def get_action_space_size(self):
        return self.simulator.action_space.n

    def get_observation_space_shape(self):
        return self.simulator.observation_space.shape

    def get_env_type(self):
        return "frozenlake"