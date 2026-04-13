import numpy as np

class Episode:
    def __init__(self):
        self.states = []
        self.actions = []
        self.policies = []
        self.values = []
        self.rewards = []

    @property
    def length(self):
        return len(self.states)
    
    def append(self, state, action, policy, value, reward):
        self.states.append(state)
        self.actions.append(action)
        self.policies.append(policy)
        self.values.append(value)
        self.rewards.append(reward)

    def sample_chunk(self):
        """Returns a random chunk of the episode in the form of a tuple (state, action, policy, value, reward)."""
        idx = np.random.randint(0, self.length)
        return self.states[idx], self.actions[idx], self.policies[idx], self.values[idx], self.rewards[idx]