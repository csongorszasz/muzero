import numpy as np

class Episode:
    def __init__(self):
        """
        Attributes:
            states: states visited
            actions: actions[i] is the action taken in states[i]
            policies: policies[i] is the policy recommendation for states[i]
            values: values[i] is the value estimate for states[i]
            rewards: rewards[i] is the immediate return for taking actions[i] in states[i]
        """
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

    def sample_training_data(self, look_back: int, roll_ahead: int, prioritized: bool, alpha=1):
        """Returns a random training sample from the episode, in the form of a tuple (state_history, action_history, future_actions, policies, values, rewards). For atari, prioritized sampling is used instead of uniform.
        
        - action_history[i] is the action taken to get to state_history[i]
        
        - future_actions[i] is the action taken in state_history[i]
        """
        if self.length < roll_ahead:
            raise ValueError("Episode is too short to sample a training chunk with the given roll_ahead.")
        
        if prioritized:
            # inefficient PER implementation
            value_return_diffs = [np.abs(self.values[i] - self._n_step_return(i)) for i in range(self.length - roll_ahead)]
            sampling_probas = (np.array(value_return_diffs) ** alpha) / (np.sum(np.array(value_return_diffs) ** alpha) + 1e-8)
            self.PER_probas = sampling_probas
            print("PER probabilities:", sampling_probas)
        else:
            sampling_probas = None

        state_idx = np.random.choice(self.length - roll_ahead, p=sampling_probas)
        state_history = [None] * (look_back + 1)
        action_history = [None] * (look_back + 1)
        for i in range(look_back + 1):
            idx = state_idx - look_back + i
            if idx >= 0:
                state_history[i] = self.states[idx]
                if idx > 0:
                    action_history[i] = self.actions[idx-1]
        future_actions = self.actions[state_idx : state_idx + roll_ahead]
        policies = self.policies[state_idx : state_idx + roll_ahead]
        values = self.values[state_idx : state_idx + roll_ahead]
        rewards = self.rewards[state_idx : state_idx + roll_ahead]
        return state_history, action_history, future_actions, policies, values, rewards

    def _n_step_return(self, start_idx, steps=10, discount=0.997):
        """Returns the n-step return starting from start_idx."""
        G = 0.0
        factor = 1.0
        for i in range(steps):
            if start_idx + i >= self.length:
                break
            G += factor * self.rewards[start_idx + i]
            factor *= discount
        return G