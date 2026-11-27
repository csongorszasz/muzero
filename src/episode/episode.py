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

    def sample_training_data(self, look_back: int, roll_ahead: int, td_steps: int, discount: float, prioritized: bool, alpha=1):
        """Returns a random training sample from the episode, in the form of a tuple (state_history, action_history, future_actions, policies, values, rewards). For atari, prioritized sampling is used instead of uniform.
        
        - action_history[i] is the action taken to get to state_history[i]
        
        - future_actions[i] is the action taken in state_history[i]

        - values[i] is the n-step return target for state (state_idx + i), see `_n_step_return`

        Every state of the episode can be a starting state. Unroll steps past the end of the episode are
        absorbing states (as in MuZero): random action, value target 0, reward target 0 and an all-zero
        policy target, which contributes nothing to the (summed) policy cross-entropy.
        """
        if self.length == 0:
            raise ValueError("Cannot sample from an empty episode.")
        
        if prioritized:
            # inefficient PER implementation
            value_return_diffs = [np.abs(self.values[i] - self._n_step_return(i, td_steps, discount)) for i in range(self.length)]
            sampling_probas = (np.array(value_return_diffs) ** alpha) / (np.sum(np.array(value_return_diffs) ** alpha) + 1e-8)
            self.PER_probas = sampling_probas
            print("PER probabilities:", sampling_probas)
        else:
            sampling_probas = None

        state_idx = np.random.choice(self.length, p=sampling_probas)
        state_history = [None] * (look_back + 1)
        action_history = [None] * (look_back + 1)
        for i in range(look_back + 1):
            idx = state_idx - look_back + i
            if idx >= 0:
                state_history[i] = self.states[idx]
                if idx > 0:
                    action_history[i] = self.actions[idx-1]
        action_space_size = len(self.policies[0])
        future_actions, policies, values, rewards = [], [], [], []
        for i in range(state_idx, state_idx + roll_ahead):
            if i < self.length:
                future_actions.append(int(self.actions[i]))
                policies.append(self.policies[i])
                values.append(self._n_step_return(i, td_steps, discount))
                rewards.append(float(self.rewards[i]))
            else:  # absorbing state past the end of the episode
                future_actions.append(int(np.random.randint(action_space_size)))
                policies.append(np.zeros(action_space_size, dtype=np.float32))
                values.append(0.0)
                rewards.append(0.0)
        return state_history, action_history, future_actions, policies, values, rewards

    def _n_step_return(self, start_idx, steps, discount):
        """Returns the n-step return (MuZero value target) for state start_idx:

            z = sum_{i<n} discount^i * rewards[start_idx+i]  +  discount^n * values[start_idx+n]

        where values are the search's root values. Past the end of the episode rewards and the
        bootstrap value count as 0 (the episode end is treated as terminal).
        """
        G = 0.0
        factor = 1.0
        for i in range(steps):
            if start_idx + i >= self.length:
                return G
            G += factor * float(self.rewards[start_idx + i])
            factor *= discount
        if start_idx + steps < self.length:
            G += factor * float(self.values[start_idx + steps])
        return G