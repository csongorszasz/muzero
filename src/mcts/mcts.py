from .node import Node
import math
import numpy as np
import jax
import jax.numpy as jnp
from typing import Any
from collections import deque

class Mcts:
    """Monte Carlo Tree Search.
    
    Acts as a standard MCTS, only in abstract state space.
    """

    def __init__(self, action_space_size: int):
        self.root = None
        self.size = 0
        self.action_space_size = action_space_size

        ### edge statistics (key: (state, action))
        self.visit_count = dict()
        self.q_value = dict()
        self.proba = dict()
        self.reward = dict()
        self.state_transition = dict()

        # min-max values
        self.min_q_value = math.inf
        self.max_q_value = -math.inf

        # pUCT constants
        self.c1 = 1.25
        self.c2 = 19652

    def init_root(self, value):
        """Initializes the tree root as an abstract state, having no children.
        
        Differing from regular MCTS, the root is always initialized with no children, assuming no reusable subtree from previous tree searches.
        Since the number of states is infinite in abstract space, state repetition is impossible. 
        The root abstract state must be a novel state that has not yet been visited in the current simulation rounds.
        
        One good reason being that the root internal state is a representation of real states, but the rest of the nodes are
        all created via transitioning in hidden space. They are no longer connected to the real environment, so they cannot 
        possibly form the next root of the tree which would be connected to the real state space.
        """
        # delete existing tree
        self.root = None
        self.size = 0
        self.visit_count.clear()
        self.q_value.clear()
        self.min_q_value = math.inf
        self.max_q_value = -math.inf
        self.proba.clear()
        self.reward.clear()
        self.state_transition.clear()

        self.root = Node(id=self.size, value=value)
        self.size += 1

    def add_leaf(self, new_node_value: Any, parent: Node, action: int, reward, policy_prior):
        """Links a child for `action` below `parent`. With lazy expansion the child's hidden state and the
        edge reward are None until the search first selects the edge (see `expand`)."""
        self.size += 1
        new_node = Node(id=self.size, value=new_node_value, parent=parent, action=action)
        parent.leaf = False
        
        # init edge stats
        edge = (parent.id, action)
        self.visit_count[edge] = 0
        self.q_value[edge] = 0.0
        self.proba[edge] = float(policy_prior[action])
        self.reward[edge] = reward
        self.state_transition[edge] = new_node

    def search_leaf(self):
        """Uses the tree policy to get to a leaf node (a node without children).
        
        Returns: (leaf node, depth)
        """
        cur_node = self.root
        depth = 0
        while not cur_node.leaf:
            action = self._tree_policy(cur_node)
            cur_node = self.state_transition[(cur_node.id, action)]
            depth += 1
        return cur_node, depth

    def _tree_policy(self, state: Node):
        """pUCT: argmax_a  [normalized Q(s,a) if visited else 0]  +  P(s,a)·√N/(1+N(s,a))·(c1 + log((N+c2+1)/c2))."""
        sum_all_visit_counts = 0
        for b in range(self.action_space_size):
            sum_all_visit_counts += self.visit_count[(state.id, b)]
        exploration = math.sqrt(sum_all_visit_counts) * (self.c1 + math.log((sum_all_visit_counts + self.c2 + 1) / self.c2))
        max_action_val = -math.inf
        next_action = -1
        for a in range(self.action_space_size):
            cur_edge = (state.id, a)
            n = self.visit_count[cur_edge]
            value_term = self.normalize_q_value(self.q_value[cur_edge]) if n > 0 else 0.0
            action_val = value_term + self.proba[cur_edge] * exploration / (1 + n)
            if action_val > max_action_val:
                max_action_val = action_val
                next_action = a
        return next_action

    def pending_transition(self, leaf: Node):
        """For a leaf whose hidden state is not computed yet: (parent hidden state, action) to feed the dynamics."""
        return leaf.parent.value, leaf.action

    def expand_with(self, leaf: Node, hidden, reward, policy_prior):
        """Expands `leaf` given its network outputs: stores its hidden state and the reward of the edge into it
        (None for the root) and links one lazy child per action with prior `policy_prior`."""
        leaf.value = hidden
        if reward is not None:
            self.reward[(leaf.parent.id, leaf.action)] = float(reward)
        for action in range(self.action_space_size):
            self.add_leaf(None, leaf, action, None, policy_prior)

    def expand(self, leaf, dynamics_func, prediction_func):
        """Expands leaf with a (lazy) child for every possible action. Returns the leaf's predicted value.

        If the leaf's hidden state is not known yet, it is computed now from its parent with the dynamics
        network (one call for the selected edge instead of one per sibling, as in MuZero).
        """
        reward = None
        hidden = leaf.value
        if hidden is None:
            parent_hidden, action = self.pending_transition(leaf)
            hidden, reward = dynamics_func(parent_hidden, action)
            hidden = hidden.squeeze(axis=0)
            reward = float(reward.squeeze())
        policy_prior, value = prediction_func(hidden)
        self.expand_with(leaf, hidden, reward, np.asarray(policy_prior).reshape(-1))
        return float(np.asarray(value).reshape(-1)[0])

    def rollout(self, node, depth, dynamics_func, prediction_func, rngkey):
        """Performs rollout of a given depth, and returns a list of rewards along the trajectory."""
        state = node.value
        rewards = deque()
        for d in range(depth):
            policy, _ = prediction_func(state)
            policy = policy.squeeze()
            key = jax.random.fold_in(rngkey, d)
            action = jax.random.choice(key, self.action_space_size, p=policy).item()
            state, reward = dynamics_func(state, action)
            state = state.squeeze(axis=0)
            reward = float(reward.squeeze())
            rewards.append(reward)
        _, value = prediction_func(state)
        rewards.append(float(np.asarray(value).reshape(-1)[0]))
        return rewards

    def backprop(self, node, rewards: deque, discount: float):
        """Backpropagate final-state evaluations back to the tree root."""
        if node.parent is None:
            return
        edge = (node.parent.id, node.action)
        rewards.appendleft(self.reward[edge])
        G = 0.0
        factor = 1
        for i in range(len(rewards)-1):
            G += factor * rewards[i]
            factor *= discount
        G += factor * rewards[-1]
        self.q_value[edge] = (self.visit_count[edge] * self.q_value[edge] + G) / (self.visit_count[edge] + 1)
        self.update_min_max_q_value(self.q_value[edge])
        self.visit_count[edge] += 1
        self.backprop(node.parent, rewards, discount)

    def get_edge(self, node, parent):
        return (parent.id, node.action)

    def get_policy_from_root_edge_visit_counts(self):
        policy = [self.visit_count[(self.root.id, a)] for a in range(self.action_space_size)]
        sum_ = sum(policy)
        policy = [p / sum_ for p in policy]
        return np.asarray(policy, dtype=np.float32)  # host array (a jax array here costs a device round trip per element read)
    
    def get_root_value(self, target_policy):
        value = 0.0
        for a in range(self.action_space_size):
            value += float(target_policy[a]) * self.q_value[(self.root.id, a)]
        return value

    def predict(self):
        """Returns the recommended policy and an evaluation of the root."""
        target_policy = self.get_policy_from_root_edge_visit_counts()
        root_value = self.get_root_value(target_policy)
        return target_policy, root_value
    
    def dump_stats(self):
        return {
            "visit_count": self.visit_count,
            "proba": self.proba,
        }

    def add_root_dirichlet_noise(self, alpha: float, epsilon: float, rngkey):
        noise = np.asarray(jax.random.dirichlet(rngkey, alpha=jnp.array([alpha] * self.action_space_size)))
        self.add_root_noise(noise, epsilon)

    def add_root_noise(self, noise, epsilon: float):
        """Mixes a given exploration noise vector (e.g. a Dirichlet sample) into the root priors."""
        for a in range(self.action_space_size):
            edge = (self.root.id, a)
            self.proba[edge] = (1 - epsilon) * self.proba[edge] + epsilon * float(noise[a])

    def update_min_max_q_value(self, q_value):
        self.min_q_value = min(self.min_q_value, q_value)
        self.max_q_value = max(self.max_q_value, q_value)

    def normalize_q_value(self, q_value):
        if self.max_q_value > self.min_q_value:
            return (q_value - self.min_q_value) / (self.max_q_value - self.min_q_value)
        return 0.0
