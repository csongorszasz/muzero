from .abstractstatemanager.neuralnetwork.neuralnetworkmanager import NeuralNetworkManager

class MuMcts:
    """MuZero Monte Carlo Tree Search.
    
    Acts as a standard MCTS, only in abstract state space.
    """

    def __init__(self, nnmanager: NeuralNetworkManager):
        self.nnmanager = nnmanager

    def search_leaf(self):
        """Uses the tree policy to get to a leaf node."""
        pass

    def expand(self, leaf):
        pass

    def rollout(self, child):
        """Rollout from given child to expanded leaf node."""
        pass

    def backprop(self, final):
        """Backpropagate final-state evaluations back to the tree root."""
        pass

    def update_visit_counts(self):
        pass

    def update_q_values(self):
        pass

    def __call__(self):
        """Returns a policy and an evaluation of the root."""
        pass