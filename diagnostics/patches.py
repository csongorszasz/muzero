"""Harness-only counterfactual patches: each fixes exactly one suspected bug at runtime.

Used only for A/B runs to test causality. The repo's source files are never modified.
"""
import functools
import numpy as np
import jax
import jax.numpy as jnp

from src.mcts.mcts import Mcts
from src.rlmanager import RlManager
from src.episode.episode import Episode
from src.abstractstatemanager.abstractstatemanager import AbstractStateManager
from src.abstractstatemanager.neuralnetwork.flax.atari.representation import Representation


def patch_qreward(ctx):
    """Bug 1: edge Q must be r(edge) + γ·G(below), not G(below)."""
    def backprop(self, node, goal_node, rewards, discount):
        # rewards = [r_1..r_k, v_leaf] below `node` (same convention as the original)
        G = 0.0
        factor = 1.0
        for i in range(len(rewards) - 1):
            G += factor * rewards[i]
            factor *= discount
        G += factor * rewards[-1]
        while node.id != goal_node.id:
            edge = self.get_edge(node, node.parent)
            G = self.reward[edge] + discount * G
            self.q_value[edge] = (self.visit_count[edge] * self.q_value[edge] + G) / (self.visit_count[edge] + 1)
            self.update_min_max_q_value(self.q_value[edge])
            self.visit_count[edge] += 1
            node = node.parent
    Mcts.backprop = backprop


class _SplittingKey:
    """Descriptor: every read of `obj.rngkey` returns a fresh subkey."""
    def __set_name__(self, owner, name):
        self.slot = "_" + name + "_state"

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        key, sub = jax.random.split(getattr(obj, self.slot))
        setattr(obj, self.slot, key)
        return sub

    def __set__(self, obj, value):
        setattr(obj, self.slot, value)


def patch_rng(ctx):
    """Bug 2: split the PRNG key on every use (RlManager action sampling, Mcts noise/random child)."""
    seed = ctx["seed"]
    RlManager.rngkey = _SplittingKey()
    RlManager.rngkey.__set_name__(RlManager, "rngkey")
    Mcts.rngkey = _SplittingKey()
    Mcts.rngkey.__set_name__(Mcts, "rngkey")
    orig_init = RlManager.__init__

    @functools.wraps(orig_init)
    def init(self, simworld, asm):
        orig_init(self, simworld, asm)
        self.rngkey = jax.random.PRNGKey(seed)
    RlManager.__init__ = init


def patch_minmax(ctx):
    """Bug 4: reset min/max Q statistics with every new tree."""
    orig = Mcts.init_root

    @functools.wraps(orig)
    def init_root(self, value):
        self.min_q_value = jnp.inf
        self.max_q_value = -jnp.inf
        return orig(self, value)
    Mcts.init_root = init_root


def patch_reprnorm(ctx):
    """Bug 5: min-max normalise over spatial axes also for unbatched (H,W,C) representation outputs."""
    def postprocess(self, y):
        axes = (0, 1) if y.ndim == 3 else (1, 2)
        mn = jnp.min(y, axis=axes, keepdims=True)
        mx = jnp.max(y, axis=axes, keepdims=True)
        return (y - mn) / (mx - mn + 1e-8)
    Representation.postprocess = postprocess


def patch_history(ctx):
    """Bug 6: blank out the acting-time history at the start of each episode (in place)."""
    flag = {"new": False}
    world_cls = ctx["world_cls"]
    orig_gis = world_cls.generate_initial_state

    @functools.wraps(orig_gis)
    def gis(self):
        flag["new"] = True
        return orig_gis(self)
    world_cls.generate_initial_state = gis

    orig_rep = AbstractStateManager.do_representation

    @functools.wraps(orig_rep)
    def do_rep(self, state_history, action_history=None):
        if flag["new"]:
            flag["new"] = False
            for i in range(len(state_history) - 1):
                state_history[i] = None
            if action_history is not None:
                for i in range(len(action_history)):
                    action_history[i] = None
        return orig_rep(self, state_history, action_history=action_history)
    AbstractStateManager.do_representation = do_rep


def patch_valuetarget(ctx, n=5):
    """Bug 7: value targets = n-step return  Σγ^i r_{t+i} + γ^n v_{t+n}  (v=0 past episode end)."""
    gamma = ctx["discount"]
    orig = Episode.sample_training_data

    @functools.wraps(orig)
    def sample(self, look_back, roll_ahead, prioritized, alpha=1):
        out = list(orig(self, look_back, roll_ahead, prioritized, alpha))
        # recover state_idx from the returned future_actions slice: re-derive by matching identity
        # (cheaper: re-implement idx search). Find start index whose action slice and policy objects match.
        pol = out[3]
        start = next(i for i in range(self.length) if self.policies[i] is pol[0])
        vals = []
        for k in range(roll_ahead):
            t = start + k
            G, f = 0.0, 1.0
            for i in range(n):
                if t + i >= self.length:
                    break
                G += f * self.rewards[t + i]
                f *= gamma
            else:
                if t + n < self.length:
                    G += f * float(self.values[t + n])
            vals.append(G)
        out[4] = vals
        return tuple(out)
    Episode.sample_training_data = sample


def patch_unvisited(ctx):
    """Unvisited edges: MuZero scores their value term as 0 (the bottom of the normalised range);
    the repo normalises their placeholder q_value=0.0 against the tree's min/max instead."""
    def _tree_policy(self, state):
        best, best_a = -jnp.inf, -1
        N = sum(self.visit_count[(state.id, b)] for b in range(self.action_space_size))
        for a in range(self.action_space_size):
            e = (state.id, a)
            v = self.normalize_q_value(self.q_value[e]) if self.visit_count[e] > 0 else 0.0
            u = self.proba[e] * jnp.sqrt(N) / (1 + self.visit_count[e]) * (self.c1 + jnp.log((N + self.c2 + 1) / self.c2))
            if v + u > best:
                best, best_a = v + u, a
        return best_a
    Mcts._tree_policy = _tree_policy


def patch_zeroinit(ctx):
    """Zero the last linear layer of the value and reward heads, so an untrained net predicts
    a uniform 601-bin distribution (expected value 0) instead of values of magnitude ~10-100."""
    from src.abstractstatemanager.neuralnetwork.neuralnetworkmanager import NeuralNetworkManager
    orig = NeuralNetworkManager.from_config.__func__

    def from_config(cls, *a, **k):
        nm = orig(cls, *a, **k)
        for lin in (nm.prediction.fc2, nm.dynamics.fc1):
            lin.kernel.value = jnp.zeros_like(lin.kernel.value)
            lin.bias.value = jnp.zeros_like(lin.bias.value)
        return nm
    NeuralNetworkManager.from_config = classmethod(from_config)


def patch_losssum(ctx):
    """Loss = true cross-entropies (sum over the 601 bins / over actions) instead of jnp.mean over
    them, so value/reward gradients are not ~200x weaker than policy gradients in shared layers.
    Otherwise a line-by-line copy of neuralnetworkmanager._train_step."""
    from src.abstractstatemanager.neuralnetwork import neuralnetworkmanager as nm
    from src.abstractstatemanager.neuralnetwork.flax.scaling import scale, transform
    from flax import nnx

    @nnx.jit(static_argnames=['roll_ahead'])
    def _train_step(container, optimizer, history, future_actions, target_policies, target_values, target_rewards, roll_ahead):
        def loss_fn(container, history):
            pred_policies, pred_values, pred_rewards = [], [], []
            abs_state = container.r(history)
            abs_state = container.r.postprocess(abs_state)
            for k in range(roll_ahead):
                abs_state = container.p.preprocess(abs_state)
                policy, value_proba = container.p(abs_state)
                policy = nnx.softmax(policy)
                pred_policies.append(policy.squeeze())
                pred_values.append(value_proba.squeeze())
                if k < roll_ahead - 1:
                    abs_state_action = container.d.preprocess(abs_state, future_actions[k])
                    abs_state, reward_proba = container.d(abs_state_action)
                    abs_state, _ = container.d.postprocess((abs_state, reward_proba))
                    pred_rewards.append(reward_proba.squeeze())
            p_loss, v_loss, r_loss = 0.0, 0.0, 0.0
            steps = len(pred_policies)
            for k in range(steps):
                p_loss += -jnp.sum(target_policies[k] * jnp.log(pred_policies[k] + 1e-8)) / steps
                v_loss += -jnp.sum(transform(scale(target_values[k])) * jnp.log(pred_values[k] + 1e-8)) / steps
                if k < len(pred_rewards):
                    r_loss += -jnp.sum(transform(scale(target_rewards[k])) * jnp.log(pred_rewards[k] + 1e-8)) / steps
            total = p_loss + v_loss + r_loss
            return total, {"loss/total": total, "loss/policy": p_loss, "loss/value": v_loss, "loss/reward": r_loss}
        (loss, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(container, history)
        optimizer.update(container, grads)
        return metrics
    nm._train_step = _train_step


PATCHES = dict(qreward=patch_qreward, rng=patch_rng, minmax=patch_minmax, reprnorm=patch_reprnorm,
               history=patch_history, valuetarget=patch_valuetarget,
               unvisited=patch_unvisited, zeroinit=patch_zeroinit, losssum=patch_losssum)


def apply(names, ctx):
    for n in names:
        PATCHES[n](ctx)
