"""Observation-only probes.

Every wrapper calls the original method with the original arguments and returns its result
unchanged. No extra network calls are made (BatchNorm in this repo mutates batch stats on every
forward pass, so even an extra "read-only" forward would perturb state); values are captured by
wrapping the function arguments that the repo itself passes around.
"""
import functools
import numpy as np
import jax
from flax import nnx

from src.mcts.mcts import Mcts
from src.rlmanager import RlManager
from src.abstractstatemanager.abstractstatemanager import AbstractStateManager
from src.episode.episode import Episode


def _np(x):
    return np.asarray(jax.device_get(x), dtype=np.float64)


def param_vector(module):
    leaves = jax.tree.leaves(nnx.state(module, nnx.Param))
    return np.concatenate([np.ravel(np.asarray(l)) for l in leaves])


class Recorder:
    def __init__(self):
        self.steps = []         # one dict per environment step (per MCTS tree)
        self.train_samples = [] # one dict per gradient step
        self.rounds = []        # one dict per RlManager.train_step call
        self.episodes = []      # list of (start_step_idx, end_step_idx)
        self._cur = None
        self._ep_start = 0
        self.first_step_inputs = []  # (state_history, action_history) seen by do_representation at episode start
        self._new_episode = False

    def dump(self):
        return dict(steps=self.steps, train_samples=self.train_samples, rounds=self.rounds,
                    episodes=self.episodes, first_step_inputs=self.first_step_inputs)


def install(rec: Recorder):
    # ---- MCTS ---------------------------------------------------------------
    orig_init_root = Mcts.init_root

    @functools.wraps(orig_init_root)
    def init_root(self, value):
        rec._cur = dict(
            root_hidden=_np(value),
            minmax_before=(float(self.min_q_value), float(self.max_q_value)),
            random_child=[], depths=[], leaf_depth=[],
        )
        rec.steps.append(rec._cur)
        return orig_init_root(self, value)

    orig_expand = Mcts.expand

    @functools.wraps(orig_expand)
    def expand(self, leaf, dynamics_func, prediction_func):
        if leaf is not self.root:
            return orig_expand(self, leaf, dynamics_func, prediction_func)
        cap = {"rewards": [], "child_hidden": []}

        def pf(x, *a, **k):
            out = prediction_func(x, *a, **k)
            cap["prior"] = _np(out[0]).ravel()
            cap["value"] = float(_np(out[1]).ravel()[0])
            return out

        def df(x, action, *a, **k):
            out = dynamics_func(x, action, *a, **k)
            cap["rewards"].append(float(_np(out[1]).ravel()[0]))
            cap["child_hidden"].append(_np(out[0])[0])
            return out

        res = orig_expand(self, leaf, df, pf)
        rec._cur.update(root_prior=cap["prior"], root_pred_value=cap["value"],
                        root_pred_rewards=np.array(cap["rewards"]),
                        child_hidden=np.array(cap["child_hidden"]))
        return res

    orig_noise = Mcts.add_root_dirichlet_noise

    @functools.wraps(orig_noise)
    def add_noise(self, alpha, epsilon):
        before = np.array([float(self.proba[(self.root.id, a)]) for a in range(self.action_space_size)])
        res = orig_noise(self, alpha, epsilon)
        after = np.array([float(self.proba[(self.root.id, a)]) for a in range(self.action_space_size)])
        rec._cur.update(prior_before_noise=before, prior_after_noise=after,
                        noise=(after - (1 - epsilon) * before) / epsilon)
        return res

    orig_search = Mcts.search_leaf

    @functools.wraps(orig_search)
    def search_leaf(self):
        leaf, depth = orig_search(self)
        rec._cur["leaf_depth"].append(depth)
        return leaf, depth

    orig_rc = Mcts.get_random_child

    @functools.wraps(orig_rc)
    def get_random_child(self, node):
        child = orig_rc(self, node)
        idx = next(a for a in range(self.action_space_size) if self.state_transition[(node.id, a)] is child)
        rec._cur["random_child"].append(idx)
        return child

    orig_predict = Mcts.predict

    @functools.wraps(orig_predict)
    def predict(self):
        policy, root_value = orig_predict(self)
        A = self.action_space_size
        rec._cur.update(
            visits=np.array([self.visit_count[(self.root.id, a)] for a in range(A)]),
            q_root=np.array([float(self.q_value[(self.root.id, a)]) for a in range(A)]),
            r_root=np.array([float(self.reward[(self.root.id, a)]) for a in range(A)]),
            policy=_np(policy), root_value=float(root_value),
            minmax_after=(float(self.min_q_value), float(self.max_q_value)),
            tree_size=self.size,
        )
        return policy, root_value

    Mcts.init_root, Mcts.expand, Mcts.add_root_dirichlet_noise = init_root, expand, add_noise
    Mcts.search_leaf, Mcts.get_random_child, Mcts.predict = search_leaf, get_random_child, predict

    # ---- Episode data -------------------------------------------------------
    orig_append = Episode.append

    @functools.wraps(orig_append)
    def append(self, state, action, policy, value, reward):
        rec._cur.update(action=int(action), env_reward=float(reward), obs=np.asarray(state, dtype=np.float32))
        return orig_append(self, state, action, policy, value, reward)

    Episode.append = append

    # ---- episode boundaries + acting-time history --------------------------
    orig_rep = AbstractStateManager.do_representation

    @functools.wraps(orig_rep)
    def do_representation(self, state_history, action_history=None):
        if rec._new_episode:
            rec._new_episode = False
            rec.first_step_inputs.append(dict(
                step=len(rec.steps),
                state_is_none=[s is None for s in state_history],
                actions=list(action_history) if action_history is not None else None))
        return orig_rep(self, state_history, action_history=action_history)

    AbstractStateManager.do_representation = do_representation

    from src.simworld.simworld import SimWorld  # noqa
    # mark episode starts via the concrete world class's generate_initial_state (wrapped in run.py)

    # ---- training -----------------------------------------------------------
    orig_asm_train = AbstractStateManager.train_step

    @functools.wraps(orig_asm_train)
    def asm_train_step(self, state_history, action_history, future_actions, target_policies,
                       target_values, target_rewards, roll_ahead, prioritized_sampling):
        m = orig_asm_train(self, state_history, action_history, future_actions, target_policies,
                           target_values, target_rewards, roll_ahead, prioritized_sampling)
        rec.train_samples.append(dict(
            metrics={k: float(v) for k, v in m.items()},
            future_actions=[int(a) for a in future_actions],
            target_values=[float(v) for v in target_values],
            target_rewards=[float(r) for r in target_rewards],
            target_policies=[_np(p) for p in target_policies]))
        return m

    AbstractStateManager.train_step = asm_train_step

    orig_rl_train = RlManager.train_step

    @functools.wraps(orig_rl_train)
    def rl_train_step(self, eb, roll_ahead, minibatch_size, prioritized_sampling):
        nn = self.asm.nnmanager
        mods = dict(r=nn.representation, d=nn.dynamics, p=nn.prediction)
        before = {k: param_vector(m) for k, m in mods.items()}
        out = orig_rl_train(self, eb, roll_ahead, minibatch_size, prioritized_sampling)
        after = {k: param_vector(m) for k, m in mods.items()}
        rec.rounds.append(dict(
            after_step=len(rec.steps),
            metrics={k: float(v) for k, v in out.items()},
            param_delta={k: float(np.linalg.norm(after[k] - before[k])) for k in mods},
            param_norm={k: float(np.linalg.norm(after[k])) for k in mods}))
        return out

    RlManager.train_step = rl_train_step


def install_episode_marker(rec: Recorder, world_cls):
    orig = world_cls.generate_initial_state

    @functools.wraps(orig)
    def gis(self):
        if rec.episodes or rec.steps:
            pass
        rec.episodes.append(len(rec.steps))
        rec._new_episode = True
        return orig(self)

    world_cls.generate_initial_state = gis
