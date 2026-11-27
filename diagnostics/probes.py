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
        self.in_eval = False    # evaluation searches are not recorded as training steps
        self._pending = []      # step records waiting for their Episode.append

    def dump(self):
        return dict(steps=self.steps, train_samples=self.train_samples, rounds=self.rounds,
                    episodes=self.episodes, first_step_inputs=self.first_step_inputs)


def install(rec: Recorder):
    # ---- MCTS ---------------------------------------------------------------
    # One record per searched tree (= per environment step), in tree order; Episode.append (called in the
    # same order) attaches the action/reward/observation to the oldest pending record.
    orig_noise = Mcts.add_root_noise

    @functools.wraps(orig_noise)
    def add_root_noise(self, noise, epsilon):
        before = np.array([float(self.proba[(self.root.id, a)]) for a in range(self.action_space_size)])
        res = orig_noise(self, noise, epsilon)
        self._probe_noise = (before, np.asarray(noise, dtype=np.float64))
        return res

    Mcts.add_root_noise = add_root_noise

    orig_batch = RlManager.search_batch

    @functools.wraps(orig_batch)
    def search_batch(self, trees, histories, n_simulations, max_search_depth, discount, rngkey, add_noise):
        for t in trees:
            t._probe_noise = None
        out = orig_batch(self, trees, histories, n_simulations, max_search_depth, discount, rngkey, add_noise)
        if rec.in_eval:
            return out
        A = self.asm.action_space_size
        for t, (policy, root_value, depths) in zip(trees, out):
            root = t.root.id
            prior_after = np.array([float(t.proba[(root, a)]) for a in range(A)])
            prior_before, noise = t._probe_noise if t._probe_noise is not None else (prior_after, None)
            children = [t.state_transition[(root, a)] for a in range(A)]
            step = dict(
                root_hidden=_np(t.root.value),
                root_prior=prior_before, prior_after_noise=prior_after, noise=noise,
                visits=np.array([t.visit_count[(root, a)] for a in range(A)]),
                q_root=np.array([float(t.q_value[(root, a)]) for a in range(A)]),
                # rewards/hidden states exist only for edges the search expanded (lazy expansion); NaN otherwise
                r_root=np.array([np.nan if t.reward[(root, a)] is None else float(t.reward[(root, a)]) for a in range(A)]),
                child_hidden=[None if c.value is None else _np(c.value) for c in children],
                policy=_np(policy), root_value=float(root_value),
                root_pred_value=getattr(t, "root_predicted_value", np.nan),
                leaf_depth=list(depths), tree_size=t.size,
                minmax_after=(float(t.min_q_value), float(t.max_q_value)),
            )
            rec.steps.append(step)
            rec._pending.append(step)
        return out

    RlManager.search_batch = search_batch

    # ---- Episode data -------------------------------------------------------
    orig_append = Episode.append

    @functools.wraps(orig_append)
    def append(self, state, action, policy, value, reward):
        if rec._pending:
            rec._pending.pop(0).update(action=int(action), env_reward=float(reward), obs=np.asarray(state, dtype=np.float32))
        return orig_append(self, state, action, policy, value, reward)

    Episode.append = append

    # ---- episode boundaries + acting-time history --------------------------
    orig_init_inf = AbstractStateManager.initial_inference

    @functools.wraps(orig_init_inf)
    def initial_inference(self, state_histories, action_histories):
        if rec._new_episode and not rec.in_eval:  # single-game runs: the first root after a reset
            rec._new_episode = False
            rec.first_step_inputs.append(dict(
                step=len(rec.steps),
                state_is_none=[s is None for s in state_histories[0]],
                actions=list(action_histories[0])))
        return orig_init_inf(self, state_histories, action_histories)

    AbstractStateManager.initial_inference = initial_inference

    from src.simworld.simworld import SimWorld  # noqa
    # mark episode starts via the concrete world class's generate_initial_state (wrapped in run.py)

    # ---- training -----------------------------------------------------------
    orig_asm_train = AbstractStateManager.train_step

    @functools.wraps(orig_asm_train)
    def asm_train_step(self, state_history, action_history, future_actions, target_policies,
                       target_values, target_rewards, roll_ahead, prioritized_sampling):
        m = orig_asm_train(self, state_history, action_history, future_actions, target_policies,
                           target_values, target_rewards, roll_ahead, prioritized_sampling)
        # one entry per batched update; arrays are (batch, roll_ahead[, A])
        rec.train_samples.append(dict(
            metrics={k: float(v) for k, v in m.items()},
            future_actions=np.array(future_actions, dtype=np.int64),
            target_values=np.array(target_values, dtype=np.float64),
            target_rewards=np.array(target_rewards, dtype=np.float64),
            target_policies=np.array([[_np(p) for p in s] for s in target_policies])))
        return m

    AbstractStateManager.train_step = asm_train_step

    orig_rl_train = RlManager.train_step

    @functools.wraps(orig_rl_train)
    def rl_train_step(self, *args, **kwargs):
        nn = self.asm.nnmanager
        mods = dict(r=nn.representation, d=nn.dynamics, p=nn.prediction)
        before = {k: param_vector(m) for k, m in mods.items()}
        out = orig_rl_train(self, *args, **kwargs)
        after = {k: param_vector(m) for k, m in mods.items()}
        rec.rounds.append(dict(
            after_step=len(rec.steps),
            metrics={k: float(v) for k, v in out.items()},
            param_delta={k: float(np.linalg.norm(after[k] - before[k])) for k in mods},
            param_norm={k: float(np.linalg.norm(after[k])) for k in mods}))
        return out

    RlManager.train_step = rl_train_step

    orig_eval = RlManager.evaluate

    @functools.wraps(orig_eval)
    def evaluate(self, *args, **kwargs):
        rec.in_eval = True
        try:
            return orig_eval(self, *args, **kwargs)
        finally:
            rec.in_eval = False

    RlManager.evaluate = evaluate


def install_episode_marker(rec: Recorder, world_cls):
    orig = world_cls.generate_initial_state

    @functools.wraps(orig)
    def gis(self):
        if rec.in_eval:
            return orig(self)
        rec.episodes.append(len(rec.steps))
        rec._new_episode = True
        return orig(self)

    world_cls.generate_initial_state = gis
