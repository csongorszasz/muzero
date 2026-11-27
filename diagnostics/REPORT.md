# MuZero debugging report: execution-verified root causes

Date: 2026-11-26. Repo state: `3832c17` (main). **`src/` and `main.py` were not modified.** Every result comes from running the repo's own code.

> **Follow-up (2026-11-27):** the root causes below have since been fixed in `src/`. [REPORT2.md](REPORT2.md) covers what happened next: optimal policies on the bandit and Catch, MinAtar Breakout, the search-scaling and learned-model demonstrations, and two further defects (NaN gradients under jit; Catch's 2-channel representation). The unit checks in `verify.py` described below have been replaced by regression tests of the fixed behaviour.

## TL;DR

On the unmodified code the agent **never chooses its own actions**. At 100% of steps in both test environments it takes action 0. That is worse than random on RepeatBandit (0.0 vs 3.9) and equal to random on Catch, where always moving left happens to score like random play.

The verified causal chain, in the order a fix would have to go:

| # | Root cause | Where | Effect, and how it was verified |
|---|---|---|---|
| **1** | **PRNG key never split** | `rlmanager.py:24,42,90`, `mcts.py:18,111,121,185` | "Sampling" an action reduces to the fixed rule `a = first index with cumsum(π) > 0.0523`, which picks action 0 whenever search visits it at least once. The Dirichlet noise is the same vector `[0.452, 0.543, 0.004]` at every step, so the prior for action 0 gets a constant +0.11. The random child is always index 1. **Result: action 0 at 100% of steps** (all 6 baseline runs). The fix alone removes the lock (action 0 → 37%). |
| **2** | **Edge Q leaves out its own reward** (rewards are shifted one edge up the path) | `mcts.py:131-147` | Q(s,a) = V(s′), not r(s,a) + γV(s′). The root can't see immediate rewards, which hits immediate-reward tasks like the bandit hardest. Reproduced exactly on unmodified code with mock nets. |
| **3** | **Loss reduced with `jnp.mean` over 601 bins / over \|A\|** | `neuralnetworkmanager.py:40-43` | Reward and value gradients reach the shared trunk about 200× weaker than policy gradients. Isolation experiment (3 seeds): the reward head separates the rewarding action with gap +1.0 on its own, **+0.10 to +0.30 once the policy loss is added**, and +1.0 again with true cross-entropy. The full system shows the same signature. Closed loop: adding the fix to all other fixes raises RepeatBandit from 3.58 to **6.53**, with all 3 seeds above random. |
| 4 | Unvisited edges score `normalize(0.0)` | `mcts.py:66-67,91,194-197` | Whether untried actions get explored depends on the sign and scale of Q. With Q≈+26, 39% of root edges were never visited. Reproduced in a unit test. |
| 5 | Untrained value/reward heads output values of magnitude 10–100 | `prediction.py:20,38`, `dynamics.py:22,36`, `scaling.py` | With true rewards in [0,1], the |Q| of 10–100 in early search is noise of the network's own making. Value targets are bootstrapped from it, so it decays slowly. |

Defects confirmed but **not** shown to be causal for learning at this scale: `min_q/max_q` leak across trees and episodes, the Representation `postprocess` axis bug, stale history at episode start, value target = search value, and the last `roll_ahead` steps never being sampled. The **BatchNorm with batch size 1** hypothesis was **refuted** (details below).

---

## Setup

### Environments (`diagnostics/envs.py`)
The repo's networks are hard-wired to `env_type == "atari"`, with 96×96×C input and a 6×6 hidden state after a /16 downsampling. The `frozenlake` nets don't exist. Both environments therefore emit 96×96×1 frames and register themselves through `SimWorld.__init_subclass__`.

| env | description | random | always action 0 | optimal |
|---|---|---|---|---|
| `RepeatBandit` | Constant frame, 3 actions, action 2 pays +1, 12 steps. No perception needed; it tests search, credit assignment and learning. | 3.93 | 0.0 | 12 |
| `Catch` | 6×6 grid at 16 px per cell (one cell = one hidden cell). Falling ball, paddle moves left/stay/right, ±1 on landing, 20 steps (4 balls). | −2.65 | −2.62 | 4 |

### Harness (`diagnostics/run.py`)
It uses the same call sequence as `main.py create` followed by `main.py train`: `ProgramConfig` → `program.yaml` (with `look_back: 0` and `grayscale: true`) → `Program.from_yaml` → `create_training_run_snapshot` → `Program.train`. The training configs are `diagnostics/configs/{bandit,catch}.yaml`: 10 MCTS simulations, `roll_ahead: 3`, `max_search_depth: 0`, γ=0.97, `batch_size: 16`, and 150 or 100 episodes.

Integrity checks:
- **Probes** (`probes.py`) only observe. They wrap repo methods, call the original and record what they see, with no extra network calls. With and without probes, all 11 TensorBoard series the repo writes are **bit-identical** (`tbcompare.py`).
- **`accelerate.py`** compiles the networks' forward passes with `nnx.jit` purely for speed, about 4× faster. Compared with eager mode, actions and visit counts are **identical** at every step, and the float differences are at float32 rounding level (`compare.py`).
- **Counterfactual patches** (`patches.py`) fix exactly one defect each, at runtime in the harness. They are never written to `src/`.

### Reproduce
```bash
PY=~/miniconda3/envs/muzero-csongor/bin/python
JAX_PLATFORMS=cpu $PY -m diagnostics.verify                                 # unit reproductions (14/14)
JAX_PLATFORMS=cpu $PY -m diagnostics.run --env Catch --config diagnostics/configs/catch.yaml --seed 0 [--patch rng qreward ...]
$PY diagnostics/launch.py diagnostics/configs/jobs_wave2.txt --workers 5     # batches
~/miniconda3/envs/mjx_poc/bin/python -m diagnostics.viz run diagnostics/runs/<run>   # per-run plots (needs matplotlib)
JAX_PLATFORMS=cpu $PY -m diagnostics.exp_compete diagnostics/runs/<run>/probe.pkl    # loss-scaling isolation
```

---

## Results

### Counterfactual A/B (3 seeds each, mean return over the last 30 episodes)

Patch names (`diagnostics/patches.py`): `rng` = split the key on every use · `qreward` = Q = r + γG · `minmax` = reset the bounds per tree · `reprnorm` = normalise over (H,W) for unbatched input · `history` = blank the history at episode start · `valuetarget` = 5-step return target · `unvisited` = value term 0 for unvisited edges · `zeroinit` = zero the last value/reward layer · `losssum` = true cross-entropy. `all6` = the first six patches; `all8` = all6 + `unvisited` + `zeroinit`.

**RepeatBandit** (random 3.93, optimal 12), `diagnostics/plots/bandit.png`

| group | last-30 return (per seed) | share of action 0 |
|---|---|---|
| repo as-is | **0.00** (0.0 / 0.0 / 0.0) | **1.00** |
| `qreward` | 0.00 (0.0 / 0.0 / 0.0) | 1.00 |
| `rng` | 3.89 (4.2 / 3.6 / 3.8) | 0.37 |
| `rng`+`qreward` | 3.78 (4.1 / 3.2 / 4.1) | 0.41 |
| `rng`+`qreward`+`losssum` | 4.27 (4.3 / 3.9 / 4.6) | 0.36 |
| all6 | 3.97 (3.6 / 1.4 / 6.9) | 0.40 |
| all6+`unvisited` | 4.43 (3.5 / 1.3 / 8.6) | 0.43 |
| all6+`zeroinit` | 4.26 (2.4 / 3.7 / 6.7) | 0.44 |
| all8 | 3.58 (1.8 / 2.2 / 6.7) | 0.50 |
| **all8+`losssum`** | **6.53 (4.7 / 7.1 / 7.8)** | **0.25** |

**Catch** (random −2.65, optimal 4), `diagnostics/plots/catch.png`

| group | last-30 return (per seed) | share of action 0 |
|---|---|---|
| repo as-is | −2.73 (−2.8 / −2.6 / −2.8) | **1.00** |
| `rng` | −2.71 | 0.38 |
| `rng`+`qreward` | −2.64 | 0.37 |
| all6 | −2.51 | 0.36 |
| all8 | −2.62 | 0.33 |
| all8+`losssum` | −2.56 (−2.5 / −2.5 / −2.7) | 0.35 |

How to read these tables:
- **The action-0 lock comes entirely from the RNG.** Every group without `rng` has action 0 at 100%, and every group with it is at 33–50%.
- **The patches are needed jointly.** `qreward` can't matter while the actions are locked. `losssum` only shows a clear effect when the value-scale fixes are also present.
- **The bandit learns once all of them are on** (all8+`losssum`), but hasn't reached the optimum (12) within 150 episodes.
- **Catch did not learn under any combination** within 2,000 environment steps. See "Open" below.

### 1. PRNG key never split: verified cause of the action-0 lock
- **Unit reproduction** (`verify.py`):
  - `get_random_child` returns 1 distinct child in 200 calls.
  - The Dirichlet noise is `[0.4524, 0.5433, 0.0043]` in every tree.
  - `jax.random.choice(PRNGKey(0), 3, p=π)` equals `searchsorted(cumsum(π), 0.0523)` for 300 of 300 random π.
- **In the runs:** see `runs/C-base-s0-*/plots/7_rng.png`.
  - In all 20,000 Catch searches, `random_child` is 1 every time.
  - The noise is a flat line.
  - π(0) > 0.0523 at 100% of steps, and the action is 0 at 100% of steps.
  - The fixed noise adds +0.113 to P(root,0) and +0.136 to P(root,1), but only +0.001 to P(root,2), so action 2 is structurally disfavoured.
- **Counterfactual:** `rng` takes action 0 from 1.00 to 0.37 (bandit) and 0.38 (Catch). The bandit return goes from 0.00 to 3.89.

### 2. Edge Q leaves out its own reward (rewards shifted one edge up)
`backprop` computes G before prepending `self.reward[edge]` (`mcts.py:136-146`). As a result, Q(edge into n) = Σ (rewards below n) + v, and r(edge) is never in its own Q.
- **Unit reproduction:** with r = (1, 0, 5) and v = 2, the repo gives Q(root,·) = [2, 2, 2]. MuZero would give [2.8, 1.8, 6.8]. On a 2-level path the repo gives Q(root,0) = r(c0,2) + γv = 6.8, where MuZero would give 7.12.
- **Counterfactual:** not sufficient on its own. `rng` vs `rng`+`qreward` shows no difference while the reward head (cause 3) and the value scale (cause 5) are still broken. Whether it is *necessary* was not isolated, because there was no leave-one-out run (all8+`losssum` without `qreward`).

### 3. Loss mean over bins: verified cause of the reward head ignoring the action
- **Signature in the runs (all8, bandit, last 300 steps):** r̂(root,·) ≈ (0.05, 0.04, 0.15) against a truth of (0, 0, 1), even though 615 of 4,800 reward targets were 1.0 with correctly aligned actions.
- **Isolation 1** (`exp_bn.py`, unmodified `Dynamics`, single-sample updates exactly as in the repo, reward loss only): r̂ = (0.04, 0.05, 1.03). The network can learn this, and **BatchNorm with batch size 1 is not the cause** (hypothesis refuted).
- **Isolation 2** (`exp_compete.py`, Dynamics + Prediction, adding a policy CE on the next state whose target doesn't depend on the action, which is the bandit's situation). Gap r̂(2) − r̂(0,1) per seed:

  | loss | seed 0 | seed 1 | seed 2 |
  |---|---|---|---|
  | reward only, repo `mean` | +1.06 | +1.06 | +0.94 |
  | **reward + policy, repo `mean`** | **+0.30** | **+0.10** | **+0.20** |
  | reward + policy, `sum` (true CE) | +1.01 | +1.04 | +0.96 |

  Mechanism: `jnp.mean` over 601 bins divides reward and value gradients by 601, but policy gradients only by |A| = 3. Adam's per-parameter normalisation cancels the scale only for parameters that receive a single loss. In the shared dynamics trunk the policy gradient dominates about 200:1 and erases the action information that the reward head needs.
- **Closed-loop counterfactual:** all8 3.58 → all8+`losssum` **6.53**. Every seed is above random, and action 0 falls to 25% as the agent shifts to action 2.

### 4. Unvisited edges score `normalize(0.0)`
`q_value` is initialised to `0.0` (`mcts.py:67`) and normalised against the tree's min/max like a real Q. MuZero gives unvisited edges a value term of 0, the bottom of [0,1].
- **Unit reproduction:** with bounds [25, 35], the unvisited edges score −2.5, and the visited action is selected again even after 50 visits.
- **In the runs (B-all-s1):** Q around +26, and 39% of root edges were never visited in the last 300 steps.
- **Counterfactual:** all6 → all6+`unvisited`: 3.97 → 4.43, which is within seed noise on its own. It is part of the all8 set that learns with `losssum`, but its individual causal effect was **not separately established**.

### 5. Untrained heads output values of magnitude 10–100
- **Unit reproduction:** across 20 random states, mean|r̂| = 22.5 and mean|v̂| = 38.8, with v̂ ranging from −284 to 89. The true rewards are in [−1, 1].
- **In the runs:** `runs/B-base-s0-*/plots/5_reward_value_heads.png` and `4_root_search.png`.
  - Q(root,·) sits at −10 to −100.
  - In the baseline run, r̂ for the never-taken action 2 averages −33.7 over the last 300 steps, because it never receives a target.
  - With `valuetarget` the value bootstraps from these outputs and takes about 50 rounds to fall from ~100 to ~30 (`B-all-s1`, panel 5).
- **Counterfactual:** `zeroinit` alone is within noise (3.97 → 4.26), but it is part of the set that learns.

### Confirmed defects without a demonstrated learning impact here
| defect | evidence | note |
|---|---|---|
| `min_q/max_q` not reset in `init_root` (`mcts.py:35-56`) | Unit: after a new tree the bounds stay (−60, 14) and Q ∈ [0, 1] normalises to a spread of 0.0135. Run: at Catch episode starts the bounds are carried over, e.g. (−138, 43) → (−181, 56) (`plots/8_minmax.png`). | Squashes the Q term toward a constant, so search is prior-driven. Part of all6; not isolated. |
| Representation `postprocess` with `axis=(1,2)` on unbatched (6,6,C) (`representation.py:76-77`) | Unit: per-row (W,C) range = 1.0 for every row; differs from the batched normalisation by up to 0.84. Every acting and training call passes a single history, so it is always unbatched. | The root state is normalised differently from dynamics states (`plots/6_hidden_states.png`). Part of all6; not isolated. |
| History not reset between episodes (`rlmanager.py:44-45,57-58`) | Run: 99 of 100 Catch episodes start with the previous episode's last action in `action_history`; training (`episode.py:50-57`) uses None there. | Small with `look_back=0`; grows with `look_back`. |
| Value target = MCTS root value (`rlmanager.py:104`) | Unit: targets 104/105/106 with real rewards of 1/1/1. | Real rewards reach the value only through the reward head inside search. |
| Last `roll_ahead` steps never sampled, and episodes of length = `roll_ahead` crash (`episode.py:49`) | Unit: L=12, K=3 → starts 0..8; L=3 → `ValueError`. | Terminal transitions (often where the reward is) are never a training start. |
| pUCT formula | Unit: matches the paper. | **Fixed** in 97310f1; HANDOVER §1 is outdated. |
| BatchNorm in train mode with batch size 1 | `exp_bn.py`: the reward head learns the action → reward mapping perfectly with single-sample BatchNorm. | **Refuted** as a cause. |

### Open: Catch
No combination learned Catch within 100 episodes (2,000 steps). In every group the reward head fails to separate catches from misses:

| group | r̂(+1 landing) − r̂(−1 landing), per seed |
|---|---|
| repo as-is | +2.12 / +0.03 / −1.13 (noise) |
| `rng` | −0.09 / 0.00 / −0.28 |
| `rng`+`qreward` | +0.04 / −0.09 / −0.27 |
| all6 | −0.16 / +0.22 / −0.22 |
| all8 | 0.00 / 0.00 / 0.00 (constant −0.09 output) |
| all8+`losssum` | 0.00 / 0.00 / 0.00 (constant −0.09 output) |

Actions point toward the ball at a rate of 0.31–0.37, against 0.33 for random. Whether this is another defect in the perception path (Representation → `postprocess` → Dynamics) or just too little training (about 1,600 single-sample updates, about 640 non-zero reward targets) is **not determined**.

The next experiment would be an `exp_bn`-style isolation: fit Representation + Dynamics with supervision on (Catch frame, action) → landing reward. If the networks can't fit that offline, the defect is in the perception path. If they can, the problem is budget or data.

### Plot index
- `diagnostics/plots/bandit.png`, `diagnostics/plots/catch.png`: learning curves and action-0 share by group (the matching `.json` files hold the numbers).
- `diagnostics/runs/<run>/plots/`:
  - `1_learning_curve_actions`
  - `2_losses_params`: losses and ‖Δθ‖ per round; confirms updates reach the networks MCTS uses.
  - `4_root_search`: P, N, Q, r̂ at every root.
  - `5_reward_value_heads`
  - `6_hidden_states`
  - `7_rng`
  - `8_minmax`
  - `9_filmstrip`
- Representative runs:
  - `B-base-s0-*` and `C-base-s0-*`: repo as-is.
  - `B-all-s1-*`: all6.
  - `B-all8+losssum-s2-*` and `C-all8+losssum-s0-*`: most-fixed.
