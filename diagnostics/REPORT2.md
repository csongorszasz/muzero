# MuZero, part 2: after the fixes, does it learn?

Date: 2026-11-27. Continues [REPORT.md](REPORT.md), the bug hunt on the unmodified code. Since then the root causes found there were fixed in `src/`:
- key splitting
- edge Q including its own reward
- summed cross-entropy
- untried actions scoring 0
- zero-initialised heads
- representation normalisation axes
- history reset
- n-step value targets
- absorbing-state padding
- BatchNorm train/eval modes with batched updates

This part checks that the fixed algorithm reaches the optimal policy on the small environments, makes it fast enough for a real game (MinAtar Breakout), and demonstrates two MuZero strengths.

**Constraint:** speed tricks only. Network size, input size, batching, compilation, environment settings and training-process hyperparameters may change; MuZero's algorithm may not.

## TL;DR

| goal | result |
|---|---|
| **RepeatBandit: optimal policy** (12/12) | **Reached on 3/3 seeds.** Greedy evaluation holds 12.0 from about episode 200 to the end (400 episodes, 8 parallel games, about 7.5 min per seed on the CPU). |
| **Catch: optimal policy** (4/4) | **Reached on 3/3 seeds.** Greedy evaluation is 4.0 at the end. Two seeds were continued from saved weights (1,200 + 1,500 episodes), and their final networks catch every ball in 30/30 test episodes with 64 simulations. The third was trained from scratch for 2,700 episodes and held 4.0 in its last evaluations. This needed `look_back: 7` (see defect 7). |
| **MinAtar Breakout** | **Learns well, and is still improving at the end of the budget.** Final greedy evaluation at 400k frames: **9.5 / 13.6 / 31.5** (mean 18.2), against **0.35** for random play. About 93 min per seed, 3 seeds sharing the RTX 3050. |
| **Search scaling at test time** | **Shown on both games.** The same network plays better with more simulations. Catch (after 1,200 episodes): prior alone −1.7, 32 simulations **+1.9**. MinAtar final networks: prior alone 8.5, 32 simulations **16.4**. MinAtar early networks: 0.7 → **5.4**. |
| **Learned-model accuracy** | **Shown.** Rewards imagined purely in latent space match real ones within the unroll length used in training (k ≤ 5): MinAtar reward-event recall 0.73–0.95; Catch precision ≥ 0.98. Accuracy decays beyond that, falling to chance by about k = 12. |
| **New defects found while doing this** | **6. NaN gradients** from `jnp.max`/`jnp.min` under jit in the hidden-state normalisation, verified and fixed. **7. Catch's 2-channel representation** at `look_back: 0`, verified in isolation; fixed with a hyperparameter. |


## What changed in `src/` during this part

### Speed (the same algorithm, verified identical)

| change | where | verified by |
|---|---|---|
| **Lazy expansion.** Dynamics run only for the edge the search selects, as in MuZero, instead of for every child. This cuts each simulation from A+1 network calls to 2. | `mcts.py` (`expand`, `expand_with`, `pending_transition`) | `verify.py` parity test: identical root visits and Q to the frozen eager search (`diagnostics/reference_mcts.py`) on 8/8 trees with non-trivial value/reward heads |
| **Batched search over N parallel games.** One `initial_inference` and one `recurrent_inference` call per simulation for all games. | `rlmanager.py` (`search_batch`), `abstractstatemanager.py` | same parity test (the batched path is the one compared) |
| **Compiled inference** (`jax.jit` on split modules) and vectorised preprocessing | `abstractstatemanager.py`, `representation.py` (`preprocess_batch`) | `verify.py`: compiled == eager (≤ 2·10⁻⁷ relative), `preprocess_batch` == `_preprocess_one` exactly |
| **`math` scalars in pUCT/backup** instead of `jnp` (each `jnp` scalar op is a device dispatch) | `mcts.py` | parity test |
| **Training targets built with numpy**, one transfer per array (was 194 ms per update for hundreds of tiny transfers) | `neuralnetworkmanager.py` | loss test |
| **N-game loop** with a step-based training schedule, frame budget, bounded replay, periodic evaluation and checkpoints, and `metrics.jsonl` logging | `rlmanager.py`, `episodebuffer.py`, `config/training/model.py` | integration test |

Measured speeds:
- **Network calls:** a batch of 16 searches costs about 0.34 ms per game per network call, against 2.1 ms for a single game.
- **MinAtar Breakout on the RTX 3050:** about 150 environment steps/s alone, with 16 simulations per move and training included, and about 50–90 steps/s per run with 3 runs sharing the GPU.
- **Training on the GPU vs the CPU:** 8–30× faster, 32 ms against 279 ms for batch 128.

### New capabilities (configuration, no algorithmic change)
- **Greedy evaluation** `RlManager.evaluate(episodes, n_simulations)`: no noise, most-visited action. With 0 simulations it acts on the prior alone. With `record=True` it returns trajectories.
- **Hyperparameters:** `updates_per_round`, `temperature_schedule` (MuZero's visit-count temperature), `learning_rate`, `weight_decay`, `bn_momentum`, `value_loss_weight` (default 1 as in MuZero; 0.25 in MuZero Reanalyse), `n_envs`, `train_every_steps`, `replay_capacity_steps`, `max_frames`, `eval_every_frames`, `checkpoint_every_updates`.
- **MinAtar** (`src/simworld/minatar.py`): Breakout on a 10×10 grid with the standard settings (sticky actions p = 0.1, minimal action set).
  - Its networks (`flax/minatar/`) keep the Atari structure (ResBlocks, 601-bin support, zero-initialised heads, per-channel normalised hidden state) without downsampling, at a configurable width and depth.

### Two more defects found, and their verified causes

**6. NaN gradients from the hidden-state min/max normalisation** (`representation.py`/`dynamics.py` `postprocess`)
- **Symptom:** with a wider Atari network (`look_back: 7`, 16/32 channels), every parameter became NaN after the **first** jitted update, although that update's loss was finite. The same function run eagerly gave finite gradients.
- **Bisection:** the NaN appears only when the gradient flows through the *dynamics* output normalisation into the prediction head (the policy or value loss at unroll step ≥ 1). The reward term, which skips that path, stays finite.
- **Cause:** JAX differentiates `jnp.max`/`jnp.min` as g·[x = max] / count(x = max). Inside the jitted step, XLA recomputes the operand in a different fusion. For **313 of 2,048** (sample, channel) pairs, no element compared equal to its own maximum, and for 11 none to its minimum. So count = 0 and the gradient is 0/0 = NaN. This was measured inside the same compiled function.
- **Counterfactual:** removing the gradient through min/max gives 0 non-finite gradients.
- **Fix:** `scaling.spatial_min_max` takes the extreme elements with `argmin`/`argmax` + `take_along_axis`. Forward values are bit-identical, and the gradient goes to exactly one element, as in PyTorch MuZero implementations.
- **Regression test:** `test_compiled_gradients_finite` (0 of 323 tensors non-finite after one update; 200 before the fix).

**7. Catch: the Atari representation is only 2 channels wide at `look_back: 0`**
- **Cause:** the repo sizes the representation network from the number of input planes. MuZero's 32-frame RGB history gives 128 planes and therefore 128 channels. One grayscale frame gives **2** channels in the first layers and **4** in the hidden state.
- **Symptom in RL** (wave 2, 3 seeds, 400 episodes): Catch stays at random level. The trained networks predict the same reward (about −0.11) and value for every state. The hidden state's state-dependent part is only 2–3% of its range; a large input-independent spatial pattern fills the rest.
- **Isolation** (`exp_catch_width.py`): the repo's own modules and `_train_step`, supervised on true Catch rewards, with an identical budget of 600 updates:

  | width | seed | argmax r̂ picks a catching move | r̂ catch vs miss | \|r̂ − r\| |
  |---|---|---|---|---|
  | `look_back: 0` (2/4 channels) | 0 / 1 / 2 | 75% / 75% / 64% | −0.56 vs −0.57 / −0.63 vs −0.64 / −0.63 vs −0.63 | 0.62 / 0.57 / 0.58 |
  | `look_back: 7` (16/32 channels) | 0 / 1 | **100% / 100%** | **+0.93 vs −0.93 / +0.87 vs −0.97** | **0.07 / 0.04** |

  The narrow network can't represent the task; the wide one learns it almost exactly.
- **Remedy (a hyperparameter):** `look_back: 7`, which is the repo's own history mechanism. Catch then learns in RL (results below), but slowly.
- **What slows it, measured but not proven causal:** on the shared layers, the value-loss gradient is about 19× (representation) and 13× (dynamics trunk) the reward-loss gradient. Value targets are noisy returns under a still-random policy.
- **Not settled:** the counterfactual with `value_loss_weight: 0.25` was started but stopped for lack of compute time.

## Results

All runs use the fixed `src/` through the harness, which follows the same `Program` path as `main.py train`. Random and optimal reference lines come from simulation. "Greedy evaluation" means no exploration noise, the most-visited action, and the same number of simulations as in training.

### RepeatBandit: optimal on 3/3 seeds

Wave 2 settings: 8 parallel games, 400 episodes, 16 simulations, batch 64, 4 updates every 12 steps, learning rate 1e-3, BatchNorm momentum 0.9, temperature schedule 1 → 0.5 → 0.25.

| | training return over the last 30 episodes | final greedy evaluation |
|---|---|---|
| wave 1 (old sequential loop, lr 3e-4, 150 episodes) | 2.07 / 8.9 / 0.0 | 0 / 0 / 0 |
| **wave 2** | **12.0 / 12.0 / 12.0** | **12 / 12 / 12** |

**Wave 1 was under-training, not a defect.** Its root statistics show the reward head separating r(a=2) only after about 1,000 steps. Meanwhile the policy prior had drifted onto action 0. In greedy search without noise:
- the value head underestimated returns, so a deeply searched branch accumulated more predicted reward and looked better than a shallow one;
- untried actions score 0, the bottom of the normalised range;

so action 2 was never tried within 10 simulations. Inspecting the wave 1 checkpoint showed the model's one-step Q values already ranked action 2 first (2.47 against 2.06).

**Plots:**
- `plots/phaseB_bandit.png`: learning curves, action-0 share and greedy evaluation for both waves.
- `runs/phaseB/B2-bandit-s0-*/plots/4_root_search.png`: per-step root prior, visits, Q and predicted rewards, showing r̂(2) → 1, r̂(0,1) → 0, visits converging to action 2 and the prior following.

### Catch: optimal on 3/3 seeds

| configuration | episodes | final greedy evaluation (20 episodes) |
|---|---|---|
| `look_back: 0` (2/4-channel representation) | 400 | −2.7 / −2.3 / −2.6 (random −2.65) |
| `look_back: 7` (16/32 channels), 16 parallel games, GPU | 1,200 | 1.4 / 2.7 |
| …continued from those weights | +1,500 | **4.0 / 4.0** (optimum 4) |
| `look_back: 7` from scratch, seed 0 | 2,700 | **4.0** (last 7 evaluations: 4.0, 3.9, 4.0, 4.0, 4.0, 4.0, 4.0; first ≥ 3.8 at about episode 1,600) |

**How the learning unfolded:**
- **Episodes 0–800:** near random. On real states the reward head already ranked catching moves first (78–88% against about 20% by chance), but its predictions barely differed (−0.66 against −0.67) for hundreds of updates. On the shared layers the value gradient was 13–19× the reward gradient (see defect 7). Reward targets were checked against frame-decoded outcomes: 360/360 correct.
- **From about episode 800:** the separation took off and the policy followed.

**Plots:**
- `plots/demo/catch_curves.png`: learning curves for all three stages.
- `plots/phaseB_catch_stage1.png`: `look_back` 0 against 7.

### MinAtar Breakout: learning, still improving at 400k frames

Settings:
- 16 parallel games
- 16 simulations per move
- unroll K = 5 (`roll_ahead: 6`), n = 10 step returns, γ = 0.99
- batch 128, learning rate 1e-3, BatchNorm momentum 0.99
- 1 update per 16 environment steps (about 25k updates)
- replay buffer of 200k steps
- temperature schedule 1 → 0.5 → 0.25
- networks with 32 channels and 2 residual blocks

Each seed took about 93 min on the GPU, with 3 seeds in parallel.

| frames | 0 | 50k | 100k | 150k | 200k | 250k | 300k | 350k | 400k |
|---|---|---|---|---|---|---|---|---|---|
| greedy evaluation, mean of 3 seeds (10 episodes each) | 0.0 | 3.2 | 4.5 | 6.3 | 7.4 | 9.3 | 11.1 | 13.6 | **18.2** (9.5 / 13.6 / 31.5) |

Random play scores 0.35. Training episodes grew from about 10 to about 170 steps. I didn't compare with published MinAtar numbers, because I couldn't look them up in this session.

**Plots:**
- `plots/demo/minatar_breakout_curves.png`: evaluation and training return, episode length, loss.
- `plots/demo/minatar_breakout_episode.gif`: a greedy episode scoring 28, with the search policy and value per step.

## Demonstrations

### Search scaling at test time (`diagnostics/search_scaling.py`)

The same network is evaluated greedily with n simulations per move, and n = 0 means acting on the policy prior alone. For each n the evaluation episodes are identical: fresh, identically seeded environment copies.

| network | n = 0 (prior) | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| Catch, after 1,200 episodes (2 seeds × 30 episodes) | −1.73 | −2.33 | −2.33 | −0.33 | 1.20 | 1.70 | **1.90** | 1.87 |
| Catch, final (2 seeds × 30) | 3.60 | −2.33 | −2.33 | 3.47 | 3.87 | 3.97 | 3.97 | **4.00** |
| MinAtar Breakout, early (update 5,000, about 80k frames; 3 seeds × 10) | 0.70 | 0.70 | 0.70 | 4.43 | 4.50 | 3.87 | **5.43** | – |
| MinAtar Breakout, final (400k frames; 3 seeds × 10) | 8.47 | 0.70 | 0.70 | 11.30 | 12.27 | 13.43 | **16.43** | – |

Planning with the learned model helps every network, and helps most where the policy prior is weak:
- **Catch after 1,200 episodes:** about random on its prior, about +1.9 with search.
- **MinAtar final networks:** about 2× from search (8.5 → 16.4).
- **Seed 2's final MinAtar network:** 9.7 → 28.9 with 32 simulations.

**The dip at 1–2 simulations is a property of pUCT, not of the networks.** On the first simulation the parent's visit count is 0, so P·√N/(1+n) is 0 for every action. Ties go to action 0, and after 2 simulations the visit counts tie again. MuZero's pseudocode behaves the same way.

**Plots:** `plots/demo/catch_scaling.png`, `plots/demo/minatar_scaling.png`. Per-run numbers are in the `.json` files next to them.

### Learned-model accuracy (`diagnostics/model_accuracy.py`)

From each real state s_t of greedy evaluation episodes, the representation encodes s_t once. The dynamics network is then unrolled k steps with the actions actually taken, never seeing another observation. The imagined rewards r̂_{t+k} are compared with the real ones.

| k (imagined steps) | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|
| MinAtar \|r̂ − r\| (constant baseline 0.062) | 0.059 | **0.011** | 0.033 | 0.041 | 0.053 | 0.065 | 0.062 | 0.039 | 0.098 | 0.101 |
| MinAtar reward-event recall / precision | 0.95 / 0.53 | 0.81 / 0.93 | 0.85 / 0.79 | 0.73 / 0.49 | 0.80 / 0.43 | 0.54 / 0.31 | 0.28 / 0.21 | 0.25 / 0.45 | 0.08 / 0.03 | 0.08 / 0.04 |
| Catch (after 1,200 episodes) recall / precision | 0.81 / 1.00 | 0.55 / 1.00 | 0.60 / 1.00 | 0.65 / 1.00 | 0.72 / 0.98 | 0.45 / 1.00 | 0.35 / 0.91 | 0.40 / 0.92 | – | – |

**Findings:**
- **Within the training unroll length (k ≤ 5) the model knows when rewards happen.** In MinAtar it detects 73–95% of brick hits up to 5 steps ahead without seeing the screen.
- **Beyond that horizon accuracy decays,** reaching chance around k = 12. That's expected, because training only ever unrolls 5 steps.
- **Value predictions** correlate 0.59 with realised returns in MinAtar and are still poor in Catch (0.01).
- **Not investigated:** MinAtar's lower precision at k = 1 than at k = 2.

**Plots:** `plots/demo/minatar_model_accuracy.png`, `plots/demo/catch_model_accuracy_mid.png`. Each has error and detection against k, plus one episode's real and imagined reward timeline.

## Reproduce

```bash
PY=~/miniconda3/envs/muzero-csongor/bin/python
JAX_PLATFORMS=cpu $PY -m diagnostics.verify                       # 17 regression/parity tests
JAX_PLATFORMS=cpu $PY -m diagnostics.run --env RepeatBandit --config diagnostics/configs/bandit_b2.yaml --seed 0 --nn bn_momentum=0.9 learning_rate=1e-3
XLA_PYTHON_CLIENT_PREALLOCATE=false $PY -m diagnostics.run --env Catch --config diagnostics/configs/catch_b6_scratch.yaml --seed 0 --look-back 7 --no-probe --nn bn_momentum=0.99 learning_rate=1e-3
XLA_PYTHON_CLIENT_PREALLOCATE=false $PY -m diagnostics.run --env MinAtarBreakout --config diagnostics/configs/minatar_full.yaml --seed 0 --no-probe --nn bn_momentum=0.99 learning_rate=1e-3 channels=32 blocks=2
JAX_PLATFORMS=cpu $PY -m diagnostics.search_scaling <out_prefix> 10 <run_dir>... --sims 0,1,2,4,8,16,32
JAX_PLATFORMS=cpu $PY -m diagnostics.model_accuracy <out_prefix> 8 <run_dir> --K 15
JAX_PLATFORMS=cpu $PY -m diagnostics.episode_gif out.gif <run_dir>
$PY -m diagnostics.viz_curves out.png "label=diagnostics/runs/phaseD/D1-minatar-*"
```

## Limits and open items

- **The MinAtar curves haven't flattened.** 400k frames is a small budget, so the scores are a snapshot, not a converged result. Seed variance is large (9.5–31.5).
- **Two of the three Catch seeds reached the optimum via a continued run** (training restarted from saved weights, with the replay buffer and optimizer state reset). The third, trained from scratch, confirms that continuing isn't required.
- **Why Catch learns slowly in RL is measured but not proven:** the value gradient dominates the reward gradient 13–19× on the shared layers. The `value_loss_weight: 0.25` counterfactual was stopped for compute time.
- **The repo's Atari representation is only usable with a deep frame history.** Its width equals the number of input planes, so `look_back` must be large (as in MuZero's 32 frames). An explicit width setting would decouple the two.
- **Training on positions:** the replay samples an episode uniformly, then a position, as the repo always did. MuZero samples positions uniformly or by priority, which weights long episodes more. Left unchanged, because changing it would alter the algorithm.
- **Episodes ending on a step limit are treated as terminal** for value targets.

