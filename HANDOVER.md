# HANDOVER — MuZero fails to beat random

Date: 2026-09-30
Scope: `src/rlmanager.py`, `src/mcts/mcts.py`, `src/abstractstatemanager/neuralnetwork/*`, `src/episode/*`, `src/simworld/*`
Method: static inspection only (`jax` not installed, no execution). Math spot-check with stdlib only.

## TL;DR

Policy ≤ random is expected. Search is ~greedy + deterministic, targets are ungrounded hallucinations, single-sample training is shape/stats-fragile, FrozenLake path crashes.

Fix order before any tuning:
1. pUCT formula + `min/max` reset + RNG split
2. Remove custom random rollout / use MuZero backup with real-reward-grounded `n`-step value target
3. Fix representation batching + BatchNorm eval mode
4. Fix FrozenLake wiring (or restrict to Atari)

## Critical findings

### 1. Wrong pUCT — no exploration `src/mcts/mcts.py:91-93`
```py
proba*sumN/(1+N)*(c1*log((sumN+c2+1)/c2))
```
MuZero: `P*sqrt(sumN)/(1+N)*(c1+log(...))`.
Bugs: `sum` not `sqrt(sum)`; `c1*log` not `c1+log`.
At `sumN=10, c1=1.25, c2=19652`: bug `0.0007` vs correct `1.2506` (~1800x too small). Tree is ~pure-Q greedy; ties → `action 0`.
Confidence: high.

### 2. `min_q/max_q` leak across trees `src/mcts/mcts.py:35-53,194-197`
`init_root()` clears dicts but not `min_q_value/max_q_value`. Normalization contaminated by previous moves/episodes. Must reset in `init_root`.
Confidence: high.

### 3. RNG never split — deterministic "random" `src/rlmanager.py:24,42,90`, `src/mcts/mcts.py:110-121,185`
Same `PRNGKey(0)` for every `choice`/`dirichlet`. `get_random_child()` uniform + same key = same action every call. `choice(key,p=policy)` correlated across steps. No exploration.
Fix: `key, subkey = jax.random.split(key)` per call, thread key through `Mcts`/`RlManager`.
Confidence: high (certain for uniform case).

### 4. Custom rollout + backup ≠ MuZero `src/mcts/mcts.py:114-148`, `src/rlmanager.py:83-85`
`rollout()` random trajectory + bootstrap `v`, `backprop()` backs it up the selection path. `Q` = random-policy return, not optimal value. Real env rewards never enter backup. With `mcts_searches=1` policy is one-hot on `random_child` `src/mcts/mcts.py:156-162` → targets are random.
Fix: delete rollout (`max_search_depth=0` already in validate configs), backup as `G^k = sum gamma^i r^k + gamma^k v^k` along selection path only.
Confidence: high that it deviates; medium on exact learning impact.

### 5. Value target ungrounded `src/rlmanager.py:104`, `src/episode/episode.py:59-62`, `src/abstractstatemanager/neuralnetwork/neuralnetworkmanager.py:39-42`
`target_values = root_value_t`. MuZero: `z_t = r_{t+1..t+n} + gamma^n v_{t+n}` (real rewards + future search value). Value/policy chase own hallucinations; only reward head sees real `r`.
Fix: implement `n`-step return with terminal masking in `Episode.sample_training_data`.
Confidence: high.

### 6. Representation batching / postprocess axes `src/abstractstatemanager/neuralnetwork/neuralnetworkmanager.py:22-23`, `src/abstractstatemanager/neuralnetwork/flax/atari/representation.py:50-78`
Single-sample `preprocess` → `(96,96,C)` unbatched, `__call__` expects `(B,96,96,C)`; `postprocess` assumes batched `axis=(1,2)`. Runs wrong (or errors) vs batched path `57-60`.
Fix: always add batch dim before `r/d/p`, squeeze after; audit all three `preprocess/postprocess`.
Confidence: medium-high (not executed).

### 7. Hidden-state min-max scaling `atari/representation.py:74-79`, `atari/dynamics.py:60-65`
Per-sample `(y-min)/(max-min)` over `(1,2)` destroys magnitude, grads through `min/max` unstable. Wording matches paper but per-channel + tiny `6x6` map is suspect. Prefer `tanh` or global scale for validation.
Confidence: medium.

### 8. BatchNorm with B=1, never eval `flax/resblock.py:12-19`, `atari/dynamics.py:17,21`, `atari/prediction.py:14,19`, `neuralnetworkmanager.py:89`
`wrt=Param` excludes `BatchStat`; never set running-average eval, so MCTS/`act` use batch stats with `B=1`. Unstable predictions.
Fix for validation: `LayerNorm` or eval mode / `use_running_average=True` at inference.
Confidence: medium.

### 9. FrozenLake path crashes `flax/frozenlake/__init__.py:1-3`, `src/simworld/frozenlake.py:35`
`__init__` imports non-existent `representation/dynamics/prediction` (dir has only `__init__.py`). `train_mode(no_human_render)` signature mismatches `RlManager.train:31` `train_mode()`.
Fix: add nets or restrict `SimWorld.registry` to Atari until fixed.
Confidence: high.

## Medium / hygiene

- Dirichlet timing `src/rlmanager.py:77-78` (`if m==1`): works once but fragile; move to post-first-`expand`.
- Reward off-by-one `neuralnetworkmanager.py:30-35`: `K` policies/values, `K-1` rewards; last `target_rewards` dropped.
- `flax/scaling.py:8-16` `transform()`: `x=300` needs index `601` (size 601); no clip. Low impact.
- PER `episode.py:40-45`: `|v-z|` uses unbootstrapped 10-step `z`, `O(L)` per sample, no IS correction; `rlmanager.py:137-149` loops `batch_size` single JIT steps (1024 JITs in prod). Keep `prioritized_sampling:false` for validation.
- `None`-action padded as `0` `atari/representation.py:69-70`: padding indistinguishable from action 0.
- `train_step` has no L2, no `1/2` dynamics gradient scaling, no terminal bootstrap mask.

## Minimal Breakout validation config

Goal: minutes per variant, not learning SOTA. Existing `trainings/breakout_short.yaml` (2x5, `mcts_searches:1`) is too small — policy is random by construction (§4). `trainings/breakout_validate.yaml` (30x500, `mcts:5`, `roll:5`, `batch:32`) is ~1-2h at ~2-4 FPS with MCTS.

Use this until §1-§5 fixed (otherwise tuning is noise):

```yaml
# trainings/breakout_micro.yaml
episodes: 3
episode_steps: 30
training_interval: 1
prioritized_sampling: false
roll_ahead: 2
mcts_searches: 5   # >= n_actions (4 minimal, 18 full); never 1
max_search_depth: 0  # disable custom rollout
discount: 0.997
batch_size: 8      # code loops single-samples; keep small
```

Plus: `look_back: 3-7` in `program.yaml` (prod uses 32 → 66 input planes, slow), `grayscale:true`, `full_action_space:false` (4 actions).

Vary one at a time: `mcts_searches` 5→25, `roll_ahead` 2→5, `batch_size` 8→32, `discount` 0.997→0.99. Metric: `mean_reward` + `action_distribution/*` in TensorBoard; assert > random (`main.py play --random`) over ≥3 seeds.

Do not tune LR/arch before §1-§5 fixes land.

## Repro / next steps

1. `pip`/conda env with `jax` + `pytest tests/test_flax_modules.py` (currently stale: expects old `Prediction/Representation` signatures).
2. Single-step MCTS trace with split keys; assert visit distribution responds to priors.
3. Shape check: `history (B,96,96,C) → r → (B,6,6,C)` for `B=1` and `B=8`.
4. Implement `n`-step value target + terminal mask; unit-test vs hand-computed return.
5. Re-run `breakout_micro.yaml` ×3 seeds vs random baseline.

## Open questions

- Intended hidden-state scaling: global vs per-channel min-max vs `tanh`?
- Intended backup: pure MuZero (no rollout) or keep rollout as option? README disclaimer suggests the latter was experimental.
- `look_back=32` prod value: memory/compute tradeoff for 96x96 Atari?
