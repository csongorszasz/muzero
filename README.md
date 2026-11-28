<h1 align="center">MuZero in JAX</h1>

<p align="center">
  A reimplementation of DeepMind's MuZero: it learns a model of the environment and plans with it using Monte Carlo tree search (MCTS).<br>
  Trained on MinAtar Breakout in 97 minutes on a laptop GPU (RTX 3050).
</p>

<p align="center">
  <img src="docs/img/hero.gif" width="732" alt="The trained agent playing MinAtar Breakout, with live search telemetry: network prior and MCTS visit share per action, search value, predicted and real reward for the chosen move, and score over the episode">
</p>

<p align="center"><sub>Trained agent, greedy actions, 32 MCTS simulations per move. First 700 steps of a game: score 58, with the 30-brick wall cleared once.
</p>

## Results

<p align="center">
  <img src="docs/img/results.png" width="640" alt="Bar chart of mean MinAtar Breakout score: random actions 0.32, human 3.5, MuZero with 32 simulations per move 34.7">
</p>

- **The MuZero score** is the mean over 30 games with the final network. The effect of the number of simulations is shown under [Planning with the learned model](#planning-with-the-learned-model).
- **The human score** is the author's mean over their most recent 30 games, played in real time at 8 steps/s (best game 9).
- **The human and the agent play under the same conditions:** the same simulator, sticky actions (p = 0.1) and the same three actions (noop, left, right).
- **To get your own score,** run `python -m diagnostics.human_play`.

## How MuZero learns a model

MuZero learns an abstract model of the environment in the form of three neural networks:

<p align="center">
  <img src="docs/img/muzero_model.svg" width="860" alt="h maps the observation to a state; g maps a state and an action to the next state and a reward; f maps a state to a policy and a value">
</p>

**Monte Carlo tree search uses the learned model.** At every real move, MCTS builds a tree of learned states. Each simulation does three things:
1. **Select:** from the root, follow the action with the highest pUCT score until reaching an action that has not been tried.
2. **Expand:** g computes the new state sᵏ and the reward rᵏ for that action; f gives the state's policy prior and value.
3. **Back up:** the value and the rewards along the path update the visit counts and Q values of every edge on the path.

After 32 simulations, the agent plays the root action with the most visits. Below is the search for one real position from the game above:

<p align="center">
  <img src="docs/img/mcts_tree.gif" width="900" alt="An MCTS tree growing over 32 simulations from one Breakout position. Each frame adds one node; the path of the current simulation is orange, edges where g predicts a reward above 0.5 are purple, and circle size shows visit count. Root visits end at noop 11, left 18, right 3">
</p>

<p align="center"><sub>Columns are depth (moves ahead in the learned model). ○ noop, ← left, → right. The root's visit counts become the policy target π for training.</sub></p>

**Training step:**
1. Self-play stores every step in a replay buffer.
2. Each update samples 128 positions and unrolls the model 5 steps from each one, using the actions that were taken.
3. At every step, the predictions are compared with targets from the buffer:
   - predicted rewards rᵏ with the observed rewards;
   - policies pᵏ with the MCTS visit distributions;
   - values vᵏ with 10-step returns.
4. The gradient of the summed cross-entropies updates h, g and f together.

<p align="center">
  <img src="docs/img/muzero_training.svg" width="900" alt="Training: self-play fills a replay buffer; a sampled position is encoded by h and unrolled 5 steps with g; f predicts policy and value at each step and g predicts the reward; each prediction is compared with its target by cross-entropy; the loss is averaged over the unroll and the batch, and its gradient updates all three networks with AdamW">
</p>

There is no reconstruction loss, so the state sᵏ is not trained to reproduce the observation.

**Test of the learned dynamics:**
1. Encode a real observation with h.
2. Apply g for k steps with the actions that were actually taken, using no further observations.
3. Compare the predicted rewards with the real rewards.

**Scoring:** a predicted reward above 0.5 counts as a predicted brick hit. Each step k is scored with three numbers:
- **Precision:** the fraction of predicted brick hits that really happened.
- **Recall:** the fraction of real brick hits that were predicted.
- **F1:** 2 · precision · recall / (precision + recall). It is 1 when every brick hit is predicted with no false alarms, and 0 when none are predicted correctly.

Every checkpoint is evaluated on the same set of recorded positions.

<p align="center">
  <img src="docs/img/model_learning.png" width="900" alt="Left: F1 of brick-hit prediction against k, one line per checkpoint. Right: mean F1 for k = 1 to 5 and greedy score over training">
</p>

- **Brick-hit prediction F1** (mean over k = 1–5) rises from 0.35 at 80k frames to 0.87 for the final network.
- **At k = 5, the final network** has a recall of 0.71 and a precision of 0.88.
- **Accuracy drops for k > 5,** beyond the unroll length used in training (shaded in the left panel).
- **F1 and the greedy score both increase over training** (right panel).

## Planning with the learned model

At each step, MCTS runs 32 simulations in the learned model. The environment is only used to execute the selected action.

<p align="center">
  <img src="docs/img/planning.gif" width="860" alt="Left: the environment, with outlined squares at the paddle positions on the most-visited path. Right: root visit shares, the most-visited path, its predicted rewards and the real rewards">
</p>

<p align="center"><sub>Left: a numbered outline k marks where the paddle would be after the first k moves of the most-visited path (k = 1–4).<br>
Right: purple bars are the rewards predicted along that path, k steps ahead; green dots are the rewards that actually followed.</sub></p>

Varying only the number of simulations at test time, with the same final network:

<p align="center">
  <img src="docs/img/planning_scaling.png" width="640" alt="Bar chart of greedy score: 14.4 with 0 simulations, 19.1 with 4, 33.1 with 8, 32.4 with 16 and 34.7 with 32">
</p>

Search raises the score from 14.4 (policy network only) to 34.7 (32 simulations).

## Learning curves

<p align="center">
  <img src="docs/img/learning_curve.png" width="860" alt="Greedy score rises to about 30 by 0.4M frames and stays near 30 until 1.54M frames; training score jumps at 1.1M frames when the exploration temperature drops">
</p>

**The run:**
- **Length:** 1.54M environment frames and 192k gradient updates, with 64 parallel games. 97 minutes on an RTX 3050 laptop GPU.
- **Greedy score** (30 games per checkpoint) reaches about 30 at 0.4M frames and stays at 30 ± 4 afterwards.
- **The step in the training score at 1.1M frames** is the scheduled drop of the exploration temperature from 1 to 0.5.

**Limitations:**
- **One seed.** In shorter earlier runs, final scores differed by 3× between seeds.
- **The plateau of about 30 is this configuration's,** not MuZero's maximum on this game.
- **About 30% of games end between 25 and 30 points.** The agent keeps the ball in play but does not hit the last remaining brick.

[`diagnostics/REPORT2.md`](diagnostics/REPORT2.md) has the analysis and the hyperparameter sweep.

## Reproducibility

The commands below regenerate all figures.

**1. Environment.** Linux. An NVIDIA GPU is optional for evaluation and recommended for training.

```bash
conda env create -f environment.yml
conda activate muzero-csongor
```

**2. Tests.** Regression tests for the fixed defects, and parity tests between the batched/compiled search and the reference search.

```bash
JAX_PLATFORMS=cpu python -m diagnostics.verify
```

**3. Trained agent.** The final weights (830 KB) are in [`pretrained/minatar_breakout/`](pretrained/minatar_breakout).

```bash
# record 12 greedy games (32 simulations), then render the GIFs and the score charts
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures record
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures hero
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures planning
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures scaling
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures results

# play under the agent's conditions (--turn-based: one step per key press)
python -m diagnostics.human_play
```

**4. Training from scratch.** This is the run behind the learning curves, about 97 minutes on an RTX 3050.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python -m diagnostics.run --env MinAtarBreakout \
    --config diagnostics/configs/minatar_long.yaml --seed 1 --no-probe \
    --nn bn_momentum=0.99 learning_rate=1e-3 channels=32 blocks=2 lr_decay_steps=200000 lr_decay_rate=0.1

# second terminal: evaluate each checkpoint on 30 greedy games on the CPU
JAX_PLATFORMS=cpu python -m diagnostics.eval_watch diagnostics/runs/<run_dir>

# figures that need the checkpoints
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures curves --ckpt-run diagnostics/runs/<run_dir>
JAX_PLATFORMS=cpu python -m diagnostics.readme_figures model  --ckpt-run diagnostics/runs/<run_dir>
```

**5. Diagrams.** The training diagram's math is typeset with LaTeX from a template. This needs `latex` and `dvisvgm`.

```bash
python docs/img/src/build_tex_svg.py docs/img/src/muzero_training.svg docs/img/muzero_training.svg
```

**Main settings:**

| setting | value |
|---|---|
| search | 16 simulations per move |
| unroll | K = 5 |
| returns | 10-step, γ = 0.99 |
| batch size | 128 |
| update rate | 1 update per 8 environment steps |
| learning rate | 1e-3, ×0.1 per 200k updates |
| networks | residual networks, 32 channels, 2 blocks |
| replay buffer | 200k steps |
| sticky actions | p = 0.1 |

The full configuration is in [`diagnostics/configs/minatar_long.yaml`](diagnostics/configs/minatar_long.yaml).

## Command-line interface

The original CLI also supports the Atari environments (`Pong`, `Breakout`, `Boxing`) and `FrozenLake`:

```bash
python main.py create --simulator Pong                       # -> programs/pong-<timestamp>/program.yaml
python main.py train --program programs/pong-<timestamp>/program.yaml --trainparams trainings/pong_prod.yaml
python main.py play  --program programs/pong-<timestamp>/program.yaml   # --random, --no-human-render
tensorboard --logdir programs/pong-<timestamp>/training_history --port 6006
```

`python main.py <command> --help` lists all options.

## Repository layout

| path | contents |
|---|---|
| `src/mcts/` | MCTS over learned states: pUCT, lazy expansion, min–max normalised Q |
| `src/abstractstatemanager/` | the h, g and f networks (Flax NNX), training step, value/reward scaling |
| `src/rlmanager.py` | self-play over parallel games with batched search, replay, n-step targets, evaluation |
| `src/simworld/` | environments: MinAtar, Atari (ALE), FrozenLake |
| `diagnostics/` | experiment harness, analysis scripts, tests, debugging reports ([REPORT.md](diagnostics/REPORT.md), [REPORT2.md](diagnostics/REPORT2.md)) |
| `docs/NOTES.md` | [implementation notes](docs/NOTES.md) on the algorithm and architectures, taken from the papers |

## AI disclosure

**Written by me:** the MuZero implementation was written by hand from the papers between March and September 2026. That covers the MCTS, the three networks, value/reward scaling, the training loop and the CLI (history up to `97310f1`).

**Done with [Claude Code](https://claude.com/claude-code),** from `3832c17` onwards:

- **Debugging.** The implementation trained but did not beat random play. Claude Code produced:
  - the static analysis in [`HANDOVER.md`](HANDOVER.md);
  - the diagnostic harness in [`diagnostics/`](diagnostics): toy environments, probes, single-defect patches and regression tests;
  - the reports [REPORT.md](diagnostics/REPORT.md) and [REPORT2.md](diagnostics/REPORT2.md).

  The `fix:` commits (`7f8660e`…`b7bd4f6`) fix the defects found this way.
- **Optimisation without algorithm changes,** each verified against the reference implementation:
  - batched search across parallel games, with lazy expansion (`b91c350`);
  - compiled inference and updates (`jax.jit`, `lax.scan`);
  - the search policy kept on the host (`caaf895`).

  Claude Code was also used for the MinAtar environment wrapper, the sweep and the experiment configs.
- **This README and its figures,** including `diagnostics/readme_figures.py` and `diagnostics/human_play.py`.

## References

- Schrittwieser et al., *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, Nature 2020 ([arXiv:1911.08265](https://arxiv.org/abs/1911.08265))
- Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, Science 2018
- Young & Tian, *MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments*, 2019 ([arXiv:1903.03176](https://arxiv.org/abs/1903.03176))
