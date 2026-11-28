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

<p align="center"><sub>Mean score over 30 games, error bars: standard error.<br>
MuZero: final network, 32 simulations per move. Human: the author's last 30 games, real time at 8 steps/s.<br>
Both use the same simulator: sticky actions (p = 0.1), actions noop / left / right.</sub></p>

<p align="center"><b>Get your own score: <code>python -m diagnostics.human_play</code></p>

## How MuZero learns a model

### The model

<p align="center">
  <img src="docs/img/muzero_model.svg" width="860" alt="h maps the observation to a state; g maps a state and an action to the next state and a reward; f maps a state to a policy and a value">
</p>

<p align="center"><sub>The learned model consists of three functions, each approximated by a neural network:<br>
the representation function h encodes an observation into a state, the dynamics function g predicts the next state and the reward for an action, and the prediction function f predicts a policy and a value.</sub></p>

### Search in the model

<p align="center">
  <img src="docs/img/mcts_tree.gif" width="900" alt="An MCTS tree growing over 32 simulations from one Breakout position. Each frame adds one node; the path of the current simulation is orange, edges where g predicts a reward above 0.5 are purple, and circle size shows visit count. Root visits end at noop 11, left 18, right 3">
</p>

<p align="center"><sub>MCTS on one position of the game above, 32 simulations. Each simulation selects actions by an upper confidence bound rule for trees (pUCT) down to an untried action, expands it with g and f, and backs up the value along its path (orange).<br>
Purple edges: predicted reward &gt; 0.5. Columns: depth. ○ noop, ← left, → right.<br>
The most-visited root action is played. The root visit counts are also the policy target π for training.</sub></p>

### Training

<p align="center">
  <img src="docs/img/muzero_training.svg" width="900" alt="Training: self-play fills a replay buffer; a sampled position is encoded by h and unrolled 5 steps with g; f predicts policy and value at each step and g predicts the reward; each prediction is compared with its target by cross-entropy; the loss is averaged over the unroll and the batch, and its gradient updates all three networks with AdamW">
</p>

<p align="center"><sub>Training: each update samples 128 positions from the replay buffer and unrolls the model 5 steps with the actions that were taken.<br>
Predicted rewards, policies and values are compared with observed rewards, MCTS visit distributions and 10-step returns.<br>
There is no reconstruction loss: sᵏ is not trained to reproduce the observation.</sub></p>

### Does the model learn the game? (Yes)

<p align="center">
  <img src="docs/img/model_learning.png" width="900" alt="Left: F1 of brick-hit prediction against k, one line per checkpoint. Right: mean F1 for k = 1 to 5 and greedy score over training">
</p>

<p align="center"><sub>Does the model predict brick hits? From a real position, h encodes the observation once, then g is applied k times with the actions taken. A predicted reward &gt; 0.5 counts as a predicted hit.<br>
Precision = correctly predicted hits / all predicted hits; it is low when the model predicts hits that do not happen (false positives).<br>
Recall = correctly predicted hits / all real hits; it is low when the model misses hits that do happen (false negatives).<br>
F1 = 2 · precision · recall / (precision + recall) combines both. All checkpoints are scored on the same positions.<br>
Left: accuracy drops beyond the training unroll (k &gt; 5, shaded). Right: F1 for k = 1–5 rises from 0.35 to 0.87 along with the score.</sub></p>

## Planning with the learned model

### The plan during play

<p align="center">
  <img src="docs/img/planning.gif" width="860" alt="Left: the environment, with outlined squares at the paddle positions on the most-visited path. Right: root visit shares, the most-visited path, its predicted rewards and the real rewards">
</p>

<p align="center"><sub>32 simulations per move in the learned model; the environment only executes the chosen action.<br>
Left: outline k = paddle position after the first k moves of the most-visited path.<br>
Right: purple = predicted rewards along that path, green = rewards that actually followed.</sub></p>

### More simulations, higher score

<p align="center">
  <img src="docs/img/planning_scaling.png" width="640" alt="Bar chart of greedy score: 14.4 with 0 simulations, 19.1 with 4, 33.1 with 8, 32.4 with 16 and 34.7 with 32">
</p>

<p align="center"><sub>Same final network, only the number of simulations changes: search raises the score from 14.4 (policy network only) to 34.7.</sub></p>

## Learning curves

<p align="center">
  <img src="docs/img/learning_curve.png" width="860" alt="Greedy score rises to about 30 by 0.4M frames and stays near 30 until 1.54M frames; training score jumps at 1.1M frames when the exploration temperature drops">
</p>

<p align="center"><sub>One run (seed 1): 1.54M frames, 192k updates, 97 min on an RTX 3050 laptop GPU. Greedy score (30 games per checkpoint) plateaus at 30 ± 4 from 0.4M frames.<br>
The step at 1.1M frames is the scheduled drop of exploration temperature (1 → 0.5).<br>
Limitations: one seed (earlier seeds differed 3×). About 30% of games stall at 25–30 points without hitting the last brick. Details in <a href="diagnostics/REPORT2.md">REPORT2.md</a>.</sub></p>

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

**Written by me:** the MuZero implementation was written by hand. That covers the MCTS, the three networks, value/reward scaling, the training loop and the CLI (history up to `97310f1`).

**Co-produced with AI agents,** from `3832c17` onwards:

- **Debugging.** The implementation trained but did not beat random play. Agents produced:
  - the static analysis in [`HANDOVER.md`](HANDOVER.md);
  - the diagnostic harness in [`diagnostics/`](diagnostics): toy environments, probes, single-defect patches and regression tests;
  - the reports [REPORT.md](diagnostics/REPORT.md) and [REPORT2.md](diagnostics/REPORT2.md).

  The `fix:` commits (`7f8660e`…`b7bd4f6`) fix the defects found this way.
- **Optimisation without algorithm changes,** each verified against the reference implementation:
  - batched search across parallel games, with lazy expansion (`b91c350`);
  - compiled inference and updates (`jax.jit`, `lax.scan`);
  - the search policy kept on the host (`caaf895`).
- **MinAtar environment wrapper**, the sweep and the experiment configs.
- **This README and its figures,** including `diagnostics/readme_figures.py` and `diagnostics/human_play.py`.

## References

- Schrittwieser et al., *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, Nature 2020 ([arXiv:1911.08265](https://arxiv.org/abs/1911.08265))
- Young & Tian, *MinAtar: An Atari-Inspired Testbed for Thorough and Reproducible Reinforcement Learning Experiments*, 2019 ([arXiv:1903.03176](https://arxiv.org/abs/1903.03176))
