# Directory structure

- \<program_name\>/ ___#program instance___
    - program.yaml ___#program metadata___
    - weights/ ___#neural network weights___
    - training_history/
        - \<training_run_nr\>/ ___#numbering starts from 0___
            - training.yaml ___#settings of this training run___
            - weights_old/ ___#old neural network weights___
            - program_old.yaml ___#program metadata before the training run___
        - ...
    - README.md ___#notes, observations___
- ...

---
### `program.yaml`
```yaml
metadata:
    created: . # timestamp of creation time
    simulator: . # identifier of world simulator
    full_action_space: bool
    grayscale: bool
    trained:
        episodes: . # training duration in episodes
        seconds: . # training duration in seconds
nnmanager:
    look_back: int
    rng_seed: int
    representation: . # path to file containing parameters of representation neural net
    dynamics: . # path to file containing parameters of dynamics neural net
    prediction: . # path to file containing parameters of prediction neural net
```

### `training.yaml`
```yaml
episodes: .
episode_steps: .
training_interval: . # neural net weight update frequency
mcts_searches: . # number of searches in the u-MCTS tree (u-Tree)
max_search_depth: . # in a u-Tree
discount: . # discount factor
action_set: . # complete set of actions
batch_size: .
```