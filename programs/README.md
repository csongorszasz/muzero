# Directory structure

- YYYYMMDDHHMMSS/ ___#folder containing a particular instance of a program, folder name denotes creation time___
    - program_config.yaml
    - training_history/
        - \<nr_of_training_run\>/ ___#starting from 0___
            - program_config_before_training_run.yaml ___#to facilitate rollback___
            - training_parameters.yaml ___#settings of this training run___
        - ...
    - README.md ___#notes, observations___
- ...

---
### `program_config.yaml`
```yaml
program:
  metadata:
    created: . # timestamp of creation time
    simulator: . # identifier of world simulator this muzero instance belongs to
    trained:
      episodes: . # training duration in episodes
      seconds: . # training duration in seconds
  nnmanager:
    representation: . # path to file containing parameters of representation neural net
    dynamics: . # path to file containing parameters of dynamics neural net
    prediction: . # path to file containing parameters of prediction neural net
```

### `training_parameters.yaml`
```yaml
training:
    episodes: .
    episode_steps: .
    training_interval: . # how frequently to update the composite neural nets
    mcts_searches: . # number of searches in the u-MCTS tree (u-Tree)
    max_search_depth: . # in a u-Tree
    action_set: . # complete set of actions
    batch_size: .
```