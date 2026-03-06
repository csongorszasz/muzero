# Directory structure

- YYYYMMDDHHMMSS/ ___#folder containing a particular program version, folder name denotes creation time___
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
    representation:
      parameters: . # path to file containing parameters of representation neural net
    dynamics:
      parameters: . # path to file containing parameters of dynamics neural net
    prediction:
      parameters: . # path to file containing parameters of prediction neural net
```

### `training_parameters.yaml`
```yaml
training:
    episodes: .
    simulation_steps: .
```