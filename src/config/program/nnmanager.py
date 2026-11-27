from ..base import StrictConfigModel


class NNManagerConfig(StrictConfigModel):
    look_back: int = 7
    rng_seed: int = 0
    representation: str = "weights/representation.params"
    dynamics: str = "weights/dynamics.params"
    prediction: str = "weights/prediction.params"
    learning_rate: float = 3e-4
    lr_decay_steps: int | None = None  # exponential decay lr * lr_decay_rate^(update / lr_decay_steps), as in MuZero; None = constant
    lr_decay_rate: float = 0.1
    weight_decay: float = 1e-4
    bn_momentum: float = 0.99  # BatchNorm running-average momentum (used for acting/search in eval mode)
    value_loss_weight: float = 1.0  # MuZero uses 1; MuZero Reanalyse / EfficientZero use 0.25
    channels: int = 32  # width of the MinAtar networks (the Atari networks have a fixed architecture)
    blocks: int = 2  # residual blocks in the MinAtar representation and dynamics networks