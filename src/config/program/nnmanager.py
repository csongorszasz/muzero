from ..base import StrictConfigModel


class NNManagerConfig(StrictConfigModel):
    look_back: int = 7
    rng_seed: int = 0
    representation: str = "weights/representation.params"
    dynamics: str = "weights/dynamics.params"
    prediction: str = "weights/prediction.params"