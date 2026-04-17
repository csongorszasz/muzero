from ..base import StrictConfigModel


class NNManagerConfig(StrictConfigModel):
    representation: str = "weights/representation.params"
    dynamics: str = "weights/dynamics.params"
    prediction: str = "weights/prediction.params"