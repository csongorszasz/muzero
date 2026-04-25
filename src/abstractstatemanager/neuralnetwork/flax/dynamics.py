from flax import nnx

class Dynamics(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        
    def __call__(self, x):
        pass