from flax import nnx

class ResBlock(nnx.Module):
    """A residual block implementation specific to MuZero's network architecture."""
    def __init__(self, in_channels: int, out_channels: int, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(in_features=in_channels,
                        out_features=out_channels,
                        kernel_size=(3, 3),
                        strides=(1, 1),
                        padding="SAME",
                        rngs=rngs)
        self.norm1 = nnx.BatchNorm(out_channels, rngs=rngs)
        self.conv2 = nnx.Conv(in_features=out_channels,
                        out_features=out_channels,
                        kernel_size=(3, 3),
                        strides=(1, 1),
                        padding="SAME",
                        rngs=rngs)
        self.norm2 = nnx.BatchNorm(out_channels, rngs=rngs)

    def __call__(self, x):
        identity = x
        x = nnx.relu(self.norm1(self.conv1(x)))
        x = nnx.relu(self.norm2(self.conv2(x)) + identity)
        return x