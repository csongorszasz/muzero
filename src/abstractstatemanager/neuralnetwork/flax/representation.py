from flax import nnx
from functools import partial
from .resblock import ResBlock

class Representation(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        super().__init__()
        self.conv1 = nnx.Conv(3, 128, (3,3), 2, padding="SAME", rngs=rngs)
        self.conv2 = nnx.Conv(3, 256, (3,3), 2, padding="SAME", rngs=rngs)
        self.res1 = nnx.List([
            ResBlock(128, 128),
            ResBlock(128, 128)
        ])
        self.res2 = nnx.List([
            ResBlock(256, 256),
            ResBlock(256, 256),
            ResBlock(256, 256)
        ])
        self.res3 = nnx.List([
            ResBlock(256, 256),
            ResBlock(256, 256),
            ResBlock(256, 256)
        ])
        self.avg_pool = partial(nnx.avg_pool, window_shape=(2,2), strides=(2,2), padding="SAME")

    def __call__(self, x):
        # expect 96x96 spatial resolution and 128 planes (32 RGB history frames + 32 actions)
        x = self.conv1(x) # 48x48x128
        x = self.res1(x)
        x = self.conv2(x) # 24x24x256
        x = self.res2(x)
        x = self.avg_pool(x)
        x = self.res3(x)
        x = self.avg_pool(x)
        return x # expected final spatial resolution 6x6; depth=?
