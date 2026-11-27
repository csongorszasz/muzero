import jax.numpy as jnp
import jax

def scale(x, eps=0.001):
    """An invertible scaling function."""
    return jnp.sign(x) * (jnp.sqrt(jnp.abs(x) + 1) - 1 + eps * x)

def transform(x):
    """Scalar to discrete probability distribution of integers in [-300, 300]."""
    a = jnp.zeros(601, dtype=jnp.float32)
    whole = jnp.int32(jnp.floor(x))
    decimal = jnp.abs(x - whole)
    low_idx = 300 + whole
    indices = jnp.array([low_idx, low_idx + 1])
    probs = jnp.array([1 - decimal, decimal])
    return a.at[indices].set(probs)

def invert_scale(y, eps=0.001):
    """The inverse function of `scale`."""
    return jnp.sign(y) * (((jnp.sqrt(1 + 4 * eps * (jnp.abs(y) + 1 + eps)) - 1) / (2 * eps))**2 - 1)

def invert_transform(y):
    """Converts a discrete probability distribution corresponding to integers in [-300, 300] back into a scalar."""
    # calculate expected value
    indices = jnp.arange(-300, 301, dtype=jnp.float32)
    expected_value = jnp.sum(indices * y, axis=-1)
    return expected_value
    


def spatial_min_max(x):
    """Per-channel minimum and maximum over the spatial axes (H, W) of (..., H, W, C) arrays, keepdims.

    Picks the extreme elements by argmin/argmax + take_along_axis instead of jnp.min/jnp.max. Forward values are
    identical; the gradient goes to exactly one element. (jnp.max's gradient divides by the number of elements equal
    to the maximum; under jit, XLA can recompute the operand in a different fusion so that no element compares equal,
    giving 0/0 = NaN gradients.)
    """
    H, W, C = x.shape[-3:]
    flat = x.reshape(x.shape[:-3] + (H * W, C))
    i_min = jnp.argmin(flat, axis=-2, keepdims=True)
    i_max = jnp.argmax(flat, axis=-2, keepdims=True)
    mn = jnp.take_along_axis(flat, i_min, axis=-2)
    mx = jnp.take_along_axis(flat, i_max, axis=-2)
    return mn.reshape(x.shape[:-3] + (1, 1, C)), mx.reshape(x.shape[:-3] + (1, 1, C))
