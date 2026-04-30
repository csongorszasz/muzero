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
    
