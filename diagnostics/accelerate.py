"""Performance-only: compile the networks' forward passes with nnx.jit.

Same ops, same state updates (BatchNorm batch stats are propagated by nnx.jit). When already
inside a trace (e.g. the repo's jitted `_train_step`) the original eager __call__ is used so the
training graph is exactly the repo's. Equivalence vs. eager is checked by `verify.py`.
"""
import jax
from flax import nnx

from src.abstractstatemanager.neuralnetwork.flax.atari.representation import Representation
from src.abstractstatemanager.neuralnetwork.flax.atari.dynamics import Dynamics
from src.abstractstatemanager.neuralnetwork.flax.atari.prediction import Prediction


def _wrap(cls):
    orig = cls.__call__
    jitted = nnx.jit(orig)

    def __call__(self, x):
        if isinstance(x, jax.core.Tracer):
            return orig(self, x)
        return jitted(self, x)

    __call__.__wrapped__ = orig
    cls.__call__ = __call__


def install():
    for c in (Representation, Dynamics, Prediction):
        _wrap(c)
