"""Harness-only counterfactual patches (runtime monkeypatches, never written into src/).

All patches from the bug hunt (rng, qreward, minmax, reprnorm, history, valuetarget, unvisited,
zeroinit, losssum) are now fixed in src/ and were removed. New counterfactuals go here.
"""

PATCHES = dict()


def apply(names, ctx):
    for n in names:
        PATCHES[n](ctx)
