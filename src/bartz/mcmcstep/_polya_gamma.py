# bartz/src/bartz/mcmcstep/_polya_gamma.py
#
# Copyright (c) 2026, The Bartz Contributors
#
# This file is part of bartz.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Devroye sampling for the Pólya-Gamma augmentation."""

import math

from jax import lax, random
from jax import numpy as jnp
from jaxtyping import Array, Bool, Float32, Int32, Key

from bartz._jaxext import split
from bartz._jaxext._autobatch import vary, varying_axes

DELTA = math.pi**2 / 4 - 2


def propose(
    key: Key[Array, ''], z: Float32[Array, ' n']
) -> tuple[Float32[Array, ' n'], Bool[Array, ' n']]:
    """Propose Jacobi draws and test against their alternating density series.

    See Polson, Scott & Windle (2013), §4 and supplement S1,
    https://arxiv.org/pdf/1205.0310. Use a single untruncated inverse Gaussian
    envelope to avoid rejection loops inside the proposal.
    """
    # Draw IG(mu, 1) by algorithm 3, using the reciprocal root to avoid
    # cancellation. A stronger tilt keeps acceptance above 82% near zero.
    boost = z < 1.25
    mu = jnp.where(
        boost,
        lax.rsqrt(jnp.square(jnp.minimum(z, 1.25)) + DELTA),
        jnp.reciprocal(jnp.maximum(z, 1.25)),
    )
    keys = split(key, 3)
    y = 0.5 * mu * jnp.square(random.normal(keys.pop(), z.shape, z.dtype))
    root = 1 + y + jnp.sqrt(y * (2 + y))
    lower = random.uniform(keys.pop(), z.shape, z.dtype) * (1 + root) < root
    x = jnp.where(lower, mu / root, mu * root)
    accept = random.uniform(keys.pop(), z.shape, z.dtype) < acceptance(x, boost)
    return x, accept | ~jnp.isfinite(z)


def acceptance(
    x: Float32[Array, ' n'], boost: Bool[Array, ' n']
) -> Float32[Array, ' n']:
    """Evaluate the Jacobi density relative to its envelope."""
    # The first term of the left series is proportional to the proposal
    # times exp(delta*x/2) when boosted. The right/left log ratio h is
    # decreasing and vanishes at 2/pi. With the boost, h + delta*x/2
    # has derivative -(2x-1)(x-1)/(2x^2), hence peaks at x=1 on the right.
    right = jnp.maximum(x, 2 / math.pi)
    h = 1.5 * jnp.log(math.pi / 2 * right) + 0.5 / right - math.pi**2 / 8 * right
    peak = 1.5 * math.log(math.pi / 2) - 0.5
    log_ratio = h + jnp.where(boost, DELTA / 2 * x - peak, 0.0)

    # Divide by the leading term. The alternating bounds after terms 2 and
    # 3 differ by 7*q^6 <= 7*exp(-12*pi) < 3.0e-16, identical in float32.
    q = jnp.exp(-jnp.maximum(4 / x, math.pi**2 * x))
    correction = 1 - 3 * q + 5 * q * jnp.square(q)
    return jnp.exp(log_ratio) * correction


Carry = tuple[Key[Array, ''], Int32[Array, ' lanes'], Float32[Array, ' n']]


def num_lanes(size: int) -> int:
    """Check the final proposal stride before allocating per-trial arrays."""
    # Give each lane several observations so a few rejections don't trigger
    # repeated proposals for the entire array. Interleave for coalesced reads.
    lanes = min(size, max(16384, math.ceil(size / 8)))
    if size - 1 + lanes > jnp.iinfo(jnp.int32).max:
        msg = 'final Pólya-Gamma sampler stride exceeds the int32 index range'
        raise ValueError(msg)
    return lanes


def polya_gamma(
    key: Key[Array, ''], logits: Float32[Array, '*shape']
) -> Float32[Array, '*shape']:
    """Draw independent PG(1, logit) values.

    For absolute logits above roughly 4e37, draws can underflow to zero
    on GPUs that flush float32 subnormals.
    """
    lanes = num_lanes(logits.size)
    z = 0.5 * jnp.abs(logits.ravel())

    def step(carry: Carry) -> Carry:
        key, index, draws = carry
        keys = split(key)
        x, accept = propose(keys.pop(), z[index])
        draws = draws.at[index].set(x, unique_indices=True, mode='drop')
        return keys.pop(), index + lanes * (accept & (index < z.size)), draws

    # Each chain advances its own lane indices on a sharded mesh.
    index = jnp.arange(lanes, dtype=jnp.int32)
    axes = tuple(varying_axes(z))
    init = key, vary(index, axes) if axes else index, jnp.zeros_like(z)
    _, _, draws = lax.while_loop(lambda c: jnp.any(c[1] < z.size), step, init)
    return 0.25 * draws.reshape(logits.shape)
