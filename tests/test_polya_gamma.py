# bartz/tests/test_polya_gamma.py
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

"""Tests of Pólya-Gamma draws."""

import numpy as np
import pytest
from jax import ShapeDtypeStruct, eval_shape, jit
from jax import numpy as jnp
from jaxtyping import Float64
from scipy.stats import ks_1samp

from bartz._jaxext import split
from bartz.mcmcstep._polya_gamma import acceptance, polya_gamma
from tests.util import assert_close_matrices


def cdf(x: Float64[np.ndarray, ' n'], logit: float) -> Float64[np.ndarray, ' n']:
    """Integrate the Jacobi right-tail series termwise."""
    k = np.arange(1, 64, 2) * (np.pi / 2)
    rate = 2 * (np.square(k) + (logit / 2) ** 2)
    coefficient = (-1) ** np.arange(k.size) * 4 * np.cosh(logit / 2) * k / rate
    return 1 - np.exp(-x[:, None] * rate) @ coefficient


def test_acceptance() -> None:
    """Resolve the small series correction near the crossover point."""
    x = np.linspace(0.01, 4, 500)
    k = np.arange(1, 32, 2)
    # Use the left series alone, including where the sampler uses the right.
    expected = np.exp((1 - np.square(k)) / (2 * x[:, None])) @ (
        (-1) ** np.arange(k.size) * k
    )
    values = jnp.asarray(x, jnp.float32)
    actual = acceptance(values, jnp.zeros_like(values, bool))
    assert_close_matrices(actual, expected.astype(np.float32), rtol=3e-7)


def test_distribution(keys: split) -> None:
    """Check the CDF, moments and independence on both sides of the tilt switch."""
    logits = np.array([0.0, 0.5, -2.49, 2.5, -3.0, 8.0])
    n = 32768
    values = jnp.broadcast_to(
        jnp.asarray(logits, jnp.float32)[:, None], (logits.size, n)
    )
    draws = np.asarray(jit(polya_gamma)(keys.pop(), values), float)
    assert draws.shape == values.shape
    for x, c in zip(draws, logits, strict=True):
        assert ks_1samp(x, cdf, args=(c,)).pvalue > 1e-6
        if c == 0:
            mean, variance = 0.25, 1 / 24
        else:
            mean = np.tanh(c / 2) / (2 * c)
            variance = (np.sinh(c) - c) / (2 * c**3 * (1 + np.cosh(c)))
        assert abs(x.mean() - mean) < 5 * np.sqrt(variance / n)
        assert abs(x.var() / variance - 1) < 0.1
    assert_close_matrices(np.corrcoef(draws), np.eye(logits.size), rtol=0.05)


def test_extremes(keys: split) -> None:
    """Check sign symmetry and the concentrated large-logit limit."""
    logits = jnp.array([0, 1e-30, 1e-8, 1e3, 1e6, 1e20, 1e35])
    sample = jit(polya_gamma)
    key = keys.pop()
    x = sample(key, logits)
    assert x.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(x) & (x > 0))
    assert_close_matrices(x, sample(key, -logits))
    assert_close_matrices(x[-3:] * logits[-3:], jnp.full(3, 0.5), rtol=0.01)


def test_index_overflow(keys: split) -> None:
    """The final stride can overflow even when all observation indices fit."""
    logits = ShapeDtypeStruct((1_920_000_000,), jnp.float32)
    with pytest.raises(ValueError, match='int32'):
        eval_shape(polya_gamma, keys.pop(), logits)
