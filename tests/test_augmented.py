# bartz/tests/test_augmented.py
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

"""Test Gaussian augmentation for grouped binomial BART."""

import numpy
import pytest
from jax import numpy as jnp
from scipy.special import expit, ndtr, roots_hermitenorm

from bartz._jaxext import split
from bartz.mcmcloop import MainTrace, evaluate_trace, run_mcmc
from bartz.mcmcstep._augmented import Link, init_augmented, step_augmented
from bartz.mcmcstep._rebuild import rebuild_derived
from bartz.mcmcstep._step import apply_moves_to_leaf_sums
from tests.util import assert_array_equal, assert_close_matrices


@pytest.mark.parametrize('link', ['probit', 'logit'])
def test_reference_posterior(keys: split, link: Link) -> None:
    """Compare posterior tree and probability means with Gaussian quadrature."""
    x = numpy.array([[0, 1]], numpy.uint8)
    offset, sd, base = 0.4, 0.85, 0.4
    state = init_augmented(
        x,
        [1, 6],
        [5, 9],
        link=link,
        max_split=numpy.array([1], numpy.uint8),
        offset=offset,
        num_trees=1,
        max_depth=1,
        base=base,
        tau_num=sd,
        k=1.0,
        num_chains=32,
    )
    result = run_mcmc(keys.pop(), state, 1024, n_burn=64, step=step_augmented)
    trace = result.main_trace
    assert isinstance(trace, MainTrace)
    inverse = expit if link == 'logit' else ndtr
    prob = inverse(numpy.asarray(evaluate_trace(jnp.asarray(x), trace)))
    grown = numpy.asarray(trace.split_tree[:, :, 0, 1], bool)
    estimates = numpy.stack(
        [
            grown.mean(axis=1),
            prob[:, :, 0].mean(axis=1, where=grown),
            prob[:, :, 1].mean(axis=1, where=grown),
            prob[:, :, 0].mean(axis=1, where=~grown),
        ]
    )

    z, w = roots_hermitenorm(100)
    p = inverse(offset + sd * z)
    w /= w.sum()
    left, right = p * (1 - p) ** 4, p**6 * (1 - p) ** 3
    parent = left * right
    split_mass = base * (w @ left) * (w @ right)
    root_mass = (1 - base) * (w @ parent)
    target = numpy.array(
        [
            split_mass / (split_mass + root_mass),
            *((w * p) @ lk / (w @ lk) for lk in (left, right, parent)),
        ]
    )
    se = estimates.std(axis=1, ddof=1) / numpy.sqrt(32)
    assert numpy.all(numpy.abs(estimates.mean(axis=1) - target) < 5 * se)


@pytest.mark.parametrize('link', ['probit', 'logit'])
def test_grouped_forest(keys: split, link: Link) -> None:
    """Check the prior and rebuild a split forest after the residual refresh."""
    # Exercise a full batch of Pólya-Gamma precision reductions and its tail.
    num_trees = 129 if link == 'logit' else 3
    state = init_augmented(
        numpy.array([[0, 0, 1, 2, 2], [0, 1, 0, 0, 1]], numpy.uint8),
        [0, 0, 1, 12, 18],
        [1, 15, 8, 12, 21],
        link=link,
        max_split=numpy.array([2, 1], numpy.uint8),
        num_trees=num_trees,
        max_depth=2,
    )
    inverse = expit if link == 'logit' else ndtr
    assert inverse(state.forest.offset.item()) == pytest.approx(31 / 57)
    precision = numpy.pi / 18 if link == 'logit' else 4 / 9
    prior = state.forest.sum_trees_prior_cov_inv
    assert prior.value.item() == pytest.approx(precision)
    assert state.forest.leaf_indices.shape == (num_trees, 5)
    result = run_mcmc(keys.pop(), state, 129, step=step_augmented)
    final = result.final_state
    assert final.config.steps_done == 129
    forest = final.forest
    assert forest.split_tree.any()
    assert forest.count_tree is not None
    counts = apply_moves_to_leaf_sums(
        forest.count_tree, forest.to_prune, forest.move_node
    )
    resid = final.resid.copy()
    affluent = forest.affluence_tree.copy()
    rebuilt = rebuild_derived(final)
    assert_close_matrices(resid, rebuilt.resid, rtol=1e-5)
    assert rebuilt.forest.count_tree is not None
    assert_array_equal(counts, rebuilt.forest.count_tree)
    assert_array_equal(affluent, rebuilt.forest.affluence_tree)


@pytest.mark.parametrize(('link', 'max_split'), [('logit', 0), ('probit', 1)])
def test_blocked_split(keys: split, link: Link, max_split: int) -> None:
    """Refresh the root when no split is available or a child is too small."""
    state = init_augmented(
        numpy.array([[0, max_split]], numpy.uint8),
        [0, 0],
        [1, 11],
        link=link,
        max_split=numpy.array([max_split], numpy.uint8),
        num_trees=3,
        max_depth=2,
    )
    inverse = expit if link == 'logit' else ndtr
    assert inverse(state.forest.offset.item()) == pytest.approx(1 / 13)
    result = run_mcmc(keys.pop(), state, 128, step=step_augmented)
    trace = result.main_trace
    assert isinstance(trace, MainTrace)
    assert not trace.split_tree.any()
    assert jnp.all(trace.leaf_tree[:, :, 0].std(axis=0) > 0)
    final = result.final_state
    assert final.config.steps_done == 128
    assert jnp.all(final.forest.to_prune == bool(max_split))
    resid = final.resid.copy()
    assert_close_matrices(resid, rebuild_derived(final).resid, rtol=1e-6)
