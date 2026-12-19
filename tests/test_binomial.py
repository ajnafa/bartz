# bartz/tests/test_binomial.py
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

"""Test grouped binomial logit BART."""

from pathlib import Path

import numpy
import pandas as pd
import pytest
from jax import numpy as jnp
from jax import random
from jaxtyping import Float
from numpy.typing import ArrayLike as CountsLike
from scipy.special import expit
from scipy.stats import norm

from bartz import Bart, OutcomeType, SparseConfig
from bartz._jaxext import split
from bartz.mcmcloop import MainTrace, evaluate_trace, run_mcmc
from bartz.mcmcstep._binomial import (
    BinomialState,
    LeafData,
    init_binomial,
    logit_terms,
    step_binomial,
)
from bartz.mcmcstep._moves import propose_moves
from bartz.mcmcstep._rebuild import rebuild_derived
from bartz.mcmcstep._step import apply_moves_to_leaf_sums, prepare_moves
from tests.util import assert_array_equal, assert_close_matrices


@pytest.mark.parametrize(
    ('successes', 'trials'),
    [
        ([], []),
        ([0], [1, 1]),
        ([1, 1], [2]),
        ([[1, 1]], [2, 2]),
        ([1, 1], [[2, 2]]),
        ([1, 1], [2, 0]),
        ([-1, 1], [2, 2]),
        ([3, 1], [2, 2]),
        ([1.5, 1], [2, 2]),
        ([1, 1], [2, 2.5]),
        ([numpy.nan, 1], [2, 2]),
        ([1, 1], [2, numpy.inf]),
        ([2**24 + 1, 1], [2**24, 1]),
        ([0, 1], [2**31 - 1, 1]),
        ([0, 1], [2**32 - 1, 1]),
        ([0, 1], [2**64 - 1, 2]),
        (numpy.array([2**32, 1], numpy.float32), [1, 2]),
    ],
)
def test_invalid_counts(successes: CountsLike, trials: CountsLike) -> None:
    """Reject malformed counts before casting to JAX arrays."""
    with pytest.raises(ValueError, match=r'count|trials'):
        init_binomial(
            numpy.array([[0, 1]], numpy.uint8),
            successes,
            trials,
            max_split=numpy.array([1], numpy.uint8),
        )


def test_trial_counts(keys: split) -> None:
    """Count trials for both root eligibility and proposed child sizes."""
    state = init_binomial(
        numpy.array([[0, 1]], numpy.uint8),
        [1, 5],
        [8, 8],
        max_split=numpy.array([1], numpy.uint8),
        num_trees=1,
        max_depth=1,
        min_points_per_decision_node=10,
        min_points_per_leaf=5,
    )
    assert state.forest.count_tree is not None
    assert_array_equal(state.forest.count_tree, jnp.array([[16, 0]], jnp.uint32))
    assert state.forest.affluence_tree[0, 1]
    assert_array_equal(state.y, jnp.zeros(2))
    assert_close_matrices(
        -state.resid * state.resid_unit, jnp.full(2, numpy.log(6 / 10)), rtol=1e-6
    )
    state, moves, _ = prepare_moves(state, propose_moves(keys.pop(), state.forest))
    assert moves.grow.item()
    assert moves.allowed.item()
    assert state.forest.count_tree is not None
    assert_array_equal(state.forest.count_tree, jnp.array([[8, 8]], jnp.uint32))


@pytest.mark.parametrize(('successes', 'max_split'), [(0, 0), (2**31 - 1, 1)])
def test_extreme_offset(successes: int, max_split: int) -> None:
    """All-success and all-failure groups retain a finite offset."""
    state = init_binomial(
        numpy.array([[0]], numpy.uint8),
        [successes],
        [2**31 - 1],
        max_split=numpy.array([max_split], numpy.uint8),
        num_trees=1,
        num_chains=2,
    )
    assert state.forest.affluence_tree.any() == bool(max_split)
    assert abs(state.forest.offset.item()) == pytest.approx(numpy.log(2**31 - 1))
    assert (state.forest.offset > 0) == bool(successes)
    state = rebuild_derived(state)
    assert state.forest.affluence_tree.any() == bool(max_split)
    assert state.forest.count_tree is not None
    assert_array_equal(
        state.forest.count_tree[..., 0], numpy.full((2, 1), 2**31 - 1, numpy.uint32)
    )


def test_logit_terms() -> None:
    """Compare grouped terms with expanded Bernoulli observations."""
    logits = numpy.array([-100.0, -20.0, -0.7, 1.0, 20.0, 100.0])
    trials = numpy.array([4, 8, 13, 3, 6, 2])
    successes = numpy.array([1, 0, 7, 1, 6, 1])
    grouped = logit_terms(
        jnp.asarray(logits), jnp.asarray(successes), jnp.asarray(trials)
    )
    y = numpy.concatenate(
        [numpy.arange(n) < s for s, n in zip(successes, trials, strict=True)]
    )
    f = numpy.repeat(logits, trials)
    expanded = (
        -numpy.logaddexp(0, numpy.where(y, -f, f)),
        numpy.where(y, expit(-f), -expit(f)),
        expit(-f) * expit(f),
    )
    for terms, reference in zip(grouped, expanded, strict=True):
        assert jnp.all(jnp.isfinite(terms))
        expected = numpy.add.reduceat(reference, trials.cumsum() - trials)
        for value, target in zip(terms, expected, strict=True):
            assert value.item() == pytest.approx(target, rel=1e-6, abs=1e-37)


def test_rare_event_proposal() -> None:
    """Clipping reaches the rare-event mode and flags a distant mode."""
    prior = 200 * (2 * numpy.sqrt(2 * numpy.pi) / 12) ** 2
    data = LeafData(
        jnp.array([numpy.log(1 / 99), -20.0]),
        jnp.array([500, 10_000]),
        jnp.array([10_000, 10_000]),
        jnp.arange(2, dtype=jnp.uint8),
        jnp.arange(2),
        jnp.asarray(prior, jnp.float32),
    )
    proposal = data.fit(2)
    assert proposal.mean[0].item() == pytest.approx(1.53195, abs=5e-5)
    p = expit(numpy.log(1 / 99) + proposal.mean[0].item())
    assert proposal.precision[0].item() == pytest.approx(prior + 10_000 * p * (1 - p))
    assert not proposal.capped[0]
    assert proposal.capped[1]
    assert proposal.mean[1].item() == 8.0


def test_reverse_ratio() -> None:
    """Both directions include the normalized prior and proposal densities."""
    data = LeafData(
        jnp.array([0.1, -0.7]),
        jnp.array([1, 5]),
        jnp.array([8, 8]),
        jnp.arange(2, dtype=jnp.uint8),
        jnp.arange(2),
        jnp.asarray(4.0),
    )
    proposal = data.fit(2)
    values = numpy.array([-0.7, 0.5, -0.2])
    logits = numpy.array([0.1, -0.7])
    y = numpy.array([1, 5])

    def likelihood(f: Float[numpy.ndarray, ' n']) -> float:
        return (y * f - 8 * numpy.logaddexp(0, f)).sum()

    correction = norm.logpdf(values, scale=0.5) - norm.logpdf(
        values, proposal.mean, 1 / numpy.sqrt(proposal.precision)
    )
    expected = (
        0.4
        + correction[:2].sum()
        - correction[2]
        + likelihood(logits + values[:2])
        - likelihood(logits + values[2])
    )
    parent = jnp.full(2, values[2])
    children = jnp.asarray(values[:2])
    grow = data.move_ratio(True, 0.4, proposal, parent, jnp.append(children, 9.0))
    prune = data.move_ratio(
        False, 0.4, proposal, children, jnp.array([8.0, 9.0, values[2]])
    )
    assert grow.item() == pytest.approx(expected, abs=2e-6)
    assert prune.item() == pytest.approx(-expected, abs=2e-6)


@pytest.mark.parametrize('expanded', [False, True])
def test_reference_posterior(keys: split, *, expanded: bool) -> None:
    """Check quadrature against independent chains in Monte Carlo standard errors."""
    x = numpy.array([[0, 1]], numpy.uint8)
    state = init_binomial(
        x.repeat(8, axis=1) if expanded else x,
        [1] + [0] * 7 + [1] * 5 + [0] * 3 if expanded else [1, 5],
        [1] * 16 if expanded else [8, 8],
        max_split=numpy.array([1], numpy.uint8),
        offset=0.0,
        num_trees=1,
        max_depth=1,
        base=0.5,
        tau_num=1.0,
        k=1.0,
        num_chains=32,
    )
    result = run_mcmc(keys.pop(), state, 1024, n_burn=64, step=step_binomial)
    trace = result.main_trace
    assert isinstance(trace, MainTrace)
    prob = expit(numpy.asarray(evaluate_trace(jnp.asarray(x), trace)))
    grown = numpy.asarray(trace.split_tree[:, :, 0, 1], bool)
    estimates = numpy.stack(
        [
            grown.mean(axis=1),
            prob[:, :, 0].mean(axis=1, where=grown),
            prob[:, :, 1].mean(axis=1, where=grown),
            prob[:, :, 0].mean(axis=1, where=~grown),
        ]
    )
    target = numpy.array([0.75160336, 0.26438906, 0.58080029, 0.40129664])
    se = estimates.std(axis=1, ddof=1) / numpy.sqrt(32)
    assert numpy.all(numpy.abs(estimates.mean(axis=1) - target) < 5 * se)
    final = result.final_state
    assert isinstance(final, BinomialState)
    assert jnp.all(final.scoring_count == 3 * (1024 + 64))
    assert not final.scoring_capped.any()


@pytest.mark.parametrize('max_split', [0, 1])
def test_blocked_split(keys: split, max_split: int) -> None:
    """A missing rule or too few trials in a child still allows leaf refresh."""
    state = init_binomial(
        numpy.array([[0, max_split]], numpy.uint8),
        [0, 11],
        [1, 11],
        max_split=numpy.array([max_split], numpy.uint8),
        num_trees=3,
        max_depth=2,
    )
    result = run_mcmc(keys.pop(), state, 32, step=step_binomial)
    trace = result.main_trace
    assert isinstance(trace, MainTrace)
    assert not trace.split_tree.any()
    assert jnp.all(trace.leaf_tree[:, :, 0].std(axis=0) > 0)
    final = result.final_state
    forest = final.forest
    assert forest.count_tree is not None
    assert jnp.all(forest.to_prune == bool(max_split))
    if max_split:
        assert_array_equal(forest.leaf_tree[:, 0], forest.leaf_tree[:, 1])
        assert_array_equal(forest.count_tree[:, 1], jnp.full(3, 11, jnp.uint32))
    resid = final.resid.copy()
    rebuilt = rebuild_derived(final)
    assert_close_matrices(resid, rebuilt.resid, rtol=1e-5)
    assert rebuilt.forest.count_tree is not None
    assert_array_equal(rebuilt.forest.count_tree[:, 0], jnp.full(3, 12, jnp.uint32))
    assert not rebuilt.forest.count_tree[:, 1:].any()


def test_rebuild_forest(keys: split) -> None:
    """Check trial counts and logits by traversing a nontrivial forest."""
    state = init_binomial(
        numpy.array([[0, 0, 1, 2, 2], [0, 1, 0, 0, 1]], numpy.uint8),
        [0, 0, 1, 12, 18],
        [1, 15, 8, 12, 21],
        max_split=numpy.array([2, 1], numpy.uint8),
        num_trees=3,
        max_depth=2,
    )
    result = run_mcmc(keys.pop(), state, 32, step=step_binomial)
    final = result.final_state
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


@pytest.mark.parametrize(
    'settings',
    [
        dict(outcome_type='binary', trials=numpy.ones(2)),
        dict(outcome_type='continuous', trials=numpy.ones(2)),
        dict(
            outcome_type=['binary', 'binomial'],
            trials=None,
            y_train=numpy.zeros((2, 2), numpy.float32),
        ),
        dict(outcome_type=['binomial'], trials=None),
        dict(trials=None),
        dict(trials=numpy.array([2**24, 1]), y_train=numpy.array([2**24 + 1, 0])),
        dict(trials=numpy.array([2**31 - 1, 1])),
        dict(trials=numpy.array([2.0, 1.000000001])),
        dict(y_train=numpy.array([0.0, 1.000000001])),
        dict(y_train=numpy.array([[0, 1]], numpy.float32)),
        dict(error_scale=numpy.ones(2)),
        dict(missing=numpy.zeros(2, bool)),
        dict(sparse=SparseConfig(enabled=True)),
        dict(sigma_mu_df=3.0),
        dict(sigma_init=1.0),
        dict(sigma_scale=1.0),
        dict(num_data_devices=2),
        dict(init_kw=dict(resid_dtype=jnp.float16)),
        dict(init_kw=dict(missing=numpy.zeros(2, bool))),
        dict(run_mcmc_kw=dict(step=step_binomial)),
    ],
)
def test_binomial_settings(settings: dict) -> None:
    """Check the public interface before counts are cast to float32."""
    kw: dict = dict(
        outcome_type='binomial', trials=numpy.ones(2), y_train=numpy.arange(2)
    )
    with pytest.raises(ValueError, match=r'binomial|trials|count'):
        Bart(numpy.array([[0, 1]]), **dict(kw, **settings))


def test_binomial_fit(keys: split, tmp_path: Path) -> None:
    """Count trials for splits, retain groups for predictions and archive the fit."""
    x = pd.DataFrame(dict(x=[0, 1]))
    fit = Bart(
        x,
        pd.Series([1, 19]),
        trials=pd.Series([20, 22]),
        outcome_type=OutcomeType.binomial,
        num_trees=6,
        maxdepth=2,
        num_chains=2,
        init_kw=dict(leaf_dtype=jnp.float16),
        n_burn=125,
        n_save=8,
        precompute_predict_train=True,
        printevery=None,
        seed=keys.pop(),
    )
    state = fit._mcmc_state
    assert isinstance(state, BinomialState)
    assert state.forest.offset.item() == pytest.approx(numpy.log(20 / 22))
    assert state.forest.leaf_indices.shape == (2, 6, 2)
    assert state.forest.count_tree is not None
    assert_array_equal(
        state.forest.count_tree.sum(-1), numpy.full((2, 6), 42, numpy.uint32)
    )
    assert state.forest.split_tree.any()
    draws = fit.predict(x, kind='latent_samples')
    assert draws.shape == (16, 2)
    assert_close_matrices(fit.predict('train', kind='latent_samples'), draws, rtol=1e-5)
    path = tmp_path / 'binomial.npz'
    fit.save_npz(path)
    restored = Bart.load_npz(path)
    probabilities = restored.predict(x)
    assert_close_matrices(probabilities, expit(numpy.asarray(draws)).mean(0), rtol=1e-5)
    assert probabilities[0] < probabilities[1]


def test_binomial_stride_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject index overflow before allocating a per-trial array."""

    def fail_repeat(*_args: object, **_kwargs: object) -> None:
        pytest.fail('trial index array allocated before validation')

    monkeypatch.setattr(numpy, 'repeat', fail_repeat)
    with pytest.raises(ValueError, match='int32'):
        Bart(
            numpy.array([[0, 1]]),
            numpy.array([0, 1]),
            trials=numpy.array([1_920_000_000, 1]),
            outcome_type='binomial',
            num_chains=None,
        )


def test_grouped_bernoulli_equivalence(keys: split) -> None:
    """Match a grouped fit to individual Bernoulli trials with the same splits."""
    x = numpy.array([[0, 1]])
    successes = numpy.array([1, 6])
    trials = numpy.array([5, 9])
    expanded = numpy.concatenate(
        [numpy.arange(m) < y for y, m in zip(successes, trials, strict=True)]
    ).astype(numpy.int32)
    kw: dict = dict(
        outcome_type='binomial',
        num_trees=1,
        maxdepth=1,
        n_burn=8,
        n_save=16,
        num_chains=None,
        num_data_devices=1,
        offset=0.4,
        tau_num=0.85,
        k=1.0,
        printevery=None,
    )
    key = keys.pop()
    grouped = Bart(x, successes, trials=trials, seed=random.clone(key), **kw)
    individual = Bart(
        numpy.repeat(x, trials, axis=1),
        expanded,
        trials=numpy.ones_like(expanded),
        seed=key,
        **kw,
    )
    assert grouped._mcmc_state.forest.offset.item() == pytest.approx(0.4)
    assert_close_matrices(
        grouped.predict('train', kind='latent_samples'),
        individual.predict(x, kind='latent_samples'),
        rtol=1e-5,
    )
