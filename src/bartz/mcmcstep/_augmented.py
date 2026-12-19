# bartz/src/bartz/mcmcstep/_augmented.py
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

"""Grouped binomial BART via Gaussian data augmentation."""

from dataclasses import replace
from typing import Literal

import numpy
from jax import lax
from jax import numpy as jnp
from jax.ops import segment_sum
from jaxtyping import Array, Bool, Float32, Int32, Key, UInt
from numpy.typing import ArrayLike as CountsLike
from scipy.special import ndtri

from bartz._jaxext import forbid_x64, jit, sliced_map, split, truncated_normal_onesided
from bartz.mcmcstep._binomial import LOGIT_TAU_NUM, BinomialState, init_binomial
from bartz.mcmcstep._moves import propose_moves
from bartz.mcmcstep._polya_gamma import num_lanes, polya_gamma
from bartz.mcmcstep._state import (
    ArrayLike,
    State,
    leaf_prior_precision,
    shard_map_state,
    split_key_for_chains,
    vmap_chains,
)
from bartz.mcmcstep._step import (
    ParallelStageOut,
    accept_moves_final_stage,
    accept_moves_sequential_stage,
    precompute_leaf_terms,
    precompute_likelihood_terms,
    prepare_moves,
    step_config,
    sum_resid,
)
from bartz.npz import serializable

Link = Literal['probit', 'logit']


@serializable
class AugmentedState(BinomialState):
    """Only the latent draws have one entry per trial."""

    group: Int32[Array, ' total']
    """Group index of each trial."""

    failure: Bool[Array, ' total'] | None
    """Truncate above zero for failures, or None for logit."""


def init_augmented(
    X: UInt[ArrayLike, 'p n'],
    successes: CountsLike,
    trials: CountsLike,
    *,
    max_split: UInt[ArrayLike, ' p'],
    link: Link = 'logit',
    offset: float | None = None,
    num_trees: int = 200,
    max_depth: int = 6,
    base: float = 0.95,
    power: float = 2.0,
    tau_num: float | None = None,
    k: float = 2.0,
    min_points_per_decision_node: int | None = 10,
    min_points_per_leaf: int | None = 5,
    num_chains: int | None = None,
) -> AugmentedState:
    """Initialize a fixed-prior forest with one column per group."""
    if link not in ('probit', 'logit'):
        msg = f'unknown link {link!r}'
        raise ValueError(msg)
    if tau_num is None:
        tau_num = 3.0 if link == 'probit' else LOGIT_TAU_NUM
    state = init_binomial(
        X,
        successes,
        trials,
        max_split=max_split,
        offset=offset,
        num_trees=num_trees,
        max_depth=max_depth,
        base=base,
        power=power,
        tau_num=tau_num,
        k=k,
        min_points_per_decision_node=min_points_per_decision_node,
        min_points_per_leaf=min_points_per_leaf,
        num_chains=num_chains,
    )
    return augment(state, link, center=offset is None)


def augment(
    state: BinomialState, link: Link, *, center: bool = False
) -> AugmentedState:
    """Map per-trial latent draws back to predictor groups."""
    m = numpy.asarray(state.trials, numpy.int32)
    if link == 'logit':
        num_lanes(m.sum(dtype=numpy.int64).item())
    group = numpy.repeat(numpy.arange(m.size, dtype=numpy.int32), m)
    failure = None
    if link == 'probit':
        y = numpy.asarray(state.successes, numpy.int32)
        starts = m.cumsum(dtype=numpy.int32) - m
        failure = jnp.asarray(
            numpy.arange(group.size, dtype=numpy.int32) >= (starts + y)[group]
        )
        if center:
            bound = 1 / (1 + group.size)
            offset = ndtri(numpy.clip(y.sum() / group.size, bound, 1 - bound))
            state = replace(
                state,
                forest=replace(state.forest, offset=jnp.asarray(offset, jnp.float32)),
                resid=jnp.full_like(state.resid, -offset / state.resid_unit),
            )
    return AugmentedState(**vars(state), group=jnp.asarray(group), failure=failure)


def draw_latent(
    key: Key[Array, ''], state: AugmentedState
) -> tuple[Float32[Array, ' n'], Float32[Array, ' n']]:
    """Draw Gaussian residuals and precisions, pooled within each group."""
    fit = -state.resid * state.resid_unit

    def pool(values: Float32[Array, ' total']) -> Float32[Array, ' n']:
        return segment_sum(values, state.group, fit.size, indices_are_sorted=True)

    if state.failure is None:
        precision = pool(polya_gamma(key, fit[state.group]))
        resid = (state.successes - 0.5 * state.trials) / precision - fit
    else:
        precision = state.trials.astype(jnp.float32)
        errors = truncated_normal_onesided(key, (), state.failure, -fit[state.group])
        resid = pool(errors) / precision
    return resid / state.resid_unit, precision


@jit(donate_argnums=(1,))
@forbid_x64
@split_key_for_chains
@shard_map_state
@vmap_chains
def step_augmented(key: Key[Array, ''], state: State) -> State:
    """Sample the latents, then run a Gaussian tree sweep."""
    assert isinstance(state, AugmentedState)
    keys = split(key, 4)
    resid, precision = draw_latent(keys.pop(), state)
    target = resid - state.resid
    state, moves, _ = prepare_moves(state, propose_moves(keys.pop(), state.forest))
    forest = state.forest
    if state.failure is None:
        # Pólya-Gamma weights change at every leaf on every sweep.
        _, size = forest.leaf_tree.shape
        reduce = state.config.resid_reduction_config
        # Batch trees to bound the temporary scatter buffers of the reduction.
        prec_trees = sliced_map(
            lambda indices: sum_resid(
                precision, indices, size, reduce, data_sharded=False
            ),
            forest.leaf_indices,
            batch_size=128,
        )
    else:
        # Probit's precision is already in the trial-count cache.
        assert forest.count_tree is not None
        prec_trees = forest.count_tree

    parent = jnp.take_along_axis(prec_trees, moves.lr_leaves, axis=1, fill_value=0).sum(
        axis=1, keepdims=True
    )
    prior = leaf_prior_precision(forest)
    unit = state.error_cov_inv.value
    prelf = precompute_leaf_terms(
        keys.pop(), jnp.concatenate([prec_trees, parent], axis=1), unit, prior
    )
    prelkv = precompute_likelihood_terms(unit, prior, prelf, moves)
    pso = ParallelStageOut(
        replace(state, resid=resid, prec_scale=precision),
        moves,
        prec_trees,
        prelkv,
        prelf,
    )
    state, moves = accept_moves_sequential_stage(keys.pop(), pso)
    state = accept_moves_final_stage(state, moves)

    def refresh() -> Float32[Array, ' n']:
        forest = state.forest
        values = jnp.take_along_axis(forest.leaf_tree, forest.leaf_indices, axis=1)
        return (
            -(forest.offset + values.sum(axis=0, dtype=jnp.float32) * forest.leaf_unit)
            / state.resid_unit
        )

    # Periodically discard rounding drift from the running forest sum.
    resid = lax.cond(
        state.config.steps_done % 128 == 127, refresh, lambda: state.resid - target
    )
    return step_config(replace(state, resid=resid, prec_scale=None))
