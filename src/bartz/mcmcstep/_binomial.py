# bartz/src/bartz/mcmcstep/_binomial.py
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

"""Grouped binomial logit BART."""

import math
from dataclasses import dataclass, replace

import numpy
from jax import lax, random, vmap
from jax import numpy as jnp
from jax.nn import sigmoid, softplus
from jaxtyping import Array, Bool, Float32, Int32, Integer, Key, UInt, UInt32
from numpy.typing import ArrayLike as CountsLike

from bartz._jaxext import field, forbid_x64, jit, split
from bartz.mcmcstep._moves import Moves, propose_moves
from bartz.mcmcstep._reduction import AutoBatchedReduction
from bartz.mcmcstep._state import (
    ArrayLike,
    State,
    Wishart,
    init,
    initial_affluence_tree,
    initial_count_tree,
    leaf_prior_precision,
    make_p_nonterminal,
    split_key_for_chains,
    vmap_chains,
)
from bartz.mcmcstep._step import (
    accept_moves_final_stage,
    prepare_moves,
    set_leaf_pair,
    sum_resid,
)

LOGIT_TAU_NUM = 12 / math.sqrt(2 * math.pi)


class BinomialState(State):
    """A zero response makes the residual the negative scaled log odds.

    The inherited `sum_trees_eps` diagnostic is unsupported because
    `step_binomial` does not track accumulated rounding drift.
    """

    successes: UInt32[Array, ' n'] = field(data=-1)
    """Successes per group."""

    trials: UInt32[Array, ' n'] = field(data=-1)
    """Trials per group."""

    scoring_count: Int32[Array, '*chains'] = field(chains=0)
    """Cumulative number of leaf and parent proposals fitted."""

    scoring_capped: Int32[Array, '*chains'] = field(chains=0)
    """Number of proposals still unconverged after eight scoring updates."""

    @property
    def _multiplicities(self) -> UInt32[Array, ' n']:
        return self.trials


def validate_counts(counts: CountsLike, n: int) -> UInt32[numpy.ndarray, ' n']:
    """Check counts before narrowing to the tree cache dtype."""
    x = numpy.asarray(counts)
    if x.shape != (n,) or not n or x.dtype.kind not in 'iuf':
        msg = 'expected a nonempty numeric count vector matching X'
        raise ValueError(msg)
    if not numpy.all((x >= 0) & (x < 2**32) & (x == numpy.floor(x))):
        msg = 'expected integer counts in the uint32 range'
        raise ValueError(msg)
    return x.astype(numpy.uint32)


@dataclass(frozen=True)
class BinomialCounts:
    """Validated counts on the host, before narrowing to JAX dtypes."""

    successes: UInt32[numpy.ndarray, ' n']
    trials: UInt32[numpy.ndarray, ' n']
    total: int

    @property
    def offset(self) -> float:
        s = self.successes.sum(dtype=numpy.uint64).item()
        return math.log(max(s, 1)) - math.log(max(self.total - s, 1))


def binomial_counts(
    successes: CountsLike, trials: CountsLike, n: int
) -> BinomialCounts:
    y = validate_counts(successes, n)
    m = validate_counts(trials, n)
    if numpy.any(m == 0) or numpy.any(y > m):
        msg = 'trials must be positive with successes between zero and trials'
        raise ValueError(msg)
    total = m.sum(dtype=numpy.uint64).item()
    # Eligibility compares the cached counts with signed int32 thresholds.
    if total > numpy.iinfo(numpy.int32).max:
        msg = 'total trials exceed the int32 range'
        raise ValueError(msg)
    return BinomialCounts(y, m, total)


def init_binomial(
    X: UInt[ArrayLike, 'p n'],
    successes: CountsLike,
    trials: CountsLike,
    *,
    max_split: UInt[ArrayLike, ' p'],
    offset: float | None = None,
    num_trees: int = 200,
    max_depth: int = 6,
    base: float = 0.95,
    power: float = 2.0,
    tau_num: float = LOGIT_TAU_NUM,
    k: float = 2.0,
    min_points_per_decision_node: int | None = 10,
    min_points_per_leaf: int | None = 5,
    num_chains: int | None = None,
) -> BinomialState:
    """Initialize a fixed-prior logit forest on binned predictors."""
    _, n = X.shape
    counts = binomial_counts(successes, trials, n)
    if offset is None:
        offset = counts.offset

    state = init(
        X=X,
        y=jnp.zeros(n),
        max_split=max_split,
        filter_splitless_vars=(max_split == 0).sum().item(),
        offset=offset,
        num_trees=num_trees,
        p_nonterminal=make_p_nonterminal(max_depth, base, power),
        sum_trees_prior_cov_inv=Wishart(None, None, (k / tau_num) ** 2),
        error_cov_inv=Wishart(0.0, 0.0, 1.0),
        min_points_per_decision_node=min_points_per_decision_node,
        min_points_per_leaf=min_points_per_leaf,
        num_chains=num_chains,
    )
    return binomial_state(state, counts)


def binomial_state(state: State, counts: BinomialCounts) -> BinomialState:
    """Initialize split eligibility and leaf counts in units of trials."""
    forest = state.forest
    shape = forest.affluence_tree.shape
    forest = replace(
        forest,
        count_tree=initial_count_tree(shape, counts.total),
        affluence_tree=initial_affluence_tree(
            shape, counts.total, forest.min_points_per_decision_node, forest.max_split
        ),
    )
    return BinomialState(
        **vars(replace(state, forest=forest)),
        successes=jnp.asarray(counts.successes),
        trials=jnp.asarray(counts.trials),
        scoring_count=jnp.zeros_like(forest.grow_prop_count),
        scoring_capped=jnp.zeros_like(forest.grow_prop_count),
    )


def logit_terms(
    logits: Float32[Array, '*shape'],
    successes: Integer[Array, '*shape'],
    trials: Integer[Array, '*shape'],
) -> tuple[
    Float32[Array, '*shape'], Float32[Array, '*shape'], Float32[Array, '*shape']
]:
    """Return log likelihood, score and information per group."""
    failures = trials - successes
    p, q = sigmoid(logits), sigmoid(-logits)
    return (
        -softplus(-logits) * successes - softplus(logits) * failures,
        q * successes - p * failures,
        p * q * trials,
    )


@dataclass(frozen=True)
class Proposal:
    """Gaussian proposals for deeper leaves followed by the merged parent."""

    mean: Float32[Array, ' l']
    precision: Float32[Array, ' l']
    capped: Bool[Array, ' l']

    def draw(self, key: Key[Array, '']) -> Float32[Array, ' l']:
        return self.mean + random.normal(key, self.mean.shape) * lax.rsqrt(
            self.precision
        )


ScoringState = tuple[
    Int32[Array, ''],
    Float32[Array, ' l'],
    Float32[Array, ' l'],
    Float32[Array, ' l'],
    Bool[Array, ' l'],
]
TreeUpdate = tuple[
    Float32[Array, ' leaves'], Bool[Array, ''], Bool[Array, ''], Int32[Array, '']
]


@dataclass(frozen=True)
class LeafData:
    """One tree conditional on the rest of the ensemble."""

    partial_fit: Float32[Array, ' n']
    successes: Integer[Array, ' n']
    trials: Integer[Array, ' n']
    indices: UInt[Array, ' n']
    children: Int32[Array, ' 2']
    prior: Float32[Array, '']

    @property
    def in_parent(self) -> Bool[Array, ' n']:
        left, right = self.children
        return (self.indices == left) | (self.indices == right)

    def terms(
        self, values: Float32[Array, ' l']
    ) -> tuple[Float32[Array, '2 n'], Float32[Array, '2 n'], Float32[Array, '2 n']]:
        # Evaluate the same observations at both the leaf and merged-parent values.
        logits = self.partial_fit + jnp.stack(
            [values[self.indices], jnp.broadcast_to(values[-1], self.indices.shape)]
        )
        return vmap(logit_terms, in_axes=(0, None, None))(
            logits, self.successes, self.trials
        )

    def reduce(self, rows: Float32[Array, '2 n'], size: int) -> Float32[Array, ' l']:
        leaves = sum_resid(
            rows[0, :], self.indices, size, AutoBatchedReduction(), data_sharded=False
        )
        parent = jnp.sum(rows[1, :], where=self.in_parent, keepdims=True)
        return jnp.concatenate([leaves, parent])

    def fit(self, size: int) -> Proposal:
        """Fit from a fixed starting point for reversibility."""

        def score(
            step: Int32[Array, ''],
            mean: Float32[Array, ' l'],
            active: Bool[Array, ' l'],
        ) -> ScoringState:
            _, u, info = self.terms(mean)
            delta = self.reduce(u, size) - self.prior * mean
            precision = self.reduce(info, size) + self.prior
            active &= jnp.abs(delta) > 0.1 * jnp.sqrt(precision)
            return step, mean, delta, precision, active

        def update(carry: ScoringState) -> ScoringState:
            step, mean, delta, precision, active = carry
            mean += jnp.where(active, jnp.clip(delta / precision, -1, 1), 0.0)
            return score(step + 1, mean, active)

        _, mean, _, precision, capped = lax.while_loop(
            lambda carry: (carry[0] < 8) & jnp.any(carry[-1]),
            update,
            score(jnp.int32(0), jnp.zeros(size + 1), jnp.ones(size + 1, bool)),
        )
        return Proposal(mean, precision, capped)

    def correction(
        self, proposal: Proposal, values: Float32[Array, ' l']
    ) -> Float32[Array, ' l']:
        """Log prior density minus log proposal density."""
        return 0.5 * (
            jnp.log(self.prior / proposal.precision)
            - self.prior * jnp.square(values)
            + proposal.precision * jnp.square(values - proposal.mean)
        )

    def move_ratio(
        self,
        grow: Bool[Array, ''] | bool,
        log_trans_prior: Float32[Array, ''] | float,
        proposal: Proposal,
        old: Float32[Array, ' leaves'],
        draw: Float32[Array, ' l'],
    ) -> Float32[Array, '']:
        """Compare the deeper and shallower trees, reversing the ratio for prunes."""
        leaves = jnp.where(grow, draw[:-1], old)
        parent = jnp.where(grow, old[self.children[0]], draw[-1])
        pair = jnp.append(leaves, parent)
        likelihood, _, _ = self.terms(pair)
        ratio = log_trans_prior + jnp.sum(
            likelihood[0, :] - likelihood[1, :], where=self.in_parent
        )
        correction = self.correction(proposal, pair)
        ratio += jnp.sum(correction[self.children]) - correction[-1]
        return jnp.where(grow, ratio, -ratio)

    def update(
        self, key: Key[Array, ''], move: Moves, old: Float32[Array, ' leaves']
    ) -> TreeUpdate:
        """Propose a structure, then refresh leaves on the resulting partition."""
        keys = split(key, 3)
        proposal = self.fit(old.size)
        draw = proposal.draw(keys.pop())
        assert move.log_trans_prior_ratio is not None
        ratio = self.move_ratio(
            move.grow, move.log_trans_prior_ratio, proposal, old, draw
        )
        accepted = move.allowed & (move.logu <= ratio)
        prune = accepted ^ move.grow

        # The parent shares the old left child's index. Retain all three slots
        # until after the independent refresh, then mirror any pending prune.
        current = jnp.append(old, old[self.children[0]])
        affected = jnp.arange(old.size + 1)
        left, right = self.children
        changed = jnp.where(
            move.grow, (affected == left) | (affected == right), affected == old.size
        )
        current = jnp.where(accepted & changed, draw, current)
        new = proposal.draw(keys.pop())
        diff = self.terms(new)[0] - self.terms(current)[0]
        log_ratio = (
            self.reduce(diff, old.size)
            + self.correction(proposal, new)
            - self.correction(proposal, current)
        )
        logu = jnp.log1p(-random.uniform(keys.pop(), new.shape))
        refreshed = jnp.where(logu <= log_ratio, new, current)
        leaves = set_leaf_pair(refreshed[:-1], refreshed[-1:], prune, self.children)
        return leaves, accepted, prune, jnp.sum(proposal.capped)


@jit(donate_argnums=(1,))
@forbid_x64
@split_key_for_chains
@vmap_chains
def step_binomial(key: Key[Array, ''], state: State) -> State:
    """Run one sweep of fixed-prior logistic BART."""
    assert isinstance(state, BinomialState)
    keys = split(key)
    state, moves, _ = prepare_moves(state, propose_moves(keys.pop(), state.forest))
    forest = state.forest
    prior = leaf_prior_precision(forest)
    num_trees, _ = forest.leaf_tree.shape

    def visit(
        fit: Float32[Array, ' n'],
        inputs: tuple[
            Key[Array, ''], Float32[Array, ' leaves'], UInt[Array, ' n'], Moves
        ],
    ) -> tuple[Float32[Array, ' n'], TreeUpdate]:
        key, leaves, indices, move = inputs
        old = leaves * forest.leaf_unit
        partial_fit = fit - old[indices]
        data = LeafData(
            partial_fit, state.successes, state.trials, indices, move.lr_leaves, prior
        )
        new, accepted, prune, capped = data.update(key, move, old)
        return partial_fit + new[indices], (
            new / forest.leaf_unit,
            accepted,
            prune,
            capped,
        )

    fit, (leaves, accepted, prune, capped) = lax.scan(
        visit,
        -state.resid * state.resid_unit,
        (keys.pop(num_trees), forest.leaf_tree, forest.leaf_indices, moves),
    )
    # Each deeper partition has one more leaf than splits. A valid move
    # also gets a separate parent proposal, even if the split was vetoed.
    count = (
        num_trees
        + jnp.count_nonzero(forest.split_tree)
        + jnp.sum(moves.grow)
        + jnp.sum(moves.grow | moves.allowed)
    )
    state = replace(
        state,
        forest=replace(forest, leaf_tree=leaves),
        resid=-fit / state.resid_unit,
        scoring_count=state.scoring_count + count,
        scoring_capped=state.scoring_capped + jnp.sum(capped),
    )
    moves = replace(moves, acc=accepted, to_prune=prune)
    return accept_moves_final_stage(state, moves)
