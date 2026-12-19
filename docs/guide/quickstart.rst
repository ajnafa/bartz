.. bartz/docs/guide/quickstart.rst
..
.. Copyright (c) 2024-2026, The Bartz Contributors
..
.. This file is part of bartz.
..
.. Permission is hereby granted, free of charge, to any person obtaining a copy
.. of this software and associated documentation files (the "Software"), to deal
.. in the Software without restriction, including without limitation the rights
.. to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
.. copies of the Software, and to permit persons to whom the Software is
.. furnished to do so, subject to the following conditions:
..
.. The above copyright notice and this permission notice shall be included in all
.. copies or substantial portions of the Software.
..
.. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
.. IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
.. FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
.. AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
.. LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
.. OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
.. SOFTWARE.

Quickstart
==========

Basics
------

Import and use the `bartz.Bart` class:

.. code-block:: python

    from bartz import Bart
    bart = Bart(X, y, ...)  # X must have (p, n) layout if it's an array
    y_pred = bart.predict(X_test)

To help users coming from other BART packages, there is also a `bartz.BART.mc_gbart` interface mimicking the R package `BART3 <https://github.com/rsparapa/bnptools>`_, which is similar to many R BART implementations, and `bartz.stochtree.BARTModel` which imitates the new `stochtree` Python package.

Grouped binomial data
---------------------

Suppose you plant seeds at four temperatures and record how many germinate at
each temperature. With ``outcome_type='binomial'``, each column of the predictor
array describes one group of trials with identical predictors. Pass the number
of successes as the response and the total number of trials as ``trials``.
Both must be one-dimensional arrays of integer counts. Each group needs at
least one trial and can have anywhere from zero to all successes.

.. code-block:: python

    import numpy as np
    from bartz import Bart

    temperature = np.array([[10, 15, 20, 25]])
    germinated = np.array([1, 6, 15, 9])
    planted = np.array([10, 12, 18, 10])
    fit = Bart(temperature, germinated, outcome_type='binomial', trials=planted)

    new_temperature = np.array([[12, 22]])
    probability = fit.predict(new_temperature, kind='mean')
    interval = fit.predict(new_temperature, kind='mean_interval', level=0.9)

The model predicts log odds. For each temperature, ``probability`` averages the
success probability over posterior draws, and ``interval`` gives a 90% credible
interval for that probability. For example, the estimated probability at 22
degrees is about 0.82, so you would expect about 16 of 20 new seeds to
germinate. Each ``'outcome_samples'`` draw represents one seed per temperature.

To score predictions, supply individual outcomes. For example, suppose one new
seed at 12 degrees failed to germinate and one at 22 degrees germinated.

.. code-block:: python

    observed = np.array([0, 1])
    loss = fit.score(new_temperature, observed, kind='logloss', target='outcome')

Binomial fits support ``'logloss'`` and ``'brier'`` with ``target='outcome'``.
For a training response ``y`` of individual zeros and ones, pass
``trials=np.ones_like(y)`` to fit a Bernoulli model with a logit link.
``outcome_type='binary'`` uses a probit link.

Tree updates work on groups, but Pólya–Gamma augmentation still draws one
weight per trial, so memory use also depends on the total number of trials.
Binomial fits use one data device and support a single response without
missing values or ``error_scale``.

Getting a GPU
-------------

`bartz` works decently on CPU, but it shines on GPU where it can be up to 200x faster. Your personal computer may already have a nvidia GPU. The integrated GPUs on Apple Silicon Macs are not supported (if you wish they were supported, help out `jax-mps <https://github.com/tillahoffmann/jax-mps>`_). If you don't have a GPU, you can rent one on the cloud, starting from about 0.10 $/hour, e.g., on `vast.ai <https://vast.ai>`_. If you are not familiar with connecting to remote machines, you can use `Google colab <https://colab.research.google.com>`_.

JAX
---

`bartz` is implemented using `jax`, a Google library for machine learning. It allows to run the code on GPU or TPU and do various other things.

For basic usage, JAX is just an alternative implementation of `numpy`. The arrays returned by `~bartz.Bart` are "jax arrays" instead of "numpy arrays", but there is no perceived difference in their functionality. If you pass numpy arrays to `bartz`, they will be converted automatically. You don't have to deal with `jax` in any way.

For advanced usage, refer to the `jax documentation <https://docs.jax.dev>`_.

Advanced
--------

`bartz` exposes the various functions that implement the MCMC of BART. You can use those yourself to try to make your own variant of BART. See the rest of the documentation for reference; the main entry points are `bartz.mcmcstep.init` and `bartz.mcmcloop.run_mcmc`.
