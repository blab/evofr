import warnings

import numpy as np
import pandas as pd
import pytest

import evofr as ef
from evofr.models import HierMLR, MultinomialLogisticRegression, RelativeFitnessHSGP


def test_init():
    model = MultinomialLogisticRegression(tau=4.2)
    assert model.tau == 4.2


def test_ols_feature():
    MultinomialLogisticRegression.make_ols_feature(start=0, stop=100)


def _simulate_multiyear_sweeps(T=2000, tau=3.2, seed=0):
    """Simulate 6 sequential variant sweeps across 2000 days (~5.5 years)
    with a cumulative per-generation log-fitness gain of ~3.0 nats.
    Under unanchored MLR (t=0..1999), the final variant's t=0 intercept
    would sit around -1800 and fail underflow/prior checks."""
    rng = np.random.default_rng(seed)
    var_names = ["v0", "v1", "v2", "v3", "v4", "v5"]
    # Per-generation log fitness relative to v0: 0.0 .. 3.0
    true_log_ga = np.array([0.0, 0.6, 1.2, 1.8, 2.4, 3.0])
    r = true_log_ga / tau  # per day
    # Place crossover peaks evenly across the 2000-day span
    peaks = np.array([150.0, 500.0, 850.0, 1200.0, 1550.0, 1850.0])
    t = np.arange(T, dtype=np.float64)[:, None]
    # Construct exact MLR logits where each variant peaks around peaks[v]
    # Using piecewise-constant envelope integration so each variant is dominant near its peak
    logits = np.zeros((T, len(var_names)), dtype=np.float64)
    # Solve intercepts beta_0 so adjacent variants cross at midpoint between peaks
    beta_0 = np.zeros(len(var_names), dtype=np.float64)
    for k in range(1, len(var_names)):
        t_cross = 0.5 * (peaks[k - 1] + peaks[k])
        beta_0[k] = beta_0[k - 1] + (r[k - 1] - r[k]) * t_cross
    logits = beta_0[None, :] + t * r[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    counts = np.array([rng.multinomial(500, probs[day]) for day in range(T)])
    dates = pd.date_range("2020-01-01", periods=T, freq="D")
    rows = []
    for day in range(T):
        for v_idx, name in enumerate(var_names):
            c = int(counts[day, v_idx])
            if c > 0:
                rows.append({"location": "USA", "variant": name, "date": dates[day], "sequences": c})
    df = pd.DataFrame(rows)
    return df, var_names, true_log_ga, probs


def test_multiyear_anchored_mlr_recovers_fitness():
    tau = 3.2
    df, var_names, true_log_ga, true_probs = _simulate_multiyear_sweeps(T=2000, tau=tau)
    data = ef.VariantFrequencies(raw_seq=df, pivot="v0")
    model = MultinomialLogisticRegression(tau=tau)
    post = ef.InferMAP(iters=15000, lr=4e-3).fit(model, data, name="multiyear")

    # data.var_names puts pivot ("v0") last; ga is for non-pivot variants
    est_ga = np.asarray(post.samples["ga"])[0]
    est_log_ga = np.log(est_ga)
    expected = np.array([true_log_ga[var_names.index(v)] for v in data.var_names[:-1]])
    assert np.all(np.isfinite(est_log_ga))
    assert np.max(np.abs(est_log_ga - expected)) < 0.05

    # Check modeled frequency accuracy and forecast stability
    est_freq = np.asarray(post.samples["freq"])[0]
    order = [var_names.index(v) for v in data.var_names]
    assert np.sqrt(np.mean((est_freq - true_probs[:, order]) ** 2)) < 0.01

    samples = model.forecast_frequencies(dict(post.samples), forecast_L=30)
    assert samples["freq_forecast"].shape == (1, 30, len(var_names))
    assert np.all(np.isfinite(samples["freq_forecast"]))
    assert np.allclose(samples["freq_forecast"].sum(axis=-1), 1.0, atol=1e-5)


def test_multiyear_anchored_hier_mlr_recovers_fitness():
    tau = 3.2
    df, var_names, true_log_ga, _ = _simulate_multiyear_sweeps(T=2000, tau=tau)
    data = ef.HierFrequencies(raw_seq=df, group="location", pivot="v0")
    model = HierMLR(tau=tau, pool_scale=0.1)
    post = ef.InferMAP(iters=15000, lr=4e-3).fit(model, data, name="multiyear_hier")

    est_ga = np.asarray(post.samples["ga"])[0, :, 0]
    est_log_ga = np.log(est_ga)
    expected = np.array([true_log_ga[var_names.index(v)] for v in data.var_names[:-1]])
    assert np.all(np.isfinite(est_log_ga))
    assert np.max(np.abs(est_log_ga - expected)) < 0.05

    samples = model.forecast_frequencies(dict(post.samples), forecast_L=30)
    assert samples["freq_forecast"].shape == (1, 30, len(var_names), 1)
    assert np.all(np.isfinite(samples["freq_forecast"]))
    assert np.allclose(samples["freq_forecast"].sum(axis=-2), 1.0, atol=1e-5)


def test_relative_fitness_hsgp_warns_buggy():
    with pytest.warns(UserWarning, match="known bugs"):
        RelativeFitnessHSGP(tau=3.2)
