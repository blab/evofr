import numpy as np
import pandas as pd
import pytest

import evofr as ef
from evofr.models import ModelSpec, MultinomialLogisticRegression, TimeVaryingMLR
from evofr.models.mlr_time_varying import compute_time_varying_basis


def _simulate_multiyear_sweeps(T=2000, tau=3.2, seed=0):
    """Simulate 6 sequential constant-fitness sweeps across 2000 days."""
    rng = np.random.default_rng(seed)
    var_names = ["v0", "v1", "v2", "v3", "v4", "v5"]
    true_log_ga = np.array([0.0, 0.6, 1.2, 1.8, 2.4, 3.0])
    r = true_log_ga / tau
    peaks = np.array([150.0, 500.0, 850.0, 1200.0, 1550.0, 1850.0])
    t = np.arange(T, dtype=np.float64)[:, None]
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
                rows.append(
                    {"location": "USA", "variant": name, "date": dates[day], "sequences": c}
                )
    return pd.DataFrame(rows), var_names, true_log_ga, probs


def test_exports_and_init():
    assert ef.TimeVaryingMLR is TimeVaryingMLR
    assert ModelSpec.registry["TimeVaryingMLR"] is TimeVaryingMLR
    model = TimeVaryingMLR(tau=3.2)
    assert model.tau == 3.2
    assert model.prior == "matern32"
    assert model.fixed_sigma == 0.01


def test_compute_time_varying_basis_properties():
    T, V = 600, 3
    counts = np.zeros((T, V), dtype=np.float64)
    counts[0:250, 0] = 50.0  # active early
    counts[150:450, 1] = 50.0  # active middle
    counts[580:595, 2] = 50.0  # span < min_active_span (30d) -> 0 modes

    for prior in ("matern32", "rbf", "rw"):
        t_anchor, emp, A_local, active_idx = compute_time_varying_basis(
            counts,
            knot_step=90,
            prior=prior,
            length_scale=180.0,
            taper_days=60.0,
            min_active_span=30,
        )
        assert t_anchor.shape == (V,)
        assert emp.shape == (T, V)
        assert np.allclose(emp.sum(axis=1), 1.0, atol=1e-5)
        assert A_local.shape[:2] == (V, T)
        assert len(active_idx) > 0

        # Short-span variant gets no temporal basis modes.
        assert np.allclose(A_local[2], 0.0)

        # Active variants are centered orthogonal to r0 under sequence weights
        # (inside their active span, where taper == 1).
        for v in (0, 1):
            w_v = counts[:, v] / counts[:, v].sum()
            weighted_mean = w_v @ A_local[v]
            assert np.allclose(weighted_mean, 0.0, atol=1e-5)

        # Outside-span taper damps variant 0 far past its last observation (day 249).
        early_rms = np.sqrt(np.mean(A_local[0, 50:200, :] ** 2))
        late_rms = np.sqrt(np.mean(A_local[0, 500:600, :] ** 2))
        assert late_rms < 0.05 * early_rms

    with pytest.raises(ValueError, match="Unknown temporal prior"):
        compute_time_varying_basis(counts, prior="invalid_kernel")


def test_exact_constant_mlr_nesting():
    """With fixed_sigma=0.0, TimeVaryingMLR nests anchored constant MLR
    over a 2000-day multi-year sweep and matches its fitness & forecasts."""
    tau = 3.2
    df, var_names, true_log_ga, true_probs = _simulate_multiyear_sweeps(T=2000, tau=tau)
    data = ef.VariantFrequencies(raw_seq=df, pivot="v0")

    tv_model = TimeVaryingMLR(tau=tau, fixed_sigma=0.0)
    post_tv = ef.InferMAP(iters=15000, lr=4e-3).fit(tv_model, data, name="tv_const")

    # Delta is identically zero and baseline growth advantages recover truth.
    assert np.allclose(np.asarray(post_tv.samples["delta"]), 0.0)
    est_log_ga = np.log(np.asarray(post_tv.samples["ga_baseline"])[0])
    expected = np.array([true_log_ga[var_names.index(v)] for v in data.var_names[:-1]])
    assert np.all(np.isfinite(est_log_ga))
    assert np.max(np.abs(est_log_ga - expected)) < 0.05

    # Modeled frequencies match true trajectories tightly.
    est_freq = np.asarray(post_tv.samples["freq"])[0]
    order = [var_names.index(v) for v in data.var_names]
    assert np.sqrt(np.mean((est_freq - true_probs[:, order]) ** 2)) < 0.01

    # Forecast frequencies are well-formed and match constant MLR.
    const_model = MultinomialLogisticRegression(tau=tau)
    post_c = ef.InferMAP(iters=15000, lr=4e-3).fit(const_model, data, name="const")
    fc_tv = tv_model.forecast_frequencies(dict(post_tv.samples), forecast_L=30)
    fc_c = const_model.forecast_frequencies(dict(post_c.samples), forecast_L=30)
    assert fc_tv["freq_forecast"].shape == (1, 30, len(var_names))
    assert np.all(np.isfinite(fc_tv["freq_forecast"]))
    assert np.allclose(fc_tv["freq_forecast"].sum(axis=-1), 1.0, atol=1e-5)
    assert np.max(np.abs(fc_tv["freq_forecast"] - fc_c["freq_forecast"])) < 0.01


def _simulate_time_varying_reversal(T=400, seed=42):
    """Simulate a 2-variant trajectory whose relative daily growth rate flips
    smoothly from +0.025/day early to -0.025/day late (rise then fade)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    r_v1 = 0.025 * np.cos(np.pi * t / (T - 1))  # +0.025 -> 0 -> -0.025
    R_v1 = np.concatenate(([0.0], np.cumsum(r_v1[:-1])))
    logit_v1 = -2.2 + R_v1
    p_v1 = 1.0 / (1.0 + np.exp(-logit_v1))
    probs = np.column_stack([1.0 - p_v1, p_v1])
    counts = np.array([rng.multinomial(400, probs[day]) for day in range(T)])

    dates = pd.date_range("2022-01-01", periods=T, freq="D")
    rows = []
    for day in range(T):
        for idx, name in enumerate(("v0", "v1")):
            c = int(counts[day, idx])
            if c > 0:
                rows.append(
                    {"location": "USA", "variant": name, "date": dates[day], "sequences": c}
                )
    return pd.DataFrame(rows), probs, r_v1


def test_recovers_time_varying_growth_rate():
    df, true_probs, true_r_v1 = _simulate_time_varying_reversal(T=400)
    data = ef.VariantFrequencies(raw_seq=df, pivot="v0")

    tv_model = TimeVaryingMLR(
        tau=3.2, knot_step=60, length_scale=150.0, fixed_sigma=0.02
    )
    post_tv = ef.InferMAP(iters=8000, lr=5e-3).fit(tv_model, data, name="tv_rev")

    const_model = MultinomialLogisticRegression(tau=3.2)
    post_c = ef.InferMAP(iters=8000, lr=5e-3).fit(const_model, data, name="const_rev")

    order = [["v0", "v1"].index(v) for v in data.var_names]
    rmse_tv = np.sqrt(np.mean((np.asarray(post_tv.samples["freq"])[0] - true_probs[:, order]) ** 2))
    rmse_c = np.sqrt(np.mean((np.asarray(post_c.samples["freq"])[0] - true_probs[:, order]) ** 2))
    assert rmse_tv < 0.02
    assert rmse_tv < 0.25 * rmse_c

    # Check recovered daily growth rate difference (v1 - v0) flips sign early vs late.
    v1_idx = data.var_names.index("v1")
    v0_idx = data.var_names.index("v0")
    r_est = np.asarray(post_tv.samples["r"])[0]
    r_diff = r_est[:, v1_idx] - r_est[:, v0_idx]
    assert np.mean(r_diff[20:100]) > 0.01
    assert np.mean(r_diff[300:380]) < -0.01
    assert np.corrcoef(r_diff[20:380], true_r_v1[20:380])[0, 1] > 0.95


def test_nuts_free_sigma_and_posterior_helpers():
    df, _, _ = _simulate_time_varying_reversal(T=200, seed=7)
    data = ef.VariantFrequencies(raw_seq=df, pivot="v0")
    model = TimeVaryingMLR(
        tau=3.2, knot_step=60, length_scale=120.0, fixed_sigma=None, sigma_prior=0.02
    )
    init_s, _ = ef.init_to_MAP(model, data, iters=3000, lr=5e-3)
    post = ef.InferNUTS(
        num_warmup=20,
        num_samples=20,
        init_strategy=init_s,
        dense_mass=False,
        max_tree_depth=6,
        predict_obs=False,
    ).fit(model, data, name="USA")

    assert post.samples["r"].shape == (20, 200, 2)
    assert post.samples["r_rel"].shape == (20, 200, 2)
    assert post.samples["ga"].shape == (20, 200, 2)
    assert post.samples["sigma_delta"].shape == (20,)
    assert np.all(np.isfinite(post.samples["freq"]))

    # Forecast & evofr posterior helpers work seamlessly.
    fc = model.forecast_frequencies(dict(post.samples), forecast_L=14, mean_len=7)
    assert fc["freq_forecast"].shape == (20, 14, 2)
    assert np.allclose(fc["freq_forecast"].sum(axis=-1), 1.0, atol=1e-5)

    r_tidy = ef.get_site_by_variant(post.samples, data, [0.5, 0.95], "USA", "r")
    assert len(r_tidy["median_r"]) == 200 * 2
