"""Anchored time-varying multinomial logistic regression (`TimeVaryingMLR`).

Generalizes :class:`evofr.models.MultinomialLogisticRegression` to allow each
variant's daily growth rate to vary smoothly over time:

    r_v(t) = r_{0,v} + delta_v(t)

while preserving the anchored logit parameterization for numerical stability
across multi-year spans:

    logits[t, v] = alpha_v + (R_v(t) - R_v(t_anchor[v]))
                           - (m(t) - m(t_anchor[v]))

where ``R_v(t) = sum_{u < t} r_v(u)`` is the discrete antiderivative of variant
``v``'s daily growth rate and ``m(t) = sum_{u < t} sum_w emp[u, w] * r_w(u)`` is
the cumulative empirical-frequency-weighted mean growth rate.

Key properties:
  1. Exact nesting: as ``sigma_delta -> 0``, ``delta_v(t) -> 0`` and the model
     reduces identically to anchored constant-fitness
     ``MultinomialLogisticRegression``.
  2. Symmetric across all variants (including the pivot): only the scalar
     baseline ``(alpha_v, r_{0,v})`` uses a pivot; every variant's temporal
     deviation ``delta_v(t)`` receives the same zero-mean smooth prior,
     avoiding artificial distortion during the pivot's circulation window.
  3. Compact active-span orthogonal basis: for each variant ``v``, temporal
     knots are placed only across its observed date span
     ``[t_first[v], t_last[v]]``, centered orthogonal to ``r_{0,v}`` (zero
     sequence-weighted mean, eliminating the constant nullspace mode via SVD),
     and smoothly tapered back to 0 outside ``[t_first[v], t_last[v]]`` so
     extinct variants never drift or resurrect years later.
"""

from functools import partial
from typing import Optional

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.nn import softmax
from numpyro.infer.reparam import TransformReparam

from .model_spec import ModelSpec
from .multinomial_logistic_regression import compute_logit_anchors
from .renewal_model.model_options import DirMultinomialSeq


def _piecewise_linear_basis(t_grid: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Piecewise-linear hat basis ``B`` of shape ``(T, K)`` evaluating ``knots``
    on ``t_grid``, clamped flat outside ``[knots[0], knots[-1]]``."""
    T = len(t_grid)
    K = len(knots)
    B = np.zeros((T, K), dtype=np.float64)
    if K == 1:
        B[:, 0] = 1.0
        return B
    for k in range(K):
        if k == 0:
            B[t_grid <= knots[0], 0] = 1.0
        else:
            left = knots[k - 1]
            mask = (t_grid >= left) & (t_grid <= knots[k])
            B[mask, k] = (t_grid[mask] - left) / (knots[k] - left)
        if k == K - 1:
            B[t_grid >= knots[-1], k] = 1.0
        else:
            right = knots[k + 1]
            mask = (t_grid >= knots[k]) & (t_grid <= right)
            B[mask, k] = (right - t_grid[mask]) / (right - knots[k])
    return B


def compute_time_varying_basis(
    seq_counts: np.ndarray,
    knot_step: int = 90,
    prior: str = "matern32",
    length_scale: float = 180.0,
    taper_days: float = 60.0,
    smooth_window: int = 7,
    min_active_span: int = 30,
):
    """Precompute anchor indices, empirical reference weights, and compact
    per-variant active-span orthogonal basis matrices ``A_local``.

    For each variant ``v`` with observed span ``t_last - t_first >= min_active_span``,
    places ``K_v`` knots across ``[t_first, t_last]`` with spacing ``knot_step``,
    constructs the prior covariance factor ``B_v @ L_v``, centers it orthogonal
    to ``r_{0,v}`` (zero count-weighted mean over observed sequences), applies
    the smooth outside-span taper, and extracts its exact nonzero SVD modes
    (exact Gaussian distribution equivalence with zero nullspace directions).

    Parameters
    ----------
    seq_counts:
        Array of shape ``(T, V)`` with daily sequence counts per variant.
    knot_step:
        Target spacing in days between temporal knots across each variant's
        observed span. Default is 90.
    prior:
        Temporal covariance kernel over knots: ``"matern32"`` (default),
        ``"rbf"``, or ``"rw"`` (random walk).
    length_scale:
        Correlation length scale in days for ``"matern32"`` and ``"rbf"``
        priors. Default is 180.0.
    taper_days:
        Exponential decay scale in days outside each variant's observed span
        ``[t_first, t_last]``. Set to 0 or None to disable tapering. Default
        is 60.0.
    smooth_window:
        Moving-average window (days) used for empirical anchor weights. Default
        is 7.
    min_active_span:
        Minimum observed date span (days) required for a variant to receive
        time-varying basis modes. Shorter spans remain constant ``r_{0,v}``.
        Default is 30.

    Returns
    -------
    t_anchor_idx:
        Int32 array of shape ``(V,)`` giving each variant's median date index.
    emp:
        Float32 array of shape ``(T, V)`` giving smoothed empirical frequencies.
    A_local:
        Float32 array of shape ``(V, T, M_max)`` containing orthogonal temporal
        basis modes per variant.
    active_flat_idx:
        Int32 1D array indexing non-zero active modes in ``(V, M_max)``.
    """
    Y = np.nan_to_num(np.asarray(seq_counts, dtype=np.float64), nan=0.0)
    T, V = Y.shape

    t_anchor_f, _, _ = compute_logit_anchors(Y, smooth_window=smooth_window)
    t_anchor_idx = np.clip(np.rint(t_anchor_f).astype(np.int32), 0, max(T - 1, 0))

    # Smoothed empirical frequencies (T, V), interpolated across zero-count days.
    if T > 0:
        w = min(max(int(smooth_window), 1), T)
        kernel = np.ones(w, dtype=np.float64)
        num = np.apply_along_axis(
            lambda x: np.convolve(x, kernel, mode="same"), 0, Y
        )
        den = num.sum(axis=1, keepdims=True)
        emp = np.divide(num, np.maximum(den, 1e-12))
        zero = den[:, 0] == 0
        if np.all(zero):
            emp[:] = 1.0 / max(V, 1)
        elif np.any(zero):
            valid = np.where(~zero)[0]
            missing = np.where(zero)[0]
            for v in range(V):
                emp[missing, v] = np.interp(missing, valid, emp[valid, v])
            emp /= np.maximum(emp.sum(axis=1, keepdims=True), 1e-12)
    else:
        emp = np.zeros((0, V), dtype=np.float64)

    t_grid = np.arange(T, dtype=np.float64)
    per_var_modes = []
    max_modes = 1

    for v in range(V):
        tot = Y[:, v].sum()
        nz = np.where(Y[:, v] > 0)[0]
        if tot <= 0 or len(nz) < 2:
            per_var_modes.append(np.zeros((T, 0), dtype=np.float64))
            continue
        t_lo, t_hi = int(nz[0]), int(nz[-1])
        span = t_hi - t_lo
        if span < min_active_span:
            per_var_modes.append(np.zeros((T, 0), dtype=np.float64))
            continue

        k_v = max(2, int(np.ceil(span / float(knot_step))) + 1)
        knots = np.linspace(float(t_lo), float(t_hi), k_v)
        B_v = _piecewise_linear_basis(t_grid, knots)  # (T, k_v)

        dt = np.abs(knots[:, None] - knots[None, :])
        if prior == "matern32":
            scaled = np.sqrt(3.0) * dt / float(length_scale)
            K_mat = (1.0 + scaled) * np.exp(-scaled) + 1e-6 * np.eye(k_v)
            L_v = np.linalg.cholesky(K_mat)
        elif prior == "rbf":
            K_mat = np.exp(-0.5 * (dt / float(length_scale)) ** 2) + 1e-6 * np.eye(k_v)
            L_v = np.linalg.cholesky(K_mat)
        elif prior == "rw":
            step_scale = np.sqrt((knots[1] - knots[0]) / 30.0) if k_v > 1 else 1.0
            L_v = np.tril(np.ones((k_v, k_v), dtype=np.float64)) * step_scale
            L_v[:, 0] = 0.0
        else:
            raise ValueError(f"Unknown temporal prior: {prior!r}")

        A_v = B_v @ L_v  # (T, k_v)
        # Center orthogonal to r0[v] using sequence count weights.
        w_v = Y[:, v] / tot  # (T,)
        A_v_centered = A_v - (w_v @ A_v)[None, :]  # (T, k_v), rank <= k_v - 1

        # Apply smooth outside-span taper so extinct variants return to r0[v].
        if taper_days and taper_days > 0:
            dist_out = np.maximum(0.0, np.maximum(t_lo - t_grid, t_grid - t_hi))
            taper_v = np.exp(-dist_out / float(taper_days))
            A_v_centered = taper_v[:, None] * A_v_centered

        # Thin SVD yields an exact lower-rank representation with zero nullspace modes.
        U, s, _ = np.linalg.svd(A_v_centered, full_matrices=False)
        keep = (
            s > (1e-6 * s[0])
            if len(s) > 0 and s[0] > 0
            else np.zeros(len(s), dtype=bool)
        )
        modes = U[:, keep] * s[keep][None, :]  # (T, m_v)
        per_var_modes.append(modes)
        max_modes = max(max_modes, modes.shape[1])

    # Pack into A_local (V, T, M_max) and flat index map for active modes.
    A_local = np.zeros((V, T, max_modes), dtype=np.float32)
    active_flat_idx = []
    for v, modes in enumerate(per_var_modes):
        m_v = modes.shape[1]
        if m_v > 0:
            A_local[v, :, :m_v] = modes.astype(np.float32)
            for m in range(m_v):
                active_flat_idx.append(v * max_modes + m)

    return (
        t_anchor_idx,
        emp.astype(np.float32),
        A_local,
        np.asarray(active_flat_idx, dtype=np.int32),
    )


def time_varying_MLR_numpyro(
    seq_counts,
    N,
    t_anchor_idx,
    emp,
    A_local,
    active_flat_idx,
    tau=None,
    sigma_prior=0.015,
    fixed_sigma=0.01,
    pred=False,
    var_names=None,
    dir_multinomial=False,
    xi_prior=None,
):
    N_time, N_variants = seq_counts.shape
    M_max = A_local.shape[2]
    N_active = len(active_flat_idx)

    reparam_config = {
        "alpha": TransformReparam(),
        "r0": TransformReparam(),
    }
    with numpyro.handlers.reparam(config=reparam_config):
        with numpyro.plate("variants", N_variants - 1):
            raw_alpha = numpyro.sample(
                "alpha",
                dist.TransformedDistribution(
                    dist.Normal(0.0, 1.0),
                    dist.transforms.AffineTransform(0.0, 6.0),
                ),
            )
            raw_r0 = numpyro.sample(
                "r0",
                dist.TransformedDistribution(
                    dist.Normal(0.0, 1.0),
                    dist.transforms.AffineTransform(0.0, 2.0),
                ),
            )

    alpha = jnp.append(raw_alpha, 0.0)  # (V,)
    r0 = jnp.append(raw_r0, 0.0)  # (V,)

    if fixed_sigma is not None:
        sigma_delta = jnp.asarray(fixed_sigma, dtype=r0.dtype)
        numpyro.deterministic("sigma_delta", sigma_delta)
    else:
        sigma_delta = numpyro.sample("sigma_delta", dist.HalfNormal(sigma_prior))

    if N_active > 0 and (fixed_sigma is None or fixed_sigma > 0.0):
        z_active = numpyro.sample(
            "delta_z",
            dist.Normal(0.0, 1.0),
            sample_shape=(N_active,),
        )
        z_pad = (
            jnp.zeros((N_variants * M_max,), dtype=r0.dtype)
            .at[active_flat_idx]
            .set(z_active)
            .reshape((N_variants, M_max))
        )
        delta = numpyro.deterministic(
            "delta", sigma_delta * jnp.einsum("vtm,vm->tv", A_local, z_pad)
        )  # (T, V)
    else:
        delta = numpyro.deterministic(
            "delta", jnp.zeros((N_time, N_variants), dtype=r0.dtype)
        )

    # Full daily growth rate r(t, v) = r0[v] + delta[t, v].
    r = numpyro.deterministic("r", r0[None, :] + delta)  # (T, V)

    # Exact discrete antiderivatives.
    zero_row = jnp.zeros((1, N_variants), dtype=r.dtype)
    R = jnp.vstack((zero_row, jnp.cumsum(r[:-1, :], axis=0)))  # (T, V)

    r_emp_mean = jnp.sum(emp * r, axis=-1)  # (T,)
    m = jnp.concatenate(
        (jnp.zeros((1,), dtype=r.dtype), jnp.cumsum(r_emp_mean[:-1]))
    )  # (T,)

    var_idx = jnp.arange(N_variants)
    R_anchor = R[t_anchor_idx, var_idx]  # (V,)
    m_anchor = m[t_anchor_idx]  # (V,)

    logits = (
        alpha[None, :]
        + (R - R_anchor[None, :])
        - (m[:, None] - m_anchor[None, :])
    )

    freq = numpyro.deterministic("freq", softmax(logits, axis=-1))

    if dir_multinomial:
        seq_likelihood = DirMultinomialSeq(xi_prior=xi_prior)
        seq_likelihood.model(seq_counts, N, freq, pred=pred)
    else:
        obs = None if pred else np.nan_to_num(seq_counts)
        numpyro.sample(
            "seq_counts",
            dist.MultinomialLogits(logits=logits, total_count=np.nan_to_num(N)),
            obs=obs,
        )

    r_bar = jnp.sum(freq * r, axis=-1, keepdims=True)  # (T, 1)
    r_rel = numpyro.deterministic("r_rel", r - r_bar)  # (T, V)

    if tau is not None:
        numpyro.deterministic("ga_baseline", jnp.exp(r0[:-1] * tau))
        numpyro.deterministic("ga", jnp.exp(r_rel * tau))


class TimeVaryingMLR(ModelSpec):
    """Anchored multinomial logistic regression with smooth time-varying
    per-variant daily growth rates ``r_v(t) = r_{0,v} + delta_v(t)``."""

    def __init__(
        self,
        tau: float,
        knot_step: int = 90,
        prior: str = "matern32",
        length_scale: float = 180.0,
        taper_days: float = 60.0,
        smooth_window: int = 7,
        min_active_span: int = 30,
        sigma_prior: float = 0.015,
        fixed_sigma: Optional[float] = 0.01,
        dir_multinomial: bool = False,
        xi_prior: Optional[float] = None,
    ) -> None:
        """Construct ModelSpec for anchored time-varying MLR.

        Parameters
        ----------
        tau:
            Assumed generation time (days) for conversion to growth advantage.
        knot_step:
            Target spacing in days between temporal knots across each variant's
            observed circulation span. Default is 90.
        prior:
            Temporal covariance prior over knots: ``"matern32"`` (default),
            ``"rbf"``, or ``"rw"``.
        length_scale:
            Correlation length scale in days for ``"matern32"`` and ``"rbf"``
            priors. Default is 180.0.
        taper_days:
            Exponential decay scale in days outside each variant's observed span
            so extinct variants relax smoothly back to ``r_{0,v}``. Default is
            60.0.
        smooth_window:
            Moving-average window (days) used for empirical anchor weights.
            Default is 7.
        min_active_span:
            Minimum observed date span (days) for a variant to receive temporal
            basis modes. Default is 30.
        sigma_prior:
            HalfNormal prior scale on ``sigma_delta`` (per day) used when
            ``fixed_sigma is None``. Intended for full MCMC/NUTS rather than
            MAP estimation. Default is 0.015.
        fixed_sigma:
            Fixed marginal prior SD of daily growth-rate deviations
            ``delta_v(t)`` (per day). Defaults to ``0.01`` so both MAP and NUTS
            are well-regularized out of the box; set ``0.0`` to recover exact
            constant-fitness anchored MLR, or ``None`` to infer ``sigma_delta``
            under MCMC.
        dir_multinomial:
            Whether to use a Dirichlet-Multinomial likelihood for sequence
            counts. Default is False.
        xi_prior:
            Overdispersion prior scale used only when ``dir_multinomial=True``.
        """
        self.tau = tau
        self.knot_step = knot_step
        self.prior = prior
        self.length_scale = length_scale
        self.taper_days = taper_days
        self.smooth_window = smooth_window
        self.min_active_span = min_active_span
        self.sigma_prior = sigma_prior
        self.fixed_sigma = fixed_sigma
        self.dir_multinomial = dir_multinomial
        self.xi_prior = xi_prior
        self.model_fn = partial(
            time_varying_MLR_numpyro,
            sigma_prior=self.sigma_prior,
            fixed_sigma=self.fixed_sigma,
            dir_multinomial=self.dir_multinomial,
            xi_prior=self.xi_prior,
        )

    def augment_data(self, data: dict) -> None:
        data["tau"] = self.tau
        t_anchor_idx, emp, A_local, active_flat_idx = compute_time_varying_basis(
            data["seq_counts"],
            knot_step=self.knot_step,
            prior=self.prior,
            length_scale=self.length_scale,
            taper_days=self.taper_days,
            smooth_window=self.smooth_window,
            min_active_span=self.min_active_span,
        )
        data["t_anchor_idx"] = t_anchor_idx
        data["emp"] = emp
        data["A_local"] = A_local
        data["active_flat_idx"] = active_flat_idx

    @staticmethod
    def forecast_frequencies(samples, forecast_L: int, mean_len: int = 1):
        """Forecast future frequencies from final observed-period frequencies
        and instantaneous daily growth rates without large-t intercept drift.

        Parameters
        ----------
        samples:
            Posterior sample dictionary containing ``"freq"`` and ``"r"``.
        forecast_L:
            Number of forecast days beyond the final observed date.
        mean_len:
            Number of trailing observed days over which to average daily growth
            rates ``r`` when projecting forward. Default is 1 (final day).
        """
        last_freq = jnp.clip(jnp.array(samples["freq"])[:, -1, :], 1e-30, 1.0)
        log_last = jnp.log(last_freq)  # (S, V)
        r = jnp.array(samples["r"])  # (S, T, V)
        window = max(1, min(int(mean_len), r.shape[1]))
        r_last = jnp.mean(r[:, -window:, :], axis=1)  # (S, V)
        dt = jnp.arange(1, forecast_L + 1, dtype=r_last.dtype)  # (L,)
        logits = log_last[:, None, :] + dt[None, :, None] * r_last[:, None, :]
        samples["freq_forecast"] = softmax(logits, axis=-1)
        return samples
