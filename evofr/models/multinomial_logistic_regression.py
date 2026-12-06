from functools import partial
from typing import Optional

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax import vmap
from jax.nn import softmax
from numpyro.infer.reparam import TransformReparam

from .model_spec import ModelSpec
from .renewal_model.model_options import DirMultinomialSeq


def compute_logit_anchors(seq_counts: np.ndarray, smooth_window: int = 7):
    """Compute per-variant anchor dates and cumulative empirical-frequency basis
    for numerically stable, scale-invariant MLR logits over arbitrarily long
    time spans.

    For constant daily growth rates ``r`` (shape ``(V,)``), standard MLR logits
    ``beta_0 + r * t`` force late-emerging variants to have huge negative
    intercepts at ``t = 0`` (e.g. ``-1500`` over multi-year spans), causing
    severe prior shrinkage and ill-conditioning.

    Because ``softmax`` is invariant to any additive function of time ``m(t)``
    shared across variants, we parameterize each variant's logit at its own
    count-weighted median date ``t_anchor[v]`` relative to the cumulative
    empirical-frequency-weighted mean growth rate ``m(t) = (C @ r)[t]``:

        logits[t, v] = alpha[v] + r[v] * (t - t_anchor[v])
                                - (m[t] - m[t_anchor[v]])

    This yields an identical multinomial likelihood to standard MLR while
    keeping every active variant's logit and every ``alpha[v]`` O(1) across
    multi-year spans.

    Parameters
    ----------
    seq_counts:
        Array of shape ``(T, V)`` with daily sequence counts per variant.
    smooth_window:
        Moving-average window (days) used for the empirical reference weights.

    Returns
    -------
    t_anchor:
        Float32 array of shape ``(V,)`` giving each variant's median date index.
    C:
        Float32 array of shape ``(T, V)`` giving the centered cumulative
        empirical frequency matrix ``sum_{u < t} emp_freq[u, v]``.
    C_anchor:
        Float32 array of shape ``(V, V)`` equal to ``C[t_anchor]``.
    """
    Y = np.nan_to_num(np.asarray(seq_counts, dtype=np.float64), nan=0.0)
    T, V = Y.shape

    # Per-variant count-weighted median date index (robust to tails).
    t_anchor_idx = np.full(V, (T - 1) // 2, dtype=np.int64)
    for v in range(V):
        cs = np.cumsum(Y[:, v])
        if cs[-1] > 0:
            t_anchor_idx[v] = int(np.searchsorted(cs, 0.5 * cs[-1]))

    # Smoothed empirical frequencies, interpolated across zero-count days.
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

    # Exact discrete antiderivative of emp, centered at T // 2 to minimize float32 magnitude.
    C = np.zeros((T, V), dtype=np.float64)
    if T > 1:
        C[1:] = np.cumsum(emp[:-1], axis=0)
    if T > 0:
        C -= C[T // 2 : T // 2 + 1, :]

    C_anchor = C[t_anchor_idx, :]
    return (
        t_anchor_idx.astype(np.float32),
        C.astype(np.float32),
        C_anchor.astype(np.float32),
    )


def simulate_MLR_freq(growth_advantage, freq0, tau, max_time):
    times = np.arange(max_time)
    delta = np.log(growth_advantage) / tau  # to relative fitness
    ufreq = freq0 * np.exp(delta * times[..., None])
    return ufreq / ufreq.sum(axis=-1)[..., None]


def simulate_MLR(growth_advantage, freq0, tau, Ns):
    max_time = len(Ns)
    freq = simulate_MLR_freq(growth_advantage, freq0, tau, max_time)
    seq_counts = [np.random.multinomial(Ns[t], freq[t, :]) for t in range(max_time)]
    return freq, np.stack(seq_counts)


def MLR_numpyro(
    seq_counts,
    N,
    X,
    tau=None,
    pred=False,
    var_names=None,
    dir_multinomial=False,
    xi_prior=None,
    t_anchor=None,
    C=None,
    C_anchor=None,
):
    N_time, N_variants = seq_counts.shape
    _, N_features = X.shape

    if t_anchor is not None and C is not None and C_anchor is not None:
        # Anchored parameterization: alpha is the variant logit at its own
        # median date t_anchor[v] relative to the empirical-mean growth
        # envelope, keeping parameters O(1) over arbitrarily long spans.
        reparam_config = {
            "alpha": TransformReparam(),
            "r": TransformReparam(),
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
                raw_r = numpyro.sample(
                    "r",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0),
                        dist.transforms.AffineTransform(0.0, 2.0),
                    ),
                )

        # Last column / variant is the pivot (alpha = 0, r = 0).
        alpha = jnp.append(raw_alpha, 0.0)
        r = jnp.append(raw_r, 0.0)

        t = jnp.arange(N_time, dtype=r.dtype)
        m = jnp.dot(C, r)  # (T,)
        m_anchor = jnp.dot(C_anchor, r)  # (V,)
        logits = (
            alpha[None, :]
            + (t[:, None] - t_anchor[None, :]) * r[None, :]
            - (m[:, None] - m_anchor[None, :])
        )

        # Equivalent t=0 intercept and daily growth rate (2, V), pivot column 0.
        beta_0_raw = alpha - t_anchor * r + m_anchor
        beta_0 = beta_0_raw - beta_0_raw[-1]
        beta = numpyro.deterministic("beta", jnp.vstack((beta_0, r)))
    else:
        # Fallback to unanchored design-matrix parameterization when anchors
        # are not supplied directly.
        raw_beta = numpyro.sample(
            "raw_beta",
            dist.Normal(0.0, 3.0),
            sample_shape=(N_features, N_variants - 1),
        )

        beta = numpyro.deterministic(
            "beta",
            jnp.column_stack(
                (raw_beta, jnp.zeros(N_features))
            ),  # All parameters are relative to last column / variant
        )

        logits = jnp.dot(X, beta)  # Logit frequencies by variant

    freq = numpyro.deterministic("freq", softmax(logits, axis=-1))

    # Evaluate likelihood using either Multinomial or Dirichlet-multinomial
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

    # Compute growth advantage from model
    if tau is not None:
        numpyro.deterministic(
            "ga", jnp.exp(beta[-1, :-1] * tau)
        )  # Last row corresponds to linear predictor / growth advantage


class MultinomialLogisticRegression(ModelSpec):
    def __init__(
        self,
        tau: float,
        dir_multinomial=False,
        xi_prior: Optional[float] = None,
    ) -> None:
        """Construct ModelSpec for Multinomial logistic regression

        Parameters
        ----------
        tau:
            Assumed generation time for conversion to relative R.
        dir_multinomial:
            Whether to use a Dirichlet-Multinomial likelihood for sequence counts.
            Default is False.
        xi_prior:
            Prior on seq_counts overdispersion magnitude only used when dir_multinomial == True.

        Returns
        -------
        MultinomialLogisticRegression
        """
        self.tau = tau  # Fixed generation time
        self.dir_multinomial = dir_multinomial
        self.xi_prior = xi_prior
        self.model_fn = partial(
            MLR_numpyro, dir_multinomial=self.dir_multinomial, xi_prior=self.xi_prior
        )

    @staticmethod
    def make_ols_feature(start, stop):
        """
        Construct simple OLS features (1, x) for MultinomialLogisticRegression.

        Parameters
        ----------
        start:
            Start value for OLS feature.
        stop:
            Stop value for OLS feature.
        """
        t = jnp.arange(start=start, stop=stop)
        return jnp.column_stack((jnp.ones_like(t), t))

    def augment_data(self, data: dict) -> None:
        T = len(data["N"])
        data["tau"] = self.tau
        data["X"] = self.make_ols_feature(0, T)  # Use intercept and time as predictors
        t_anchor, C, C_anchor = compute_logit_anchors(data["seq_counts"])
        data["t_anchor"] = t_anchor
        data["C"] = C
        data["C_anchor"] = C_anchor

    @staticmethod
    def forecast_frequencies(samples, forecast_L):
        """
        Use posterior daily growth rates and final observed-period frequencies
        to forecast posterior frequencies without large-t intercept cancellation.
        """
        last_freq = jnp.clip(jnp.array(samples["freq"])[:, -1, :], 1e-30, 1.0)
        log_last = jnp.log(last_freq)  # (S, V)
        r = jnp.array(samples["beta"])[:, -1, :]  # (S, V)
        dt = jnp.arange(1, forecast_L + 1, dtype=r.dtype)  # (L,)
        logits = log_last[:, None, :] + dt[None, :, None] * r[:, None, :]
        samples["freq_forecast"] = softmax(logits, axis=-1)
        return samples
