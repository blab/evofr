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
from .multinomial_logistic_regression import (
    MultinomialLogisticRegression,
    compute_logit_anchors,
    simulate_MLR,
)


def compute_hier_logit_anchors(seq_counts: np.ndarray, smooth_window: int = 7):
    """Per-group version of ``compute_logit_anchors`` for ``seq_counts`` of
    shape ``(T, V, G)``. When a variant has zero observations in a particular
    group, its anchor date falls back to its pooled-across-groups median date.
    """
    Y = np.nan_to_num(np.asarray(seq_counts, dtype=np.float64), nan=0.0)
    T, V, G = Y.shape
    global_anchor, _, _ = compute_logit_anchors(Y.sum(axis=-1), smooth_window=smooth_window)

    t_anchors = []
    Cs = []
    C_anchors = []
    for g in range(G):
        ta, Cg, _ = compute_logit_anchors(Y[:, :, g], smooth_window=smooth_window)
        # Fall back to global anchor for variants absent in group g.
        absent = Y[:, :, g].sum(axis=0) == 0
        ta = np.where(absent, global_anchor, ta)
        ta_idx = np.clip(np.round(ta).astype(np.int64), 0, max(T - 1, 0))
        t_anchors.append(ta.astype(np.float32))
        Cs.append(Cg)
        C_anchors.append(Cg[ta_idx, :])

    return (
        np.stack(t_anchors, axis=-1),   # (V, G)
        np.stack(Cs, axis=-1),          # (T, V, G)
        np.stack(C_anchors, axis=-1),   # (V, V, G)
    )


def simulate_hier_mlr(growth_advantages, freq0, tau, Ns):
    # Assume all are in list of size groups
    assert len(growth_advantages) == len(freq0)
    assert len(growth_advantages) == len(Ns)
    groups = len(growth_advantages)
    seq_counts = []
    for group in range(groups):
        _, sc_group = simulate_MLR(
            growth_advantages[group], freq0[group], tau, Ns[group]
        )
        seq_counts.append(sc_group)
    return seq_counts


def hier_MLR_numpyro(
    seq_counts,
    N,
    X,
    tau=None,
    pool_scale=None,
    beta_loc_scale=None,
    xi_prior=None,
    xi_by_group=False,
    pred=False,
    var_names=None,
    t_anchor=None,
    C=None,
    C_anchor=None,
):
    N_time, N_variants, N_groups = seq_counts.shape
    _, N_features, _ = X.shape

    pool_scale = 0.1 if pool_scale is None else pool_scale
    beta_loc_scale = 1.0 if beta_loc_scale is None else beta_loc_scale

    # Sampling intercept and fitness parameters
    reparam_config = {
        "beta_loc": TransformReparam(),
        "beta_scale": TransformReparam(),
        "alpha": TransformReparam(),
        "raw_beta": TransformReparam(),
    }
    with numpyro.handlers.reparam(config=reparam_config):
        beta_scale = numpyro.sample(
            "beta_scale",
            dist.TransformedDistribution(
                dist.HalfNormal(1.0),
                dist.transforms.AffineTransform(0.0, pool_scale),
            ),
        )
        with numpyro.plate("variants", N_variants - 1, dim=-2):
            # Define loc and scale for fitness beta
            beta_loc = numpyro.sample(
                "beta_loc",
                dist.TransformedDistribution(
                    dist.Normal(0.0, 1.0),
                    dist.transforms.AffineTransform(0.0, beta_loc_scale),
                ),
            )

            # Use location and scale parameter to draw within group
            with numpyro.plate("group", N_groups, dim=-1):
                # Leave intercept alpha unpooled
                raw_alpha = numpyro.sample(
                    "alpha",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0),
                        dist.transforms.AffineTransform(0.0, 6.0),
                    ),
                )
                raw_beta = numpyro.sample(
                    "raw_beta",
                    dist.TransformedDistribution(
                        dist.Normal(0.0, 1.0),
                        dist.transforms.AffineTransform(beta_loc, beta_scale),
                    ),
                )

    if t_anchor is not None and C is not None and C_anchor is not None:
        # Anchored logits per group: alpha[v, g] is the variant logit at its
        # own median date t_anchor[v, g] relative to the empirical-mean growth
        # envelope, avoiding multi-year intercept underflow and prior shrinkage.
        alpha = jnp.concatenate(
            (raw_alpha, jnp.zeros((1, N_groups))), axis=0
        )  # (V, G)
        r = jnp.concatenate(
            (raw_beta, jnp.zeros((1, N_groups))), axis=0
        )  # (V, G)

        t = jnp.arange(N_time, dtype=r.dtype)  # (T,)
        m = jnp.einsum("tvg,vg->tg", C, r)  # (T, G)
        m_anchor = jnp.einsum("ujg,jg->ug", C_anchor, r)  # (V, G)
        logits = (
            alpha[None, :, :]
            + (t[:, None, None] - t_anchor[None, :, :]) * r[None, :, :]
            - (m[:, None, :] - m_anchor[None, :, :])
        )  # (T, V, G)

        beta_0_raw = alpha - t_anchor * r + m_anchor
        beta_0 = beta_0_raw - beta_0_raw[-1:, :]
        beta = numpyro.deterministic("beta", jnp.stack((beta_0, r), axis=0))
    else:
        # All parameters are relative to last column / variant
        beta = numpyro.deterministic(
            "beta",
            jnp.concatenate(
                (
                    jnp.stack((raw_alpha, raw_beta)),
                    jnp.zeros((N_features, 1, N_groups)),
                ),
                axis=1,
            ),
        )

        # (T, F, G) times (F, V, G) -> (T, V, G)
        dot_by_group = vmap(jnp.dot, in_axes=(-1, -1), out_axes=-1)
        logits = dot_by_group(X, beta)  # Logit frequencies by variant

    # Evaluate likelihood
    if xi_prior is None:
        obs = None if pred else np.swapaxes(np.nan_to_num(seq_counts), 1, 2)

        _seq_counts = numpyro.sample(
            "_seq_counts",
            dist.MultinomialLogits(
                logits=jnp.swapaxes(logits, 1, 2), total_count=np.nan_to_num(N)
            ),
            obs=obs,
        )

        # Re-ordering so groups are last
        seq_counts = numpyro.deterministic(
            "seq_counts", jnp.swapaxes(_seq_counts, 2, 1)
        )
    else:
        # Overdispersion in sequence counts
        if xi_by_group:
            with numpyro.plate("group", N_groups, dim=-1):
                xi = numpyro.sample("xi", dist.Beta(1, xi_prior))
            trans_xi = (jnp.reciprocal(xi) - 1)[None, :, None]
        else:
            xi = numpyro.sample("xi", dist.Beta(1, xi_prior))
            trans_xi = jnp.reciprocal(xi) - 1

        obs = None if pred else np.swapaxes(np.nan_to_num(seq_counts), 1, 2)
        _freq = softmax(logits, axis=1)
        _seq_counts = numpyro.sample(
            "_seq_counts",
            dist.DirichletMultinomial(
                concentration=1e-8 + trans_xi * jnp.swapaxes(_freq, 1, 2),
                total_count=np.nan_to_num(N),
            ),
            obs=obs,
        )

        # Re-ordering so groups are last
        seq_counts = numpyro.deterministic(
            "seq_counts", jnp.swapaxes(_seq_counts, 2, 1)
        )

    # Compute frequency
    numpyro.deterministic("freq", softmax(logits, axis=1))

    # Compute growth advantage from model
    if tau is not None:
        numpyro.deterministic(
            "ga", jnp.exp(beta[-1, :-1, :] * tau)
        )  # Last row corresponds to linear predictor / growth advantage
        numpyro.deterministic("ga_loc", jnp.exp(beta_loc[:, 0] * tau))


class HierMLR(ModelSpec):
    def __init__(
        self,
        tau: float,
        pool_scale: Optional[float] = None,
        beta_loc_scale: Optional[float] = None,
        xi_prior: Optional[float] = None,
        xi_by_group: bool = False,
    ) -> None:
        """Construct ModelSpec for Hierarchial multinomial logistic regression.

        Parameters
        ----------
        tau:
            Assumed generation time for conversion to relative R.

        pool_scale:
            Prior standard deviation for pooling of growth advantages.

        beta_loc_scale:
            Prior standard deviation for the hierarchical mean daily growth
            rate ``beta_loc`` (default 1.0 per day).

        xi_prior:
            Prior strength on over-dispersion of sequence counts.
            No over-dispersion is modeled if this is left as None.

        xi_by_group:
            If over-dispersion is present, this determines whether each geography has its own over-dispersion.

        Returns
        -------
        HierMLR
        """
        self.tau = tau  # Fixed generation time
        self.pool_scale = pool_scale  # Prior std for coefficients
        self.beta_loc_scale = beta_loc_scale  # Prior std for mean growth rates
        self.xi_prior = xi_prior  # Over-dispersion prior
        self.xi_by_group = xi_by_group
        self.model_fn = partial(
            hier_MLR_numpyro,
            pool_scale=self.pool_scale,
            beta_loc_scale=self.beta_loc_scale,
            xi_prior=self.xi_prior,
            xi_by_group=self.xi_by_group,
        )

    @staticmethod
    def make_ols_feature(start, stop, n_groups):
        """
        Construct simple OLS features (1, x) for HierMLR as nd.array.

        Parameters
        ----------
        start:
            Start value for OLS feature.
        stop:
            Stop value for OLS feature.

        n_groups:
            number of groups in the hierarchical model.
        """
        X_flat = MultinomialLogisticRegression.make_ols_feature(start, stop)
        return np.stack([X_flat] * n_groups, axis=-1)

    def augment_data(self, data: dict) -> None:
        T, G = data["N"].shape
        data["tau"] = self.tau
        data["X"] = self.make_ols_feature(0, T, G)
        t_anchor, C, C_anchor = compute_hier_logit_anchors(data["seq_counts"])
        data["t_anchor"] = t_anchor
        data["C"] = C
        data["C_anchor"] = C_anchor

    @staticmethod
    def forecast_frequencies(samples, forecast_L):
        """
        Use posterior daily growth rates and final observed-period frequencies
        to forecast posterior frequencies without large-t intercept cancellation.
        """
        last_freq = jnp.clip(jnp.array(samples["freq"])[:, -1, :, :], 1e-30, 1.0)
        log_last = jnp.log(last_freq)  # (S, V, G)
        r = jnp.array(samples["beta"])[:, -1, :, :]  # (S, V, G)
        dt = jnp.arange(1, forecast_L + 1, dtype=r.dtype)  # (L,)
        logits = log_last[:, None, :, :] + dt[None, :, None, None] * r[:, None, :, :]
        samples["freq_forecast"] = softmax(logits, axis=-2)  # (S, L, V, G)
        return samples
