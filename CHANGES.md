This is the changelog for evofr.
All notable changes in a release will be documented in this file.

This changelog is intended for _humans_ and follows many of the principles from [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

Versions for this project follow the [Semantic Versioning rules](https://semver.org/spec/v2.0.0.html).
Each heading below is a version released to [PyPI](https://pypi.org/project/evofr/) and the date it was released.
The "__NEXT__" heading below describes changes in the unreleased development source code and as such may not be routinely kept up to date.

# __NEXT__

# 0.3.0 (December 6, 2026)

## Features

 - Add `TimeVaryingMLR` (`evofr.TimeVaryingMLR`), an anchored multinomial logistic regression model allowing smooth time-varying per-variant daily growth rates $r_v(t) = r_{0,v} + \delta_v(t)$ with a compact per-variant active-span orthogonal SVD basis (`matern32`, `rbf`, or `rw` temporal priors), smooth outside-span tapering so extinct variants never resurrect, exact constant-MLR nesting as `fixed_sigma -> 0`, and anchored `forecast_frequencies`.

# 0.2.2 (December 5, 2026)

## Changes

 - Anchor `MultinomialLogisticRegression` and `HierMLR` logits at each variant's count-weighted median sampling date relative to the empirical-frequency-weighted mean growth rate, eliminating multi-year intercept underflow and prior shrinkage while preserving the exact multinomial likelihood, and anchor `forecast_frequencies` on final observed-period frequencies.
 - Add an optional `predict_obs` flag (default `True`) to `InferMCMC` / `MCMCHandler.predict` so callers that only need latent frequencies and growth advantages can skip expensive posterior-predictive `Multinomial` sampling.
 - Export 4 decimal places (up from 3) for non-dated scalar posterior sites (e.g. `ga`) in `get_sites_variants_tidy` to avoid truncation error on small multi-year growth advantages.
 - Flag `RelativeFitnessHSGP` with a docstring notice and runtime `UserWarning` documenting known bugs in its HSGP spectral approximation and masking logic.
 - Replace the non-PEP-508 `pyyaml = "^5 || ^6"` specifier in `pyproject.toml` with `">=5,<7"`.

# 0.2.1 (June 18, 2026)

## Changes

 - Relax the `numpy` and `pandas` dependency constraints from `^` (which capped both below 2.0) to `>=`, so evofr installs against modern numpy/pandas (2.x/3.x) and on Python 3.12+ without falling back to building old, unsupported source releases.

# 0.2.0 (February 9, 2026)

## Features

 - Support alternate point estimators for posterior distributions of frequencies and growth advantages (e.g., mean or median). See [#65](https://github.com/blab/evofr/pull/65) for more.
