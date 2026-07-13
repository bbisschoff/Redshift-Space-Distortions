# Code Review Notes

## Scope of this review

The uploaded notebook and `Pipeline_Classes.py` were inspected for public
portfolio use. The repository has been reorganised and sanitised, but the full
research-prototype module has not been independently validated line by line.

## Changes made

1. Removed all stored notebook outputs and execution counts.
2. Removed embedded numerical result logs.
3. Removed dependence on private research files from the quick demo.
4. Added a deterministic random-number generator.
5. Added a small installable package, tests, documentation and `.gitignore`.
6. Added a lightweight synthetic workflow that runs without CAMB or MCMC.
7. Retained the original class-based implementation as
   `research_pipeline.py` for traceability.

## Important technical concerns in the original workflow

### MCMC convergence

The source notebook uses short demonstration chains in places. Posterior
summaries should not be reported without checking at least:

- walker traces and stationarity;
- integrated autocorrelation time;
- effective sample size;
- sensitivity to initialisation;
- burn-in choice; and
- stability across repeated chains.

### Covariance estimation

Some exploratory settings use very few realisations relative to the
data-vector dimension. Such a sample covariance is rank-deficient. Eigenvalue
clipping or jitter may make inversion numerically possible, but it does not
recover the information missing from an undersampled covariance.

### Parameter filtering

The prototype contains a `Cut_params` helper that can filter parameter arrays
separately. Independent filtering risks destroying posterior correlations.
Any parameter cut should apply a single joint row mask to the flattened chain.

### Mutable default arguments

Several prototype functions use list defaults such as `[]`. Mutable defaults
should be replaced by `None` and constructed inside the function.

### Reproducibility

The prototype often uses the global NumPy random state. The public core module
uses `numpy.random.Generator` instead.

### Model assumptions

The Kaiser plus damping model, prior bounds, covariance regularisation and
additive-jitter model are assumptions. They should be stated and stress-tested,
not treated as neutral numerical choices.

## Recommended next engineering work

- Split the 2,500-line prototype module into simulation, transforms,
  covariance, plotting and inference modules.
- Add docstring examples and type hints to public functions.
- Replace print statements with structured logging.
- Add unit tests for forward/inverse transforms and covariance regularisation.
- Add an integration test using a very small deterministic grid.
- Add automated formatting and linting only after the scientific behaviour is
  frozen and regression-tested.
