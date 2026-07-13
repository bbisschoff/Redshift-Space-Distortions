# Synthetic RSD Reconstruction Pipeline

A portfolio-safe, synthetic-data implementation of an anisotropic
power-spectrum workflow. The repository demonstrates scientific Python,
simulation, Fourier/Legendre analysis, covariance estimation, reproducibility
and preparation for Bayesian inference.

## What this repository demonstrates

- Construction of a synthetic Kaiser plus Fingers-of-God \(P(k,\mu)\) model
- Projection onto the \(\ell=0,2,4\) Legendre multipoles
- Reconstruction of a truncated \(P(k,\mu)\) expansion
- Repeated synthetic realisations and sample-covariance estimation
- A retained class-based research prototype for correlation-function
  reconstruction, covariance regularisation and optional MCMC
- Tests for core numerical behaviour and reproducibility

```mermaid
flowchart LR
    A[Linear spectrum] --> B[Synthetic P(k, mu)]
    B --> C[Legendre multipoles]
    C --> D[Truncated reconstruction]
    B --> E[Repeated realisations]
    E --> F[Covariance estimate]
    F --> G[Optional Bayesian inference]
```

## Synthetic preview

![Synthetic multipoles](assets/synthetic_multipoles.png)

## Public-data statement

This repository contains **synthetic inputs only**. It excludes real survey
data, collaboration files, private paths, stored MCMC chains and unpublished
numerical outputs.


## Quick start

```bash
git clone YOUR-REPOSITORY-URL
cd synthetic-rsd-reconstruction-pipeline

python -m venv .venv
source .venv/bin/activate
# On Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install -e ".[notebook,dev]"
pytest
python run_demo.py
jupyter lab
```

Open:

```text
notebooks/synthetic_pipeline_demo.ipynb
```

The lightweight demo uses a synthetic power-law spectrum and does not require
CAMB, emcee or GetDist.

## Optional full workflow

```bash
python -m pip install -e ".[full,dev]"
```

Then review:

```text
notebooks/full_pipeline_sanitized.ipynb
```

The full notebook is computationally heavier and retains research-prototype
code. Read `CODE_REVIEW_NOTES.md` before interpreting its results.

## Repository structure

```text
.
├── notebooks/
│   ├── synthetic_pipeline_demo.ipynb
│   └── full_pipeline_sanitized.ipynb
├── src/synthetic_rsd_pipeline/
│   ├── __init__.py
│   ├── models.py
│   └── research_pipeline.py
├── tests/
│   └── test_models.py
├── outputs/
├── run_demo.py
├── pyproject.toml
├── requirements.txt
├── requirements-full.txt
├── CODE_REVIEW_NOTES.md
└── PUBLIC_RELEASE_CHECKLIST.md
```

## Scientific limitations

This repository is a demonstration, not a validated cosmological measurement.
In particular:

- quick-run MCMC settings cannot establish convergence;
- a covariance estimated from too few realisations may be singular or unstable;
- covariance regularisation changes the effective statistical model;
- likelihood, prior and jitter assumptions require justification;
- a finite multipole expansion omits higher-order angular structure; and
- numerical agreement on synthetic data does not establish validity on survey
  data.

## Tests

```bash
pytest
```

The current tests cover reproducible synthetic generation, parameter
validation, output shapes and basic numerical sanity. They do not validate the
full scientific pipeline.

## License

No open-source licence has been selected. Confirm code ownership and
supervisor/collaboration approval before adding a licence or publishing the
repository.
