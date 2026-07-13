"""Public, synthetic-data utilities for an anisotropic power-spectrum demo.

The functions in this module do not load survey data. They generate and analyse
synthetic P(k, mu) fields for portfolio and teaching purposes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import simpson, trapezoid
from scipy.interpolate import interp1d
from scipy.special import eval_legendre

try:
    import camb
except ImportError:  # CAMB is an optional dependency.
    camb = None

FloatArray = NDArray[np.floating[Any]]


def power_law_spectrum(
    k_min: float,
    k_max: float,
    n_k: int,
    amplitude: float = 5_000.0,
    index: float = -1.0,
    exponential_cutoff: float | None = 0.2,
) -> Callable[[FloatArray], FloatArray]:
    """Return an interpolated synthetic linear power spectrum.

    Parameters
    ----------
    k_min, k_max
        Positive wave-number limits.
    n_k
        Number of interpolation points.
    amplitude
        Overall normalisation.
    index
        Power-law index.
    exponential_cutoff
        Optional damping scale. Set to ``None`` to disable damping.
    """
    if k_min <= 0 or k_max <= k_min:
        raise ValueError("Require 0 < k_min < k_max.")
    if n_k < 4:
        raise ValueError("n_k must be at least 4.")

    k = np.linspace(k_min, k_max, n_k)
    spectrum = amplitude * k**index
    if exponential_cutoff is not None:
        spectrum *= np.exp(-k / exponential_cutoff)

    return interp1d(
        k,
        spectrum,
        kind="cubic",
        bounds_error=False,
        fill_value=0.0,
    )


def camb_linear_power_spectrum(
    k_min: float,
    k_max: float,
    n_k: int,
    cosmology: dict[str, Any],
    amplitude_scale: float = 1.0,
) -> Callable[[FloatArray], FloatArray]:
    """Return a CAMB-based linear matter-power-spectrum interpolator.

    CAMB is optional. Install the ``full`` dependency group before using this
    function.
    """
    if camb is None:
        raise ImportError(
            "CAMB is not installed. Use power_law_spectrum() for the quick "
            "synthetic demo, or install the optional full dependencies."
        )

    required = {"z", "H0", "ombh2", "omch2", "As", "ns", "TCMB"}
    missing = required.difference(cosmology)
    if missing:
        raise KeyError(f"Missing cosmology keys: {sorted(missing)}")

    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=cosmology["H0"],
        ombh2=cosmology["ombh2"],
        omch2=cosmology["omch2"],
        TCMB=cosmology["TCMB"],
    )
    pars.InitPower.set_params(As=cosmology["As"], ns=cosmology["ns"])
    pars.set_matter_power(redshifts=cosmology["z"], kmax=k_max)
    results = camb.get_results(pars)
    k_h, _, p_k = results.get_matter_power_spectrum(
        minkh=k_min,
        maxkh=k_max,
        npoints=n_k,
    )

    # Preserve the scaling convention used in the source research notebook.
    scaled = p_k[0] / 5_000.0 * amplitude_scale
    return interp1d(
        k_h,
        scaled,
        kind="cubic",
        bounds_error=False,
        fill_value=0.0,
    )


def pkmu_model(
    linear_spectrum: Callable[[FloatArray], FloatArray] | FloatArray,
    k_mesh: FloatArray,
    mu_mesh: FloatArray,
    growth_rate: float,
    bias: float,
    sigma_v: float,
    damping: str = "lorentz",
) -> FloatArray:
    """Construct a Kaiser plus Fingers-of-God synthetic P(k, mu) model."""
    if callable(linear_spectrum):
        p_linear = np.asarray(linear_spectrum(k_mesh), dtype=float)
    else:
        p_linear = np.asarray(linear_spectrum, dtype=float)
        if p_linear.ndim == 1:
            p_linear = p_linear[:, None]

    kaiser = (bias + growth_rate * mu_mesh**2) ** 2
    damping_key = damping.lower()

    if damping_key == "lorentz":
        fog = 1.0 / (1.0 + (k_mesh * mu_mesh * sigma_v) ** 2)
    elif damping_key == "gaussian":
        fog = np.exp(-0.5 * (k_mesh * mu_mesh * sigma_v) ** 2)
    else:
        raise ValueError("damping must be 'lorentz' or 'gaussian'.")

    return p_linear * kaiser * fog


def generate_synthetic_pkmu(
    linear_spectrum: Callable[[FloatArray], FloatArray] | FloatArray,
    k_mesh: FloatArray,
    mu_mesh: FloatArray,
    growth_rate: float,
    bias: float,
    sigma_v: float,
    damping: str = "lorentz",
    noise_amplitude_k: float = 0.0,
    noise_amplitude_mu: float = 0.0,
    noise_scale: float = 1.0,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Generate a noisy synthetic P(k, mu) realisation reproducibly."""
    model = pkmu_model(
        linear_spectrum,
        k_mesh,
        mu_mesh,
        growth_rate,
        bias,
        sigma_v,
        damping=damping,
    )

    if noise_scale <= 0 or (
        noise_amplitude_k == 0 and noise_amplitude_mu == 0
    ):
        return model.copy()

    generator = np.random.default_rng() if rng is None else rng
    random_component = generator.normal(size=model.shape)
    k_scale = noise_amplitude_k * k_mesh / np.max(k_mesh)
    mu_scale = noise_amplitude_mu * (1.0 - np.abs(mu_mesh))
    return model + random_component * (k_scale + mu_scale) * noise_scale


def compute_multipoles(
    k_values: FloatArray,
    mu_values: FloatArray,
    p_kmu: FloatArray,
    ell_values: Sequence[int] = (0, 2, 4),
    method: str = "simpson",
) -> dict[int, FloatArray]:
    """Project P(k, mu) onto Legendre multipoles."""
    k_values = np.asarray(k_values, dtype=float)
    mu_values = np.asarray(mu_values, dtype=float)
    p_kmu = np.asarray(p_kmu, dtype=float)

    if p_kmu.shape != (k_values.size, mu_values.size):
        raise ValueError(
            "p_kmu must have shape (len(k_values), len(mu_values))."
        )

    method_key = method.lower()
    output: dict[int, FloatArray] = {}

    for ell in ell_values:
        legendre = eval_legendre(ell, mu_values)
        integrand = p_kmu * legendre[None, :]

        if method_key == "simpson":
            integral = simpson(integrand, x=mu_values, axis=1)
        elif method_key in {"trapezoid", "trapz"}:
            integral = trapezoid(integrand, x=mu_values, axis=1)
        else:
            raise ValueError("method must be 'simpson' or 'trapezoid'.")

        output[int(ell)] = (2 * ell + 1) * integral / 2.0

    return output


def reconstruct_pkmu(
    multipoles: dict[int, FloatArray],
    mu_values: FloatArray,
) -> FloatArray:
    """Reconstruct a truncated P(k, mu) expansion from multipoles."""
    if not multipoles:
        raise ValueError("multipoles cannot be empty.")

    mu_values = np.asarray(mu_values, dtype=float)
    first = np.asarray(next(iter(multipoles.values())), dtype=float)
    reconstruction = np.zeros((first.size, mu_values.size), dtype=float)

    for ell, values in multipoles.items():
        values = np.asarray(values, dtype=float)
        if values.shape != first.shape:
            raise ValueError("All multipole arrays must have the same shape.")
        reconstruction += values[:, None] * eval_legendre(ell, mu_values)[None, :]

    return reconstruction


# Compatibility aliases for the original research notebook.
Pk_linear = power_law_spectrum
Pk_CAMB = camb_linear_power_spectrum
Pkmu_func = pkmu_model
generate_synthetic_P_k_mu = generate_synthetic_pkmu
