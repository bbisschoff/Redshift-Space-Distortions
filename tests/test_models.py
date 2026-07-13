import numpy as np
import pytest

from synthetic_rsd_pipeline import (
    compute_multipoles,
    generate_synthetic_pkmu,
    pkmu_model,
    power_law_spectrum,
    reconstruct_pkmu,
)


def test_power_law_spectrum_is_finite_and_positive():
    spectrum = power_law_spectrum(0.01, 1.0, 128)
    values = spectrum(np.array([0.02, 0.1, 0.5]))
    assert np.all(np.isfinite(values))
    assert np.all(values > 0)


def test_invalid_damping_raises():
    k = np.linspace(0.01, 1.0, 8)
    mu = np.linspace(-1.0, 1.0, 9)
    K, MU = np.meshgrid(k, mu, indexing="ij")
    spectrum = power_law_spectrum(0.01, 1.0, 64)

    with pytest.raises(ValueError):
        pkmu_model(spectrum, K, MU, 0.6, 1.2, 5.0, damping="invalid")


def test_synthetic_generation_is_reproducible():
    k = np.linspace(0.01, 1.0, 8)
    mu = np.linspace(-1.0, 1.0, 9)
    K, MU = np.meshgrid(k, mu, indexing="ij")
    spectrum = power_law_spectrum(0.01, 1.0, 64)

    first = generate_synthetic_pkmu(
        spectrum,
        K,
        MU,
        0.6,
        1.2,
        5.0,
        noise_amplitude_k=0.02,
        rng=np.random.default_rng(7),
    )
    second = generate_synthetic_pkmu(
        spectrum,
        K,
        MU,
        0.6,
        1.2,
        5.0,
        noise_amplitude_k=0.02,
        rng=np.random.default_rng(7),
    )
    assert np.allclose(first, second)


def test_multipole_shapes_and_reconstruction_shape():
    k = np.geomspace(0.01, 1.0, 32)
    mu = np.linspace(-1.0, 1.0, 65)
    K, MU = np.meshgrid(k, mu, indexing="ij")
    spectrum = power_law_spectrum(0.01, 1.0, 128)
    p_kmu = pkmu_model(spectrum, K, MU, 0.6, 1.2, 5.0)

    multipoles = compute_multipoles(k, mu, p_kmu)
    assert set(multipoles) == {0, 2, 4}
    assert all(values.shape == k.shape for values in multipoles.values())

    reconstructed = reconstruct_pkmu(multipoles, mu)
    assert reconstructed.shape == p_kmu.shape
