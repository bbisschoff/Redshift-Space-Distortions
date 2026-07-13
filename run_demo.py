"""Run a lightweight, synthetic power-spectrum and multipole demonstration."""


###############################################################
# If Imports fail run the code below
from pathlib import Path
import sys


def find_repository_root(start: Path) -> Path:
    """Find the nearest parent containing pyproject.toml and src/."""
    for candidate in (start, *start.parents):
        if (
            (candidate / "pyproject.toml").exists()
            and (candidate / "src").exists()
        ):
            return candidate

    raise FileNotFoundError(
        "Could not locate the repository root. Open this notebook from "
        "inside the extracted repository directory."
    )


repository_root = find_repository_root(Path.cwd().resolve())
source_directory = repository_root / "src"

if str(source_directory) not in sys.path:
    sys.path.insert(0, str(source_directory))

print(f"Repository root: {repository_root}")
print(f"Package source: {source_directory}")
###############################################################


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from synthetic_rsd_pipeline import (
    compute_multipoles,
    generate_synthetic_pkmu,
    power_law_spectrum,
    reconstruct_pkmu,
)


def main() -> None:
    rng = np.random.default_rng(42)

    k = np.geomspace(0.01, 1.0, 128)
    mu = np.linspace(-1.0, 1.0, 129)
    k_mesh, mu_mesh = np.meshgrid(k, mu, indexing="ij")

    linear_spectrum = power_law_spectrum(
        k_min=float(k.min()),
        k_max=float(k.max()),
        n_k=512,
    )

    p_kmu = generate_synthetic_pkmu(
        linear_spectrum=linear_spectrum,
        k_mesh=k_mesh,
        mu_mesh=mu_mesh,
        growth_rate=0.6,
        bias=1.2,
        sigma_v=5.0,
        damping="lorentz",
        noise_amplitude_k=0.02,
        noise_amplitude_mu=0.01,
        rng=rng,
    )

    multipoles = compute_multipoles(k, mu, p_kmu, ell_values=(0, 2, 4))
    reconstructed = reconstruct_pkmu(multipoles, mu)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 5))
    for ell, values in multipoles.items():
        axis.plot(k, np.abs(values), label=fr"$\ell={ell}$")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"$k$")
    axis.set_ylabel(r"$|P_\ell(k)|$")
    axis.set_title("Synthetic power-spectrum multipoles")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "synthetic_multipoles.png", dpi=180)
    plt.close(figure)

    residual_rms = float(np.sqrt(np.mean((p_kmu - reconstructed) ** 2)))
    print(f"Synthetic grid shape: {p_kmu.shape}")
    print(f"Truncated-reconstruction RMS difference: {residual_rms:.6g}")
    print("Saved outputs/synthetic_multipoles.png")


if __name__ == "__main__":
    main()
