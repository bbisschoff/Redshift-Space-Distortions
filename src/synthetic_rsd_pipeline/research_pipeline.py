"""Research-prototype implementation supporting the full notebook workflow.

This module is retained close to the source version so that the public,
synthetic notebook remains traceable to the original work. It is not presented
as production software. Review the methodological and code-quality notes in
CODE_REVIEW_NOTES.md before relying on it for scientific inference.
"""

import numpy as np
import os
import time
import matplotlib.pyplot as plt
from numpy.fft import fft2, fftshift, ifftshift, fftfreq
from scipy.special import spherical_jn, legendre
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.integrate import simpson
from numpy.polynomial.legendre import leggauss
from scipy.signal import windows

# Assign hanning to windows.hann
hanning = windows.hann

# Attempt to import CAMB, a popular cosmology library.
# If not installed, the Pk_CAMB function will not be available.
try:
    import camb
except ImportError:
    camb = None
    print("Warning: CAMB not found. Pk_CAMB function will not work.")




# ====================================================================================================
# --- SIM_Corr_2D Class (Simulation Pipeline) ---
# ====================================================================================================
class SIM_Corr_2D:
    """
    A class to simulate and analyze 2D correlation functions from power spectra.

    This class handles the generation of power spectra with various models,
    adds noise, calculates power spectrum multipoles, and then converts
    these into 2D correlation functions using both direct integration and
    a Fourier transform approach.
    """
    def __init__(self, Pk_lin_func, damping_type, pk_mu_model, generate_pk_mu_func, calculate_power_spectrum_multipoles, multipole_pars,
                 k_min, k_max, nk, k_log,
                 mu_min, mu_max, nmu, mu_log,
                 r_min, r_max, nr, r_log,
                 l_orders_to_use, noise_amplitude_k,
                 noise_amplitude_mu, noise_scale_factor, num_realizations, output_dir,
                 b, f, sigma_v, integration_factor, fft_window_type='hanning'):
        """
        Initializes the SIM_Corr_2D simulation.

        Args:
            Pk_lin_func (callable): Function for the linear power spectrum.
            damping_type (str): Type of damping model to apply.
            pk_mu_model (callable): Function for the P(k, mu) model.
            generate_pk_mu_func (callable): Function to generate the P(k, mu) array.
            calculate_power_spectrum_multipoles (callable): Function to compute P_l(k).
            multipole_pars (dict): Parameters for the multipole calculation.
            k_min, k_max, nk (float, float, int): Grid parameters for k-space.
            k_log (bool): Use a logarithmic grid for k.
            mu_min, mu_max, nmu (float, float, int): Grid parameters for mu-space.
            mu_log (bool): Use a logarithmic grid for mu.
            r_min, r_max, nr (float, float, int): Grid parameters for real-space.
            r_log (bool): Use a logarithmic grid for r.
            l_orders_to_use (list): Legendre multipole orders to use (e.g., [0, 2, 4]).
            noise_amplitude_k (float): Amplitude of k-space noise.
            noise_amplitude_mu (float): Amplitude of mu-space noise.
            noise_scale_factor (float): Scaling factor for the noise.
            num_realizations (int): Number of simulations to run.
            output_dir (str): Directory to save output files.
            b (float): Bias parameter.
            f (float): Growth rate parameter.
            sigma_v (float): Velocity dispersion parameter.
            integration_factor (float): Factor to scale integration grid density and range.
            fft_window_type (str): Type of window to apply for FFT ('hanning' or 'none').
        """
        self.Pk_lin_func = Pk_lin_func
        self.damping_type = damping_type
        self.pk_mu_model = pk_mu_model
        self.generate_pk_mu_func = generate_pk_mu_func
        self.calculate_power_spectrum_multipoles = calculate_power_spectrum_multipoles
        self.multipole_pars = multipole_pars

        self.k_min, self.k_max, self.nk = k_min, k_max, nk
        self.mu_min, self.mu_max, self.nmu = mu_min, mu_max, nmu
        self.r_min, self.r_max, self.nr = r_min, r_max, nr

        self.l_orders_to_use = l_orders_to_use
        self.noise_amplitude_k = noise_amplitude_k
        self.noise_amplitude_mu = noise_amplitude_mu
        self.noise_scale_factor = noise_scale_factor
        self.num_realizations = num_realizations
        self.output_dir = output_dir

        self.b = b
        self.f = f
        self.sigma_v = sigma_v
        self.integration_factor = integration_factor
        self.fft_window_type = fft_window_type

        os.makedirs(output_dir, exist_ok=True)

        if not k_log:
            self.k_grid = np.linspace(self.k_min, self.k_max, self.nk)
        else:
            self.k_grid = np.logspace(np.log10(self.k_min), np.log10(self.k_max), self.nk)
        if not mu_log:
            self.mu_grid = np.linspace(self.mu_min, self.mu_max, self.nmu)
        else:
            self.mu_grid = np.logspace(np.log10(self.mu_min), np.log10(self.mu_max), self.nmu)
        if not r_log:
            self.r_grid = np.linspace(self.r_min, self.r_max, self.nr)
        else:
            self.r_grid = np.logspace(np.log10(self.r_min), np.log10(self.r_max), self.nr)

        self.K_mesh, self.MU_mesh = np.meshgrid(self.k_grid, self.mu_grid, indexing='ij')

        # Grids for the reconstruction from multipoles
        self.r_perp_grid_2d = np.linspace(self.r_min, self.r_max, self.nr)
        self.r_par_grid_2d = np.linspace(-self.r_max, self.r_max, self.nr * 2 - 1)

    def _calculate_correlation_multipoles_direct(self, k_grid, P_l_k_multipoles, r_grid_output):
        """
        Calculates correlation function multipoles xi_l(r) by direct integration of P_l(k).
        """
        xi_l_r_multipoles = {l: np.zeros_like(r_grid_output, dtype=float) for l in self.l_orders_to_use}

        # Use a high-resolution, logarithmically spaced grid for integration (adjusted)
        k_min_int = k_grid.min() / 10.0 # Adjusted from self.integration_factor
        k_max_int = k_grid.max() * 10.0 # Adjusted from self.integration_factor
        nk_int = len(k_grid) * 5 # Adjusted from self.integration_factor
        k_integration_grid = np.logspace(np.log10(k_min_int), np.log10(k_max_int), int(nk_int)) # Cast to int

        for l in self.l_orders_to_use:
            if l % 2 != 0:
                continue

            if l not in P_l_k_multipoles:
                print(f"Warning: P_l_k for l={l} not found. Skipping correlation calculation for this multipole.")
                continue

            # Interpolate the simulated P_l(k) onto the high-res integration grid
            P_l_k_interp = np.interp(k_integration_grid, k_grid, P_l_k_multipoles[l], left=0, right=0)

            integrand_matrix = np.zeros((len(r_grid_output), len(k_integration_grid)))

            for i, r_val in enumerate(r_grid_output):
                if r_val == 0:
                    integrand_matrix[i, :] = 0.0
                else:
                    integrand_matrix[i, :] = k_integration_grid**2 * P_l_k_interp * spherical_jn(l, k_integration_grid * r_val)

            # xi_l(r) = (i^l / 2pi^2) * Integral[k^2 P_l(k) j_l(kr)]
            # For even l, i^l = (-1)^(l/2)
            xi_l_r_multipoles[l] = ((-1)**(l//2) / (2 * np.pi**2)) * np.trapz(integrand_matrix, x=k_integration_grid, axis=1)

        return xi_l_r_multipoles

    def _jacobian_transform_pk_to_pk_per_par(self, P_k_mu, k_grid, mu_grid):
        """
        Performs a Jacobian transformation from P(k,mu) to P(k_perp, k_par) onto a
        regular grid, suitable for FFT.
        """
        k_perp_max = np.max(k_grid * np.sqrt(1 - mu_grid**2))
        k_par_max = np.max(k_grid * mu_grid)
        
        nk_perp = len(k_grid)
        nk_par = len(mu_grid)
        
        k_perp_grid_fft = np.linspace(-k_perp_max, k_perp_max, nk_perp)
        k_par_grid_fft = np.linspace(-k_par_max, k_par_max, nk_par)
        
        K_PERP_mesh, K_PAR_mesh = np.meshgrid(k_perp_grid_fft, k_par_grid_fft, indexing='ij')

        K_new = np.sqrt(K_PERP_mesh**2 + K_PAR_mesh**2)
        MU_new = np.where(K_new != 0, K_PAR_mesh / K_new, 0.0)
        MU_new = np.clip(MU_new, -1.0, 1.0)
        
        interp_Pk_mu = RegularGridInterpolator((k_grid, mu_grid), P_k_mu, method='linear', bounds_error=False, fill_value=0.0)
        P_k_perp_k_par = interp_Pk_mu((K_new, MU_new))
        
        return P_k_perp_k_par, k_perp_grid_fft, k_par_grid_fft

    def _inverse_fourier_transform_pk_per_par_to_xi_r_per_par(self, P_k_perp_k_par, k_perp_grid, k_par_grid):
        """
        Performs a 2D inverse Fourier transform from P(k_perp, k_par) to Xi(r_perp, r_par).
        """
        dk_perp = k_perp_grid[1] - k_perp_grid[0]
        dk_par = k_par_grid[1] - k_par_grid[0]
        
        # Apply a smoothing window to P(k) to avoid ringing artifacts from the FFT
        # Made window application configurable
        P_k_perp_k_par_windowed = P_k_perp_k_par
        if self.fft_window_type == 'hanning':
            win_perp = hanning(len(k_perp_grid)) 
            win_par = hanning(len(k_par_grid))   
            win_2d = np.outer(win_perp, win_par)
            P_k_perp_k_par_windowed = P_k_perp_k_par * win_2d
        elif self.fft_window_type == 'none':
            pass # No window applied
        else:
            print(f"Warning: Unknown FFT window type '{self.fft_window_type}'. No window applied.")
        
        # The inverse transform requires the volume element (dk_perp * dk_par) / (2pi)^2
        scaling_factor = (dk_perp * dk_par) / (2 * np.pi)**2
        
        xi_r_perp_r_par = fftshift(fft2(ifftshift(P_k_perp_k_par_windowed))).real * scaling_factor

        r_perp_grid = fftshift(fftfreq(len(k_perp_grid), d=dk_perp)) * (2 * np.pi)
        r_par_grid = fftshift(fftfreq(len(k_par_grid), d=dk_par)) * (2 * np.pi)

        return xi_r_perp_r_par, r_perp_grid, r_par_grid

    def _reconstruct_2d_correlation(self, r_grid, xi_l_r_multipoles, r_perp_grid, r_par_grid):
        """
        Reconstructs xi(r_perp, r_par) from xi_l(r) multipoles.
        """
        XI_2D_reconstructed = np.zeros((len(r_perp_grid), len(r_par_grid)))

        R_PERP_mesh, R_PAR_mesh = np.meshgrid(r_perp_grid, r_par_grid, indexing='ij')

        R_MAG_mesh = np.sqrt(R_PERP_mesh**2 + R_PAR_mesh**2)
        MU_mesh = np.where(R_MAG_mesh != 0, R_PAR_mesh / R_MAG_mesh, 0.0)
        MU_mesh = np.clip(MU_mesh, -1.0, 1.0)

        interpolated_xi_l_r = {}
        for l in self.l_orders_to_use:
            if l in xi_l_r_multipoles and xi_l_r_multipoles[l] is not None:
                sorted_r_grid = np.sort(r_grid)
                sorted_xi_l_r = xi_l_r_multipoles[l][np.argsort(r_grid)]

                interpolated_xi_l_r[l] = np.interp(R_MAG_mesh, sorted_r_grid, sorted_xi_l_r, left=0.0, right=0.0)
            else:
                interpolated_xi_l_r[l] = np.zeros_like(R_MAG_mesh)

        for l in self.l_orders_to_use:
            if l in interpolated_xi_l_r:
                legendre_poly = legendre(l)
                L_l_mu = legendre_poly(MU_mesh)
                XI_2D_reconstructed += interpolated_xi_l_r[l] * L_l_mu

        return XI_2D_reconstructed

    # --- MODIFIED: Save all realizations to a single file and include grids ---
    def _save_correlation_data(self, all_realizations_data, filename_base):
        """Saves data for all realizations to a single NumPy .npz file."""
        os.makedirs(self.output_dir, exist_ok=True)
        filepath = os.path.join(self.output_dir, f"{filename_base}.npz")
        
        # Prepare data for saving
        save_data = {}
        # Save common grids first
        for key in ['r_perp_grid_fft', 'r_par_grid_fft', 'r_perp_grid', 'r_par_grid', 'k_grid', 'mu_grid','r_grid','P_l_k_true','P_kmu_true']:
            save_data[key] = all_realizations_data[key]

        # Save realization-specific data
        for i in range(self.num_realizations):
            save_data[f'real_{i}_xi_2d_direct'] = all_realizations_data['xi_2d_direct'][i]
            save_data[f'real_{i}_xi_2d_fht'] = all_realizations_data['xi_2d_fht'][i]
            # P_l_k_sim is a dictionary of arrays, so save it correctly
            save_data[f'real_{i}_P_l_k_sim'] = all_realizations_data['P_l_k_sim'][i]
            save_data[f'real_{i}_P_kmu_sim'] = all_realizations_data['P_kmu_sim'][i]

    
        np.savez(filepath, **save_data)
        print(f"Saved data for {self.num_realizations} realizations to: {filepath}")


    # --- MODIFIED: Load all realizations from a single file ---
    def _load_correlation_data(self, filename_base):
        """Loads data for all realizations from a single NumPy .npz file."""
        filepath = os.path.join(self.output_dir, f"{filename_base}.npz")

        if os.path.exists(filepath):
            data = np.load(filepath, allow_pickle=True)
            print(f"Loaded correlation data from: {filepath}")

            all_realizations_data = {
                'xi_2d_direct': {},
                'xi_2d_fht': {},
                'P_l_k_sim': {},
                'P_kmu_sim': {},
            }

            # Use the keys from the loaded file to find the number of realizations
            num_realizations = sum(1 for key in data.files if key.startswith('real_') and key.endswith('_xi_2d_direct'))
            
            for i in range(num_realizations):
                all_realizations_data['xi_2d_direct'][i] = data[f'real_{i}_xi_2d_direct']
                all_realizations_data['xi_2d_fht'][i] = data[f'real_{i}_xi_2d_fht']
                # P_l_k_sim is a dictionary of arrays, so load it correctly
                all_realizations_data['P_l_k_sim'][i] = data[f'real_{i}_P_l_k_sim'].item()
                all_realizations_data['P_kmu_sim'][i] = data[f'real_{i}_P_kmu_sim']

            # Extract common grids which are saved once
            all_realizations_data['r_perp_grid_fft'] = data['r_perp_grid_fft']
            all_realizations_data['r_par_grid_fft'] = data['r_par_grid_fft']
            all_realizations_data['r_perp_grid'] = data['r_perp_grid']
            all_realizations_data['r_par_grid'] = data['r_par_grid']
            all_realizations_data['k_grid'] = data['k_grid']
            all_realizations_data['mu_grid'] = data['mu_grid']
            all_realizations_data['r_grid'] = data['r_grid']

            all_realizations_data['P_l_k_true'] = data['P_l_k_true'].item()
            all_realizations_data['P_kmu_true'] = data['P_kmu_true']


            return all_realizations_data
        else:
            print(f"Error: File not found: {filepath}")
            return None

    # --- MODIFIED: run_simulation to save all realizations at once ---
    def run_simulation(self,save_file="correlation_spectra_2d"):
        """
        Runs the full simulation pipeline, generating power spectra, adding noise,
        and calculating 2D correlation functions for each realization.
        """
        print("Running simulation pipeline...")
        P_k_mu_original = self.generate_pk_mu_func(
            self.Pk_lin_func, self.pk_mu_model, self.K_mesh, self.MU_mesh, self.f, self.b, self.sigma_v, self.damping_type,
            noise_amplitude_k=0.0, noise_amplitude_mu=0.0, noise_scale_factor=0.0
        )
        P_l_k_true = self.calculate_power_spectrum_multipoles(
            self.k_grid, self.mu_grid, P_k_mu_original, **self.multipole_pars
        )

        
        true_P_k_mu_reconstructed_from_true_Plk = P_k_mu_original

        all_realizations_data = {
            'r_perp_grid_fft': None,
            'r_par_grid_fft': None,
            'r_perp_grid': self.r_perp_grid_2d,
            'r_par_grid': self.r_par_grid_2d,
            'k_grid': self.k_grid,
            'mu_grid': self.mu_grid,
            'r_grid': self.r_grid,
            'P_l_k_true': P_l_k_true,
            'P_kmu_true': P_k_mu_original,
            'xi_2d_direct': {},
            'xi_2d_fht': {},
            'P_l_k_sim': {},
            'P_kmu_sim': {},
        }

        
        first_xi_2d_direct = None
        first_simulated_P_k_mu = None
        
        for i in range(self.num_realizations):
            print(f"Generating realization {i+1}/{self.num_realizations}...")
            P_k_mu_noisy = self.generate_pk_mu_func(
                self.Pk_lin_func, self.pk_mu_model, self.K_mesh, self.MU_mesh, self.f , self.b, self.sigma_v, self.damping_type,
                noise_amplitude_k=self.noise_amplitude_k, noise_amplitude_mu=self.noise_amplitude_mu, noise_scale_factor=self.noise_scale_factor
            )

            P_l_k_sim = self.calculate_power_spectrum_multipoles(
                self.k_grid, self.mu_grid, P_k_mu_noisy, **self.multipole_pars
            )

            xi_l_r_direct = self._calculate_correlation_multipoles_direct(
                self.k_grid, P_l_k_sim, self.r_grid
            )

            P_k_perp_k_par, k_perp_grid_fft, k_par_grid_fft = self._jacobian_transform_pk_to_pk_per_par(
                P_k_mu_noisy, self.k_grid, self.mu_grid
            )
            xi_2d_fht, r_perp_grid_fft, r_par_grid_fft = self._inverse_fourier_transform_pk_per_par_to_xi_r_per_par(
                P_k_perp_k_par, k_perp_grid_fft, k_par_grid_fft
            )
            
            xi_2d_direct = self._reconstruct_2d_correlation(
                self.r_grid, xi_l_r_direct, self.r_perp_grid_2d, self.r_par_grid_2d
            )

            all_realizations_data['xi_2d_direct'][i] = xi_2d_direct
            all_realizations_data['xi_2d_fht'][i] = xi_2d_fht
            all_realizations_data['P_l_k_sim'][i] = P_l_k_sim
            all_realizations_data['P_kmu_sim'][i] = P_k_mu_noisy
            
            if i == 0:
                all_realizations_data['r_perp_grid_fft'] = r_perp_grid_fft
                all_realizations_data['r_par_grid_fft'] = r_par_grid_fft
                # first_xi_2d_direct = xi_2d_direct
                # first_simulated_P_k_mu = P_k_mu_noisy

        self._save_correlation_data(all_realizations_data, save_file)

        






####################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################





        
# ====================================================================================================
# --- NEW SIM_Corr_2D_Reconstructor Class ---
# ====================================================================================================

class SIM_Corr_2D_Reconstructor:
    """
    A class to reconstruct the 2D power spectrum P(k, mu) from the 2D
    correlation function xi(r_perp, r_par) using two different methods:
    1. A multipole-based inverse Hankel transform method.
    2. A direct 2D inverse Fourier transform method with a Jacobian transformation.
    """
    def __init__(self, output_dir, l_orders_to_use,calculate_power_spectrum_multipoles, integration_factor, r_grid, hankel_window_type='cosine', fft_window_type='hanning'):
        """
        Initializes the reconstructor with the output directory to load data
        and the Legendre multipole orders to use.

        Args:
            output_dir (str): The directory where the .npz files are saved.
            l_orders_to_use (list): The list of Legendre orders to use for multipoles.
            integration_factor (float): Factor to scale integration grid density and range.
            r_grid (np.ndarray): The r-grid used in the simulation pipeline.
            hankel_window_type (str): Type of window to apply for Hankel transform ('cosine' or 'none').
            fft_window_type (str): Type of window to apply for FFT ('hanning' or 'none').
        """
        self.output_dir = output_dir
        self.l_orders_to_use = l_orders_to_use
        self.compute_multipoles = calculate_power_spectrum_multipoles
        self.integration_factor = integration_factor
        self.r_grid = r_grid
        self.hankel_window_type = hankel_window_type
        self.fft_window_type = fft_window_type

    # --- MODIFIED: Load all realizations from a single file ---
    def _load_correlation_data(self, filename_base):
        """Loads data for all realizations from a single NumPy .npz file."""
        filepath = os.path.join(self.output_dir, f"{filename_base}.npz")
        
        if os.path.exists(filepath):
            data = np.load(filepath, allow_pickle=True)
            print(f"Loaded correlation data from: {filepath}")

            all_realizations_data = {
                'xi_2d_direct': {},
                'xi_2d_fht': {},
                'P_l_k_sim': {},
                'P_kmu_sim': {},
            }
            
            # Use the keys from the loaded file to find the number of realizations
            num_realizations = sum(1 for key in data.files if key.startswith('real_') and key.endswith('_xi_2d_direct'))
            
            for i in range(num_realizations):
                all_realizations_data['xi_2d_direct'][i] = data[f'real_{i}_xi_2d_direct']
                all_realizations_data['xi_2d_fht'][i] = data[f'real_{i}_xi_2d_fht']
                # P_l_k_sim is a dictionary of arrays, so load it correctly
                all_realizations_data['P_l_k_sim'][i] = data[f'real_{i}_P_l_k_sim'].item()
                all_realizations_data['P_kmu_sim'][i] = data[f'real_{i}_P_kmu_sim']

            # Extract common grids which are saved once
            all_realizations_data['r_perp_grid_fft'] = data['r_perp_grid_fft']
            all_realizations_data['r_par_grid_fft'] = data['r_par_grid_fft']
            all_realizations_data['r_perp_grid'] = data['r_perp_grid']
            all_realizations_data['r_par_grid'] = data['r_par_grid']
            all_realizations_data['k_grid'] = data['k_grid']
            all_realizations_data['mu_grid'] = data['mu_grid']
            all_realizations_data['r_grid'] = data['r_grid']


            all_realizations_data['P_l_k_true'] = data['P_l_k_true'].item()
            all_realizations_data['P_kmu_true'] = data['P_kmu_true']

            
            return all_realizations_data
        else:
            print(f"Error: File not found: {filepath}")
            return None


    def _deconstruct_correlation_multipoles(self, xi_2d, r_perp_grid, r_par_grid, r_output_grid, l_orders=[0, 2, 4]):
        """
        Deconstructs the 2D correlation function xi(r_perp, r_par) into its
        multipoles xi_l(r) using an integral over the Legendre polynomials.
        """
        xi_l_r = {l: np.zeros_like(r_output_grid, dtype=float) for l in l_orders}
        num_mu_points = 501
        mu_integration_grid = np.linspace(-1, 1, num_mu_points)

        xi_2d_interpolator = RegularGridInterpolator(
            (r_perp_grid, r_par_grid), xi_2d, method='linear', bounds_error=False, fill_value=0.0
        )
        
        for i, r_val in enumerate(r_output_grid):
            if r_val == 0:
                for l in l_orders:
                    if l == 0:
                        xi_l_r[l][i] = xi_2d_interpolator((0, 0))
                    else:
                        xi_l_r[l][i] = 0.0
                continue

            r_perp_vals = r_val * np.sqrt(1 - mu_integration_grid**2)
            r_par_vals = r_val * mu_integration_grid

            points_to_interpolate = np.array([r_perp_vals, r_par_vals]).T
            xi_at_r_mu = xi_2d_interpolator(points_to_interpolate)

            for l in l_orders:
                if l % 2 != 0:
                    continue
                legendre_poly = legendre(l)
                L_l_mu = legendre_poly(mu_integration_grid)
                integrand = xi_at_r_mu * L_l_mu
                xi_l_r[l][i] = (2 * l + 1) / 2 * np.trapz(integrand, x=mu_integration_grid)

        return r_output_grid, xi_l_r


    def _inverse_hankel_transform(self, r_grid, xi_l_r_multipoles, k_grid_output):
        """
        Performs an inverse Hankel transform on the correlation multipoles xi_l(r)
        to get the power spectrum multipoles P_l(k).
        """
        P_l_k_multipoles = {l: np.zeros_like(k_grid_output, dtype=float) for l in self.l_orders_to_use}

        r_min_int = r_grid.min() / 10.0
        r_max_int = r_grid.max() * 10.0
        nr_int = len(r_grid) * 5
        r_integration_grid = np.logspace(np.log10(r_min_int), np.log10(r_max_int), int(nr_int))

        window = np.ones_like(r_integration_grid, dtype=float)
        if self.hankel_window_type == 'cosine':
            taper_start_ratio = 0.8
            r_taper_start = r_integration_grid.max() * taper_start_ratio
            
            taper_region_mask = r_integration_grid > r_taper_start
            
            if np.any(taper_region_mask):
                r_in_taper = r_integration_grid[taper_region_mask]
                taper_length = r_integration_grid.max() - r_taper_start
                
                if taper_length > 1e-9: 
                    window[taper_region_mask] = 0.5 * (1 + np.cos(np.pi * (r_in_taper - r_taper_start) / taper_length))
                else:
                    window[taper_region_mask] = 0
        elif self.hankel_window_type == 'none':
            pass
        else:
            print(f"Warning: Unknown Hankel window type '{self.hankel_window_type}'. No window applied.")

        for l in self.l_orders_to_use:
            if l % 2 != 0:
                continue

            if l not in xi_l_r_multipoles:
                print(f"Warning: xi_l_r for l={l} not found. Skipping power spectrum calculation.")
                continue

            xi_l_r_interp = np.interp(r_integration_grid, r_grid, xi_l_r_multipoles[l], left=0, right=0)
            xi_l_r_interp *= window
            
            integrand_matrix = np.zeros((len(k_grid_output), len(r_integration_grid)))

            for i, k_val in enumerate(k_grid_output):
                if k_val == 0:
                    integrand_matrix[i, :] = 0.0
                else:
                    integrand_matrix[i, :] = r_integration_grid**2 * xi_l_r_interp * spherical_jn(l, k_val * r_integration_grid)
            
            P_l_k_multipoles[l] = 4 * np.pi * np.trapz(integrand_matrix, x=r_integration_grid, axis=1)
            
            if l == 2:
                P_l_k_multipoles[l] *= -1
            elif l == 4:
                pass

        return P_l_k_multipoles

    # --- REVERTED: _inverse_fourier_transform_xi_to_pk function ---
    def _inverse_fourier_transform_xi_to_pk(self, xi_r_perp_r_par, r_perp_grid, r_par_grid):
        """
        Performs a 2D inverse Fourier transform from xi(r_perp, r_par) to P(k_perp, k_par).
        """
        dr_perp = r_perp_grid[1] - r_perp_grid[0]
        dr_par = r_par_grid[1] - r_par_grid[0]
        
        scaling_factor = (dr_perp * dr_par)
        
        # Apply a smoothing window to xi(r) to avoid artifacts from the FFT
        # Made window application configurable
        xi_r_perp_r_par_windowed = xi_r_perp_r_par
        if self.fft_window_type == 'hanning':
            win_perp = hanning(len(r_perp_grid)) 
            win_par = hanning(len(r_par_grid))   
            win_2d = np.outer(win_perp, win_par)
            xi_r_perp_r_par_windowed = xi_r_perp_r_par * win_2d
        elif self.fft_window_type == 'none':
            pass # No window applied
        else:
            print(f"Warning: Unknown FFT window type '{self.fft_window_type}'. No window applied.")
        
        P_k_perp_k_par = fftshift(fft2(ifftshift(xi_r_perp_r_par_windowed))).real * scaling_factor

        k_perp_grid = fftshift(fftfreq(len(r_perp_grid), d=dr_perp)) * (2 * np.pi)
        k_par_grid = fftshift(fftfreq(len(r_par_grid), d=dr_par)) * (2 * np.pi)
        
        return P_k_perp_k_par, k_perp_grid, k_par_grid

    def _jacobian_transform_pk_per_par_to_pk_mu(self, P_k_perp_k_par, k_perp_grid, k_par_grid):
        """
        Performs a Jacobian transformation from P(k_perp, k_par) to P(k, mu).
        """
        k_grid = np.linspace(k_perp_grid.min(), k_perp_grid.max(), len(k_perp_grid))
        mu_grid = np.linspace(-1, 1, len(k_par_grid))
        K_mesh, MU_mesh = np.meshgrid(k_grid, mu_grid, indexing='ij')

        K_PERP_new = K_mesh * np.sqrt(1 - MU_mesh**2)
        K_PAR_new = K_mesh * MU_mesh

        interp_Pk_perp_k_par = RegularGridInterpolator((k_perp_grid, k_par_grid), P_k_perp_k_par, 
                                                       method='linear', bounds_error=False, fill_value=0.0)

        P_k_mu = interp_Pk_perp_k_par((K_PERP_new, K_PAR_new))
        return P_k_mu, k_grid, mu_grid

    # --- MODIFIED: reconstruct_with_multipoles to load from a single file ---
    def reconstruct_with_multipoles(self, filename_base, realization_idx=0):
        """
        Reconstructs P(k, mu) from saved xi(r_perp, r_par) data using the multipole method.
        """
        print(f"Reconstructing P(k,mu) for realization {realization_idx} using the multipole method...")
        all_data = self._load_correlation_data(filename_base)
        if all_data is None:
            return None, None, None, None

        # Extract data for the specific realization
        xi_2d = all_data['xi_2d_direct'][realization_idx]
        r_perp_grid = all_data['r_perp_grid']
        r_par_grid = all_data['r_par_grid']
        k_grid_sim = all_data['k_grid']

        # Step 1: Deconstruct xi_2d into xi_l(r) multipoles
        r_grid_for_xil, xi_l_r_multipoles = self._deconstruct_correlation_multipoles(
            xi_2d, r_perp_grid, r_par_grid, self.r_grid, l_orders=self.l_orders_to_use
        )

        # Step 2: Perform inverse Hankel transform to get P_l(k)
        P_l_k_multipoles = self._inverse_hankel_transform(r_grid_for_xil, xi_l_r_multipoles, k_grid_sim)
        
        return P_l_k_multipoles, k_grid_sim, None, None

    # --- MODIFIED: reconstruct_with_fft to load from a single file ---
    def reconstruct_with_fft(self, filename_base, realization_idx=0):
        """
        Reconstructs P(k, mu) from saved xi(r_perp, r_par) data using the
        inverse Fourier transform and Jacobian method.
        """
        print(f"Reconstructing P(k,mu) for realization {realization_idx} using the FFT method...")
        all_data = self._load_correlation_data(filename_base)
        if all_data is None:
            return None, None, None, None

        # Extract data for the specific realization
        xi_2d = all_data['xi_2d_fht'][realization_idx]
        r_perp_grid = all_data['r_perp_grid_fft']
        r_par_grid = all_data['r_par_grid_fft']
        k_grid_sim = all_data['k_grid']

        # Step 1: Perform inverse Fourier transform to get P(k_perp, k_par)
        P_k_perp_k_par, k_perp_grid, k_par_grid = self._inverse_fourier_transform_xi_to_pk(xi_2d, r_perp_grid, r_par_grid)

        # Step 2: Perform Jacobian transformation to get P(k, mu)
        P_k_mu_reconstructed, k_grid_recon_fft, mu_grid_recon_fft = self._jacobian_transform_pk_per_par_to_pk_mu(
            P_k_perp_k_par, k_perp_grid, k_par_grid
        )
        
        # Step 3: Deconstruct P(k,mu) into P_l(k) multipoles
        P_l_k_multipoles = self.compute_multipoles(k_grid_recon_fft, mu_grid_recon_fft, P_k_mu_reconstructed, ell_list=self.l_orders_to_use, method='simpson')

        return P_l_k_multipoles, k_grid_recon_fft, P_k_mu_reconstructed, mu_grid_recon_fft







####################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################




import numpy as np
import matplotlib.pyplot as plt

class CovarianceRegularizer:
    def __init__(self, method="eigclip", shrink_alpha=0.1, eigclip_tol=1e-8, regularize_eps=1e-6, verbose=True):
        self.method = method
        self.shrink_alpha = shrink_alpha
        self.eigclip_tol = eigclip_tol
        self.regularize_eps = regularize_eps
        self.verbose = verbose

    def regularize(self, cov):
        cov_reg = cov.copy()
        cov_reg += np.eye(cov.shape[0]) * self.regularize_eps
        return cov_reg

    def shrink(self, cov):
        diag = np.diag(np.diag(cov))
        return self.shrink_alpha * diag + (1 - self.shrink_alpha) * cov

    def eigclip(self, cov):
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals_clipped = np.clip(eigvals, self.eigclip_tol, None)
        return eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T

    def compute(self, mocks):
        """
        Compute sample covariance from mocks and apply chosen regularization.
        """
        cov = np.cov(mocks, rowvar=False, ddof=1)

        if self.verbose:
            eigvals = np.linalg.eigvalsh(cov)
            print(f"Covariance positive definite before regularization? {np.all(eigvals > 0)}")
            print(f"Min eigenvalue before: {eigvals.min():.3e}")

        if self.method == "shrink":
            cov_reg = self.shrink(cov)
            if self.verbose:
                print(f"Applied shrinkage with alpha={self.shrink_alpha}")
        elif self.method == "eigclip":
            cov_reg = self.eigclip(cov)
            if self.verbose:
                print(f"Applied eigenvalue clipping with tol={self.eigclip_tol}")
        elif self.method == "regularize":
            cov_reg = cov.copy()
            if self.verbose:
                print("Applied basic diagonal regularization only")
        else:
            raise ValueError(f"Unknown covariance regularization method: {self.method}")

        # final tiny diagonal regularization for numerical stability
        cov_reg += np.eye(cov_reg.shape[0]) * self.regularize_eps

        if self.verbose:
            eigvals_reg = np.linalg.eigvalsh(cov_reg)
            print(f"Covariance positive definite after regularization? {np.all(eigvals_reg > 0)}")
            print(f"Min eigenvalue after: {eigvals_reg.min():.3e}")

        return cov_reg


# class Stats:
#     @staticmethod
#     def analyze_reconstruction_statistics(input_filepath, output_filepath, l_orders,
#                                           regularizer_params=None):
#         """
#         Loads reconstructed multipole data, computes average spectra,
#         covariance matrices (per multipole and full vectorized), regularizes covariances,
#         and calculates inverse covariances and correlation matrices.
#         Saves all results to output_filepath (.npz).

#         regularizer_params: dict or None
#             Parameters for CovarianceRegularizer (e.g. method, verbose, etc.)
#         """
#         try:
#             data = np.load(input_filepath, allow_pickle=True)
#         except FileNotFoundError:
#             print(f"Error: File not found at {input_filepath}")
#             return

#         recon_plk_multipole_all = data['recon_plk_multipole'].item()
#         recon_plk_fft_all = data['recon_plk_fft'].item()
#         k_grid = data['k_grid']


#         # Helper to compute symmetric & asymmetric errors
#         def compute_errors(plk_data, avg_plk):
#             std_devs = np.sqrt(np.diag(np.cov(plk_data, rowvar=False))) if plk_data.shape[0] > 1 else np.zeros_like(avg_plk)
#             lower_percentile = np.percentile(plk_data, 16, axis=0)
#             upper_percentile = np.percentile(plk_data, 84, axis=0)
#             non_sym_lower = avg_plk - lower_percentile
#             non_sym_upper = upper_percentile - avg_plk
#             return std_devs, non_sym_lower, non_sym_upper


#         # --- Combine all mocks into full vectors for full covariance and regularization ---

#         def combine_mocks(recon_all):
#             """Concatenate multipoles per realization along last axis."""
#             if not all(l in recon_all and recon_all[l] is not None for l in l_orders):
#                 return None
#             n_real = recon_all[l_orders[0]].shape[0]
#             combined = np.hstack([recon_all[l] for l in l_orders])
#             # shape: (n_realizations, n_k * len(l_orders))
#             return combined



#         results = {
#             'k_grid': k_grid,
#             # per-ell multipole
#             'avg_plk_multipole': {}, 'cov_multipole': {}, 'cov_multipole_reg': {},
#             'inv_cov_multipole': {}, 'inv_cov_multipole_reg': {}, 'corr_multipole': {}, 'corr_multipole_reg': {},
#             'sym_err_multipole': {}, 'non_sym_err_lower_multipole': {}, 'non_sym_err_upper_multipole': {},
#             # per-ell fft
#             'avg_plk_fft': {}, 'cov_fft': {}, 'cov_fft_reg': {},
#             'inv_cov_fft': {}, 'inv_cov_fft_reg': {}, 'corr_fft': {}, 'corr_fft_reg': {},
#             'sym_err_fft': {}, 'non_sym_err_lower_fft': {}, 'non_sym_err_upper_fft': {},
#             # full vectorized
#             'avg_plk_multipole_full': None, 'cov_multipole_full': None, 'cov_multipole_full_reg': None,
#             'inv_cov_multipole_full': None, 'inv_cov_multipole_full_reg': None, 'corr_multipole_full': None,
#             'corr_multipole_full_reg': None,
#             'avg_plk_fft_full': None, 'cov_fft_full': None, 'cov_fft_full_reg': None,
#             'inv_cov_fft_full': None, 'inv_cov_fft_full_reg': None, 'corr_fft_full': None,
#             'corr_fft_full_reg': None
#         }

#         # Helper function to compute errors omitted for brevity...

#         # Instantiate regularizer once, with params or defaults
#         regularizer_params = regularizer_params or {}
#         cov_reg_obj = CovarianceRegularizer(**regularizer_params)

#         print("\nComputing statistics and regularized covariances for multipole-based reconstruction...")
#         for l in l_orders:
#             if l in recon_plk_multipole_all and recon_plk_multipole_all[l] is not None:
#                 plk_data = recon_plk_multipole_all[l]
#                 avg_plk = np.mean(plk_data, axis=0)
#                 results['avg_plk_multipole'][l] = avg_plk
#                 cov_matrix = np.cov(plk_data, rowvar=False)
#                 results['cov_multipole'][l] = cov_matrix

#                 # Regularize covariance per multipole
#                 cov_reg = cov_reg_obj.compute(plk_data)
#                 results['cov_multipole_reg'][l] = cov_reg

#                 # Inv covariances
#                 try:
#                     inv_cov = np.linalg.inv(cov_matrix)
#                 except np.linalg.LinAlgError:
#                     inv_cov = np.linalg.pinv(cov_matrix)
#                 results['inv_cov_multipole'][l] = inv_cov

#                 try:
#                     inv_cov_reg = np.linalg.inv(cov_reg)
#                 except np.linalg.LinAlgError:
#                     inv_cov_reg = np.linalg.pinv(cov_reg)
#                 results['inv_cov_multipole_reg'][l] = inv_cov_reg

#                 std_devs, non_sym_lower, non_sym_upper = compute_errors(plk_data, avg_plk)
#                 results['sym_err_multipole'][l] = std_devs
#                 results['non_sym_err_lower_multipole'][l] = non_sym_lower
#                 results['non_sym_err_upper_multipole'][l] = non_sym_upper

#                 corr = cov_matrix / np.outer(std_devs, std_devs)
#                 results['corr_multipole'][l] = corr
#                 corr_reg = cov_reg / np.outer(np.sqrt(np.diag(cov_reg)), np.sqrt(np.diag(cov_reg)))
#                 results['corr_multipole_reg'][l] = corr_reg

#         print("\nComputing statistics and regularized covariances for FFT-based reconstruction...")
#         for l in l_orders:
#             if l in recon_plk_fft_all and recon_plk_fft_all[l] is not None:
#                 plk_data = recon_plk_fft_all[l]
#                 avg_plk = np.mean(plk_data, axis=0)
#                 results['avg_plk_fft'][l] = avg_plk
#                 cov_matrix = np.cov(plk_data, rowvar=False)
#                 results['cov_fft'][l] = cov_matrix

#                 # Regularize covariance per multipole
#                 cov_reg = cov_reg_obj.compute(plk_data)
#                 results['cov_fft_reg'][l] = cov_reg

#                 try:
#                     inv_cov = np.linalg.inv(cov_matrix)
#                 except np.linalg.LinAlgError:
#                     inv_cov = np.linalg.pinv(cov_matrix)
#                 results['inv_cov_fft'][l] = inv_cov

#                 try:
#                     inv_cov_reg = np.linalg.inv(cov_reg)
#                 except np.linalg.LinAlgError:
#                     inv_cov_reg = np.linalg.pinv(cov_reg)
#                 results['inv_cov_fft_reg'][l] = inv_cov_reg

#                 std_devs, non_sym_lower, non_sym_upper = compute_errors(plk_data, avg_plk)
#                 results['sym_err_fft'][l] = std_devs
#                 results['non_sym_err_lower_fft'][l] = non_sym_lower
#                 results['non_sym_err_upper_fft'][l] = non_sym_upper

#                 corr = cov_matrix / np.outer(std_devs, std_devs)
#                 results['corr_fft'][l] = corr
#                 corr_reg = cov_reg / np.outer(np.sqrt(np.diag(cov_reg)), np.sqrt(np.diag(cov_reg)))
#                 results['corr_fft_reg'][l] = corr_reg





#         print("\nComputing full combined covariance matrices and regularized covariances...")

#         # Multipole full mocks combined
#         mocks_multipole = combine_mocks(recon_plk_multipole_all)
#         if mocks_multipole is not None:
#             avg_full = np.mean(mocks_multipole, axis=0)
#             results['avg_plk_multipole_full'] = avg_full
#             cov_full = np.cov(mocks_multipole, rowvar=False)
#             results['cov_multipole_full'] = cov_full

#             # Regularized covariance
#             regularizer_params = regularizer_params or {}
#             cov_reg_obj = CovarianceRegularizer(**regularizer_params)
#             cov_full_reg = cov_reg_obj.compute(mocks_multipole)
#             results['cov_multipole_full_reg'] = cov_full_reg

#             # Inverse covariances
#             try:
#                 inv_cov_full = np.linalg.inv(cov_full)
#             except np.linalg.LinAlgError:
#                 print("Warning: Full covariance matrix (multipole) is singular. Using pseudo-inverse.")
#                 inv_cov_full = np.linalg.pinv(cov_full)
#             results['inv_cov_multipole_full'] = inv_cov_full

#             try:
#                 inv_cov_full_reg = np.linalg.inv(cov_full_reg)
#             except np.linalg.LinAlgError:
#                 print("Warning: Full regularized covariance matrix (multipole) is singular. Using pseudo-inverse.")
#                 inv_cov_full_reg = np.linalg.pinv(cov_full_reg)
#             results['inv_cov_multipole_full_reg'] = inv_cov_full_reg

#             # Correlations
#             stds_full = np.sqrt(np.diag(cov_full))
#             corr_full = cov_full / np.outer(stds_full, stds_full)
#             results['corr_multipole_full'] = corr_full

#             stds_full_reg = np.sqrt(np.diag(cov_full_reg))
#             corr_full_reg = cov_full_reg / np.outer(stds_full_reg, stds_full_reg)
#             results['corr_multipole_full_reg'] = corr_full_reg

#         # FFT full mocks combined
#         mocks_fft = combine_mocks(recon_plk_fft_all)
#         if mocks_fft is not None:
#             avg_full = np.mean(mocks_fft, axis=0)
#             results['avg_plk_fft_full'] = avg_full
#             cov_full = np.cov(mocks_fft, rowvar=False)
#             results['cov_fft_full'] = cov_full

#             regularizer_params = regularizer_params or {}
#             cov_reg_obj = CovarianceRegularizer(**regularizer_params)
#             cov_full_reg = cov_reg_obj.compute(mocks_fft)
#             results['cov_fft_full_reg'] = cov_full_reg

#             try:
#                 inv_cov_full = np.linalg.inv(cov_full)
#             except np.linalg.LinAlgError:
#                 print("Warning: Full covariance matrix (fft) is singular. Using pseudo-inverse.")
#                 inv_cov_full = np.linalg.pinv(cov_full)
#             results['inv_cov_fft_full'] = inv_cov_full

#             try:
#                 inv_cov_full_reg = np.linalg.inv(cov_full_reg)
#             except np.linalg.LinAlgError:
#                 print("Warning: Full regularized covariance matrix (fft) is singular. Using pseudo-inverse.")
#                 inv_cov_full_reg = np.linalg.pinv(cov_full_reg)
#             results['inv_cov_fft_full_reg'] = inv_cov_full_reg

#             stds_full = np.sqrt(np.diag(cov_full))
#             corr_full = cov_full / np.outer(stds_full, stds_full)
#             results['corr_fft_full'] = corr_full

#             stds_full_reg = np.sqrt(np.diag(cov_full_reg))
#             corr_full_reg = cov_full_reg / np.outer(stds_full_reg, stds_full_reg)
#             results['corr_fft_full_reg'] = corr_full_reg

#         np.savez(output_filepath, **results)
#         print(f"Saved average spectra, errors, and matrices to: {output_filepath}")


    
#     @staticmethod
#     def plot_reconstruction_matrices(npz_filepath, l_orders, method='multipole',
#                                      cov_type='cov', log_cov=False, cmap='viridis'):
#         """
#         Plot covariance / inverse-covariance / correlation matrices.
#         cov_type: one of 'cov', 'cov_reg', 'cov_full', 'cov_full_reg'
#         method: 'multipole' or 'fft' (used to build the actual npz key names)
#         """
#         import numpy as np
#         import matplotlib.pyplot as plt
    
#         def prepare_matrix(mat, log_scale):
#             if mat is None:
#                 return None
#             if log_scale:
#                 with np.errstate(divide='ignore', invalid='ignore'):
#                     return np.sign(mat) * np.log10(np.abs(mat) + 1)
#             return mat
    
#         # load file
#         data = np.load(npz_filepath, allow_pickle=True)
#         # translate cov_type -> suffix
#         if cov_type == 'cov':
#             suffix = ''
#         elif cov_type == 'cov_reg':
#             suffix = '_reg'
#         elif cov_type == 'cov_full':
#             suffix = '_full'
#         elif cov_type == 'cov_full_reg':
#             suffix = '_full_reg'
#         else:
#             raise ValueError(f"Invalid cov_type: {cov_type}")
    
#         cov_key = f"cov_{method}{suffix}"
#         inv_cov_key = f"inv_cov_{method}{suffix}"
#         corr_key = f"corr_{method}{suffix}"
    
#         # ensure keys exist
#         for key in (cov_key, inv_cov_key, corr_key):
#             if key not in data:
#                 raise ValueError(f"Key '{key}' not found in {npz_filepath}. Available keys: {data.files}")
    
#         cov_obj = data[cov_key]
#         inv_cov_obj = data[inv_cov_key]
#         corr_obj = data[corr_key]
    
#         # helper to unpack object-arrays that contain a dict
#         def unpack_dict_if_object(obj):
#             if isinstance(obj, dict):
#                 return obj
#             if isinstance(obj, np.ndarray) and obj.dtype == object and obj.ndim == 0 and isinstance(obj.item(), dict):
#                 return obj.item()
#             return None
    
#         cov_dict = unpack_dict_if_object(cov_obj)
#         inv_cov_dict = unpack_dict_if_object(inv_cov_obj)
#         corr_dict = unpack_dict_if_object(corr_obj)
    
#         # If cov_dict is not None -> per-ell dict stored; otherwise expect full 2D array
#         if cov_dict is not None:
#             # ensure inv/corr are also dicts
#             if inv_cov_dict is None or corr_dict is None:
#                 raise TypeError("Covariance is stored as a dict per-ell but inv/corr are not dicts (format mismatch).")
    
#             # choose valid ells from requested l_orders
#             valid_ells = [l for l in l_orders if (l in cov_dict and cov_dict[l] is not None)]
#             if not valid_ells:
#                 print(f"No per-ℓ matrices found for requested l_orders={l_orders} in key {cov_key}.")
#                 return
    
#             ncols = len(valid_ells)
#             fig, axs = plt.subplots(3, ncols, figsize=(4*ncols, 12))
#             if ncols == 1:
#                 axs = axs.reshape(3, 1)
    
#             for j, ell in enumerate(valid_ells):
#                 cov_mat = cov_dict[ell]
#                 inv_mat = inv_cov_dict[ell]
#                 corr_mat = corr_dict[ell]
    
#                 cov_plot = prepare_matrix(cov_mat, log_cov)
#                 inv_plot = prepare_matrix(inv_mat, log_cov)
#                 corr_plot = prepare_matrix(corr_mat, False)  # correlation typically [-1,1], don't log scale
    
#                 # covariance
#                 if cov_plot is None:
#                     axs[0, j].axis('off')
#                     axs[0, j].set_title(f"ℓ={ell}\n(No cov)")
#                 else:
#                     vmax_cov = np.nanmax(np.abs(cov_plot)) if np.any(~np.isnan(cov_plot)) else 1.0
#                     im = axs[0, j].imshow(cov_plot, origin='lower', cmap=cmap, vmin=-vmax_cov, vmax=vmax_cov)
#                     axs[0, j].set_title(f"ℓ={ell} Covariance" + (" (log10)" if log_cov else ""))
#                     fig.colorbar(im, ax=axs[0, j], fraction=0.046, pad=0.04)
    
#                 # inverse covariance
#                 if inv_plot is None:
#                     axs[1, j].axis('off')
#                     axs[1, j].set_title(f"ℓ={ell}\n(No inv_cov)")
#                 else:
#                     vmax_inv = np.nanmax(np.abs(inv_plot)) if np.any(~np.isnan(inv_plot)) else 1.0
#                     im = axs[1, j].imshow(inv_plot, origin='lower', cmap=cmap, vmin=-vmax_inv, vmax=vmax_inv)
#                     axs[1, j].set_title(f"ℓ={ell} Inverse Cov" + (" (log10)" if log_cov else ""))
#                     fig.colorbar(im, ax=axs[1, j], fraction=0.046, pad=0.04)
    
#                 # correlation
#                 if corr_plot is None:
#                     axs[2, j].axis('off')
#                     axs[2, j].set_title(f"ℓ={ell}\n(No corr)")
#                 else:
#                     im = axs[2, j].imshow(corr_plot, origin='lower', cmap='coolwarm', vmin=-1, vmax=1)
#                     axs[2, j].set_title(f"ℓ={ell} Correlation")
#                     fig.colorbar(im, ax=axs[2, j], fraction=0.046, pad=0.04)
    
#             fig.suptitle(f"{method.capitalize()} Reconstruction – {cov_type}")
#             fig.tight_layout(rect=[0, 0, 1, 0.96])
#             plt.show()
#             return
    
#         # Otherwise expect full 2D arrays
#         if not (isinstance(cov_obj, np.ndarray) and cov_obj.ndim == 2):
#             raise TypeError(f"Unsupported format for '{cov_key}'. Expected per-ell dict or 2D ndarray.")
    
#         cov_full = cov_obj
#         inv_full = inv_cov_obj
#         corr_full = corr_obj
    
#         cov_plot = prepare_matrix(cov_full, log_cov)
#         inv_plot = prepare_matrix(inv_full, log_cov)
#         corr_plot = prepare_matrix(corr_full, False)
    
#         # plotting full matrices
#         vmax_cov = np.nanmax(np.abs(cov_plot)) if np.any(~np.isnan(cov_plot)) else 1.0
#         vmax_inv = np.nanmax(np.abs(inv_plot)) if np.any(~np.isnan(inv_plot)) else 1.0
    
#         fig, axes = plt.subplots(1, 3, figsize=(18, 6))
#         im0 = axes[0].imshow(cov_plot, origin='lower', cmap=cmap, vmin=-vmax_cov, vmax=vmax_cov)
#         axes[0].set_title(f"{method.capitalize()} – {cov_key}" + (" (log10)" if log_cov else ""))
#         fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    
#         im1 = axes[1].imshow(inv_plot, origin='lower', cmap=cmap, vmin=-vmax_inv, vmax=vmax_inv)
#         axes[1].set_title(f"{method.capitalize()} – {inv_cov_key}" + (" (log10)" if log_cov else ""))
#         fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
#         im2 = axes[2].imshow(corr_plot, origin='lower', cmap='coolwarm', vmin=-1, vmax=1)
#         axes[2].set_title(f"{method.capitalize()} – {corr_key}")
#         fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
#         plt.tight_layout()
#         plt.show()



class Stats:
    
    # @staticmethod
    def analyze_reconstruction_statistics(self,data_list, l_orders,k_idx,
                                          regularizer_params=None):
        """
        Loads reconstructed multipole data, computes average spectra,
        covariance matrices (per multipole and full vectorized), regularizes covariances,
        and calculates inverse covariances and correlation matrices.
        Saves all results to output_filepath (.npz).

        regularizer_params: dict or None
            Parameters for CovarianceRegularizer (e.g. method, verbose, etc.)
        """

        k_grid,recon_plk_multipole_all,recon_plk_fft_all = data_list
        k_grid = k_grid[k_idx]
        

        # Helper to compute symmetric & asymmetric errors
        def compute_errors(plk_data, avg_plk):
            std_devs = np.sqrt(np.diag(np.cov(plk_data, rowvar=False))) if plk_data.shape[0] > 1 else np.zeros_like(avg_plk)
            lower_percentile = np.percentile(plk_data, 16, axis=0)
            upper_percentile = np.percentile(plk_data, 84, axis=0)
            non_sym_lower = avg_plk - lower_percentile
            non_sym_upper = upper_percentile - avg_plk
            return std_devs, non_sym_lower, non_sym_upper


        # --- Combine all mocks into full vectors for full covariance and regularization ---

        def combine_mocks(recon_all,k_idx):
            """Concatenate multipoles per realization along last axis."""
            if not all(l in recon_all and recon_all[l] is not None for l in l_orders):
                return None
            n_real = recon_all[l_orders[0]].shape[0]
            combined = np.hstack([recon_all[l].T[k_idx].T for l in l_orders])
            # shape: (n_realizations, n_k * len(l_orders))
            return combined



        results = {
            'k_grid': k_grid,
            # per-ell multipole
            'avg_plk_multipole': {}, 'cov_multipole': {}, 'cov_multipole_reg': {},
            'inv_cov_multipole': {}, 'inv_cov_multipole_reg': {}, 'corr_multipole': {}, 'corr_multipole_reg': {},
            'sym_err_multipole': {}, 'non_sym_err_lower_multipole': {}, 'non_sym_err_upper_multipole': {},
            # per-ell fft
            'avg_plk_fft': {}, 'cov_fft': {}, 'cov_fft_reg': {},
            'inv_cov_fft': {}, 'inv_cov_fft_reg': {}, 'corr_fft': {}, 'corr_fft_reg': {},
            'sym_err_fft': {}, 'non_sym_err_lower_fft': {}, 'non_sym_err_upper_fft': {},
            # full vectorized
            'avg_plk_multipole_full': None, 'cov_multipole_full': None, 'cov_multipole_full_reg': None,
            'inv_cov_multipole_full': None, 'inv_cov_multipole_full_reg': None, 'corr_multipole_full': None,
            'corr_multipole_full_reg': None,
            'avg_plk_fft_full': None, 'cov_fft_full': None, 'cov_fft_full_reg': None,
            'inv_cov_fft_full': None, 'inv_cov_fft_full_reg': None, 'corr_fft_full': None,
            'corr_fft_full_reg': None
        }

        # Helper function to compute errors omitted for brevity...

        # Instantiate regularizer once, with params or defaults
        regularizer_params = regularizer_params or {}
        cov_reg_obj = CovarianceRegularizer(**regularizer_params)

        if len(recon_plk_multipole_all) != 0:
            print("\nComputing statistics and regularized covariances for multipole-based reconstruction...")
            for l in l_orders:
                if l in recon_plk_multipole_all and recon_plk_multipole_all[l] is not None:
                    plk_data = recon_plk_multipole_all[l].T[k_idx].T
                    avg_plk = np.mean(plk_data, axis=0)
                    results['avg_plk_multipole'][l] = avg_plk
                    cov_matrix = np.cov(plk_data, rowvar=False)
                    results['cov_multipole'][l] = cov_matrix
    
                    # Regularize covariance per multipole
                    cov_reg = cov_reg_obj.compute(plk_data)
                    results['cov_multipole_reg'][l] = cov_reg
    
                    # Inv covariances
                    try:
                        inv_cov = np.linalg.inv(cov_matrix)
                    except np.linalg.LinAlgError:
                        inv_cov = np.linalg.pinv(cov_matrix)
                    results['inv_cov_multipole'][l] = inv_cov
    
                    try:
                        inv_cov_reg = np.linalg.inv(cov_reg)
                    except np.linalg.LinAlgError:
                        inv_cov_reg = np.linalg.pinv(cov_reg)
                    results['inv_cov_multipole_reg'][l] = inv_cov_reg
    
                    std_devs, non_sym_lower, non_sym_upper = compute_errors(plk_data, avg_plk)
                    results['sym_err_multipole'][l] = std_devs
                    results['non_sym_err_lower_multipole'][l] = non_sym_lower
                    results['non_sym_err_upper_multipole'][l] = non_sym_upper
    
                    corr = cov_matrix / np.outer(std_devs, std_devs)
                    results['corr_multipole'][l] = corr
                    corr_reg = cov_reg / np.outer(np.sqrt(np.diag(cov_reg)), np.sqrt(np.diag(cov_reg)))
                    results['corr_multipole_reg'][l] = corr_reg



            
            print("\nComputing full combined covariance matrices and regularized covariances...")
            # Multipole full mocks combined
            mocks_multipole = combine_mocks(recon_plk_multipole_all,k_idx)
            if mocks_multipole is not None:
                avg_full = np.mean(mocks_multipole, axis=0)
                results['avg_plk_multipole_full'] = avg_full
                cov_full = np.cov(mocks_multipole, rowvar=False)
                results['cov_multipole_full'] = cov_full
    
                # Regularized covariance
                regularizer_params = regularizer_params or {}
                cov_reg_obj = CovarianceRegularizer(**regularizer_params)
                cov_full_reg = cov_reg_obj.compute(mocks_multipole)
                results['cov_multipole_full_reg'] = cov_full_reg
    
                # Inverse covariances
                try:
                    inv_cov_full = np.linalg.inv(cov_full)
                except np.linalg.LinAlgError:
                    print("Warning: Full covariance matrix (multipole) is singular. Using pseudo-inverse.")
                    inv_cov_full = np.linalg.pinv(cov_full)
                results['inv_cov_multipole_full'] = inv_cov_full
    
                try:
                    inv_cov_full_reg = np.linalg.inv(cov_full_reg)
                except np.linalg.LinAlgError:
                    print("Warning: Full regularized covariance matrix (multipole) is singular. Using pseudo-inverse.")
                    inv_cov_full_reg = np.linalg.pinv(cov_full_reg)
                results['inv_cov_multipole_full_reg'] = inv_cov_full_reg
    
                # Correlations
                stds_full = np.sqrt(np.diag(cov_full))
                corr_full = cov_full / np.outer(stds_full, stds_full)
                results['corr_multipole_full'] = corr_full
    
                stds_full_reg = np.sqrt(np.diag(cov_full_reg))
                corr_full_reg = cov_full_reg / np.outer(stds_full_reg, stds_full_reg)
                results['corr_multipole_full_reg'] = corr_full_reg




        #####################################################################################################################################

        
        if len(recon_plk_fft_all) != 0:
            print("\nComputing statistics and regularized covariances for FFT-based reconstruction...")
            for l in l_orders:
                if l in recon_plk_fft_all and recon_plk_fft_all[l] is not None:
                    plk_data = recon_plk_fft_all[l].T[k_idx].T
                    avg_plk = np.mean(plk_data, axis=0)
                    results['avg_plk_fft'][l] = avg_plk
                    cov_matrix = np.cov(plk_data, rowvar=False)
                    results['cov_fft'][l] = cov_matrix
    
                    # Regularize covariance per multipole
                    cov_reg = cov_reg_obj.compute(plk_data)
                    results['cov_fft_reg'][l] = cov_reg
    
                    try:
                        inv_cov = np.linalg.inv(cov_matrix)
                    except np.linalg.LinAlgError:
                        inv_cov = np.linalg.pinv(cov_matrix)
                    results['inv_cov_fft'][l] = inv_cov
    
                    try:
                        inv_cov_reg = np.linalg.inv(cov_reg)
                    except np.linalg.LinAlgError:
                        inv_cov_reg = np.linalg.pinv(cov_reg)
                    results['inv_cov_fft_reg'][l] = inv_cov_reg
    
                    std_devs, non_sym_lower, non_sym_upper = compute_errors(plk_data, avg_plk)
                    results['sym_err_fft'][l] = std_devs
                    results['non_sym_err_lower_fft'][l] = non_sym_lower
                    results['non_sym_err_upper_fft'][l] = non_sym_upper
    
                    corr = cov_matrix / np.outer(std_devs, std_devs)
                    results['corr_fft'][l] = corr
                    corr_reg = cov_reg / np.outer(np.sqrt(np.diag(cov_reg)), np.sqrt(np.diag(cov_reg)))
                    results['corr_fft_reg'][l] = corr_reg
                    

            # FFT full mocks combined
            mocks_fft = combine_mocks(recon_plk_fft_all,k_idx)
            if mocks_fft is not None:
                avg_full = np.mean(mocks_fft, axis=0)
                results['avg_plk_fft_full'] = avg_full
                cov_full = np.cov(mocks_fft, rowvar=False)
                results['cov_fft_full'] = cov_full
    
                regularizer_params = regularizer_params or {}
                cov_reg_obj = CovarianceRegularizer(**regularizer_params)
                cov_full_reg = cov_reg_obj.compute(mocks_fft)
                results['cov_fft_full_reg'] = cov_full_reg
    
                try:
                    inv_cov_full = np.linalg.inv(cov_full)
                except np.linalg.LinAlgError:
                    print("Warning: Full covariance matrix (fft) is singular. Using pseudo-inverse.")
                    inv_cov_full = np.linalg.pinv(cov_full)
                results['inv_cov_fft_full'] = inv_cov_full
    
                try:
                    inv_cov_full_reg = np.linalg.inv(cov_full_reg)
                except np.linalg.LinAlgError:
                    print("Warning: Full regularized covariance matrix (fft) is singular. Using pseudo-inverse.")
                    inv_cov_full_reg = np.linalg.pinv(cov_full_reg)
                results['inv_cov_fft_full_reg'] = inv_cov_full_reg
    
                stds_full = np.sqrt(np.diag(cov_full))
                corr_full = cov_full / np.outer(stds_full, stds_full)
                results['corr_fft_full'] = corr_full
    
                stds_full_reg = np.sqrt(np.diag(cov_full_reg))
                corr_full_reg = cov_full_reg / np.outer(stds_full_reg, stds_full_reg)
                results['corr_fft_full_reg'] = corr_full_reg

        return results


    # @staticmethod
    def Covariance_statistics(self,input_filepath, output_filepath, l_orders,k_lims=[],
                                          regularizer_params=None,reconstruction_methods = ['direct', 'fht']):

        try:
            data = np.load(input_filepath, allow_pickle=True)
        except FileNotFoundError:
            print(f"Error: File not found at {input_filepath}")
            return
    
        k_grid = data['k_grid']
        try:
            recon_plk_multipole_all = data['recon_plk_multipole'].item()
        except Exception:
            recon_plk_multipole_all = {}
        if 'direct' not in reconstruction_methods:
            recon_plk_multipole_all = {}

            
        try:
            recon_plk_fft_all = data['recon_plk_fft'].item()
        except Exception:
            recon_plk_fft_all = {}
        if 'fht' not in reconstruction_methods:
            recon_plk_fft_all = {}
        
                
        data_list = [k_grid,recon_plk_multipole_all,recon_plk_fft_all]
        
    
        k_idx = np.indices(k_grid.shape)[0] 
        results = self.analyze_reconstruction_statistics(data_list, l_orders,k_idx,
                                              regularizer_params=regularizer_params)
    
        if len(k_lims) == 0:
            cut_results = {}
        else:
            k_idx = np.where((k_grid > k_lims[0]) & (k_grid < k_lims[1]))[0]
            cut_results = self.analyze_reconstruction_statistics(data_list, l_orders,k_idx,
                                              regularizer_params=regularizer_params)
    
        total_results = {'Full':results,
                        'Cut':cut_results}
        
        np.savez(output_filepath, **total_results)
        print(f"Saved average spectra, errors, and matrices to: {output_filepath}")

    


    @staticmethod
    def plot_reconstruction_matrices(data, l_orders, method='multipole',
                                      cov_type='cov', log_cov=False, cmap='viridis',
                                      log_axis=False, match_ticks_to_kgrid=False):
        """
        Plot covariance / inverse-covariance / correlation matrices.
    
        Args:
            data: npz-like object containing covariance, inverse covariance, correlation matrices, and k_grid
            l_orders: list of ℓ values to plot (if per-ℓ dicts)
            method: 'multipole' or 'fft'
            cov_type: one of 'cov', 'cov_reg', 'cov_full', 'cov_full_reg'
            log_cov: whether to log-scale the covariance values
            cmap: colormap
            log_axis: whether to use log10 scale for k axes
            match_ticks_to_kgrid: if True, set ticks exactly at k_grid values (may be crowded)
        """
        import numpy as np
        import matplotlib.pyplot as plt
    
        def prepare_matrix(mat, log_scale):
            if mat is None:
                return None
            if log_scale:
                with np.errstate(divide='ignore', invalid='ignore'):
                    return np.sign(mat) * np.log10(np.abs(mat) + 1)
            return mat
    
        # extract k grid for axis labels
        k_grid = np.array(data['k_grid'])
        extent = [k_grid.min(), k_grid.max(), k_grid.min(), k_grid.max()]
    
        # translate cov_type -> suffix
        suffix_map = {
            'cov': '',
            'cov_reg': '_reg',
            'cov_full': '_full',
            'cov_full_reg': '_full_reg'
        }
        if cov_type not in suffix_map:
            raise ValueError(f"Invalid cov_type: {cov_type}")
        suffix = suffix_map[cov_type]
    
        cov_key = f"cov_{method}{suffix}"
        inv_cov_key = f"inv_cov_{method}{suffix}"
        corr_key = f"corr_{method}{suffix}"
    
        # ensure keys exist
        for key in (cov_key, inv_cov_key, corr_key):
            if key not in data:
                raise ValueError(f"Key '{key}' not found in data. Available keys: {data.files}")
    
        cov_obj = data[cov_key]
        inv_cov_obj = data[inv_cov_key]
        corr_obj = data[corr_key]
    
        # helper to unpack object-arrays that contain a dict
        def unpack_dict_if_object(obj):
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, np.ndarray) and obj.dtype == object and obj.ndim == 0 and isinstance(obj.item(), dict):
                return obj.item()
            return None
    
        cov_dict = unpack_dict_if_object(cov_obj)
        inv_cov_dict = unpack_dict_if_object(inv_cov_obj)
        corr_dict = unpack_dict_if_object(corr_obj)
    
        # function to set axis labels and ticks
        def format_axes(ax):
            ax.set_xlabel(r"$k$")
            ax.set_ylabel(r"$k$")
            if log_axis:
                ax.set_xscale("log")
                ax.set_yscale("log")
            if match_ticks_to_kgrid:
                ax.set_xticks(k_grid)
                ax.set_yticks(k_grid)
    
        # If cov_dict is not None -> per-ℓ dict stored
        if cov_dict is not None:
            if inv_cov_dict is None or corr_dict is None:
                raise TypeError("Covariance is stored as a dict per-ell but inv/corr are not dicts (format mismatch).")
    
            valid_ells = [l for l in l_orders if (l in cov_dict and cov_dict[l] is not None)]
            if not valid_ells:
                print(f"No per-ℓ matrices found for requested l_orders={l_orders} in key {cov_key}.")
                return
    
            ncols = len(valid_ells)
            fig, axs = plt.subplots(3, ncols, figsize=(4*ncols, 12))
            if ncols == 1:
                axs = axs.reshape(3, 1)
    
            for j, ell in enumerate(valid_ells):
                cov_mat = cov_dict[ell]
                inv_mat = inv_cov_dict[ell]
                corr_mat = corr_dict[ell]
    
                cov_plot = prepare_matrix(cov_mat, log_cov)
                inv_plot = prepare_matrix(inv_mat, log_cov)
                corr_plot = prepare_matrix(corr_mat, False)
    
                # covariance
                if cov_plot is not None:
                    vmax_cov = np.nanmax(np.abs(cov_plot)) if np.any(~np.isnan(cov_plot)) else 1.0
                    im = axs[0, j].imshow(cov_plot, origin='lower', cmap=cmap,
                                          vmin=-vmax_cov, vmax=vmax_cov,
                                          extent=extent, aspect='auto')
                    axs[0, j].set_title(f"ℓ={ell} Covariance" + (" (log10)" if log_cov else ""))
                    format_axes(axs[0, j])
                    fig.colorbar(im, ax=axs[0, j], fraction=0.046, pad=0.04)
                else:
                    axs[0, j].axis('off')
                    axs[0, j].set_title(f"ℓ={ell}\n(No cov)")
    
                # inverse covariance
                if inv_plot is not None:
                    vmax_inv = np.nanmax(np.abs(inv_plot)) if np.any(~np.isnan(inv_plot)) else 1.0
                    im = axs[1, j].imshow(inv_plot, origin='lower', cmap=cmap,
                                          vmin=-vmax_inv, vmax=vmax_inv,
                                          extent=extent, aspect='auto')
                    axs[1, j].set_title(f"ℓ={ell} Inverse Cov" + (" (log10)" if log_cov else ""))
                    format_axes(axs[1, j])
                    fig.colorbar(im, ax=axs[1, j], fraction=0.046, pad=0.04)
                else:
                    axs[1, j].axis('off')
                    axs[1, j].set_title(f"ℓ={ell}\n(No inv_cov)")
    
                # correlation
                if corr_plot is not None:
                    im = axs[2, j].imshow(corr_plot, origin='lower', cmap='coolwarm',
                                          vmin=-1, vmax=1,
                                          extent=extent, aspect='auto')
                    axs[2, j].set_title(f"ℓ={ell} Correlation")
                    format_axes(axs[2, j])
                    fig.colorbar(im, ax=axs[2, j], fraction=0.046, pad=0.04)
                else:
                    axs[2, j].axis('off')
                    axs[2, j].set_title(f"ℓ={ell}\n(No corr)")
    
            fig.suptitle(f"{method.capitalize()} Reconstruction – {cov_type}")
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
            return
    
        # Otherwise expect full 2D arrays
        if not (isinstance(cov_obj, np.ndarray) and cov_obj.ndim == 2):
            raise TypeError(f"Unsupported format for '{cov_key}'. Expected per-ell dict or 2D ndarray.")
    
        cov_full = cov_obj
        inv_full = inv_cov_obj
        corr_full = corr_obj
    
        cov_plot = prepare_matrix(cov_full, log_cov)
        inv_plot = prepare_matrix(inv_full, log_cov)
        corr_plot = prepare_matrix(corr_full, False)
    
        vmax_cov = np.nanmax(np.abs(cov_plot)) if np.any(~np.isnan(cov_plot)) else 1.0
        vmax_inv = np.nanmax(np.abs(inv_plot)) if np.any(~np.isnan(inv_plot)) else 1.0
    
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        im0 = axes[0].imshow(cov_plot, origin='lower', cmap=cmap,
                             vmin=-vmax_cov, vmax=vmax_cov,
                             extent=extent, aspect='auto')
        axes[0].set_title(f"{method.capitalize()} – {cov_key}" + (" (log10)" if log_cov else ""))
        format_axes(axes[0])
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    
        im1 = axes[1].imshow(inv_plot, origin='lower', cmap=cmap,
                             vmin=-vmax_inv, vmax=vmax_inv,
                             extent=extent, aspect='auto')
        axes[1].set_title(f"{method.capitalize()} – {inv_cov_key}" + (" (log10)" if log_cov else ""))
        format_axes(axes[1])
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    
        im2 = axes[2].imshow(corr_plot, origin='lower', cmap='coolwarm',
                             vmin=-1, vmax=1,
                             extent=extent, aspect='auto')
        axes[2].set_title(f"{method.capitalize()} – {corr_key}")
        format_axes(axes[2])
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    
        plt.tight_layout()
        plt.show()







####################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################
####################################################################################################################################################################################################################################






import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from numba import njit

class plot_2D:
    def __init__(self, k, mu, kpar_bins=100, kperp_bins=100):
        self.k = k
        self.mu = mu
        self.kpar_bins = kpar_bins
        self.kperp_bins = kperp_bins

        # Precompute the bin mapping and edges upon initialization
        self.bin_ids, self.kpar_centers, self.kperp_centers, self.nbins, \
            self.kpar_edges, self.kperp_edges = self.precompute_bin_mapping(k, mu, kpar_bins, kperp_bins)

    # ------------------ STEP 1: Precompute bin mapping ------------------
    @staticmethod
    @njit
    def _compute_bin_ids_numba(k_vals, mu_vals, kpar_edges, kperp_edges):
        npts = k_vals.size
        bin_ids = np.empty(npts, dtype=np.int64)
        nbins_kpar = len(kpar_edges) - 1
        nbins_kperp = len(kperp_edges) - 1
        for i in range(npts):
            kpar  = k_vals[i] * mu_vals[i]
            kperp = k_vals[i] * np.sqrt(1.0 - mu_vals[i]**2)
            ikpar = np.searchsorted(kpar_edges, kpar) - 1
            ikperp = np.searchsorted(kperp_edges, kperp) - 1
            if (ikpar < 0 or ikpar >= nbins_kpar or
                ikperp < 0 or ikperp >= nbins_kperp):
                bin_ids[i] = -1  # mark as invalid
            else:
                bin_ids[i] = ikpar * nbins_kperp + ikperp
        return bin_ids

    def precompute_bin_mapping(self, k, mu, kpar_bins=100, kperp_bins=100):
        K, MU = np.meshgrid(k, mu, indexing='ij')
        k_vals = K.ravel()
        mu_vals = MU.ravel()

        k_max = k.max()

        # kpar edges spanning from -k_max to +k_max
        kpar_edges = np.linspace(-k_max, k_max, kpar_bins + 1)
        # kperp edges from 0 to k_max
        kperp_edges = np.linspace(0, k_max, kperp_bins + 1)

        bin_ids = self._compute_bin_ids_numba(k_vals, mu_vals, kpar_edges, kperp_edges)
        nbins = kpar_bins * kperp_bins

        # Replace invalid IDs with dummy bin index
        bin_ids = np.where(bin_ids < 0, nbins, bin_ids)

        kpar_centers  = 0.5 * (kpar_edges[:-1] + kpar_edges[1:])
        kperp_centers = 0.5 * (kperp_edges[:-1] + kperp_edges[1:])

        return bin_ids, kpar_centers, kperp_centers, nbins, kpar_edges, kperp_edges

    @staticmethod
    def mirror_kperp(grid):
        """
        Given a grid shape (kpar_bins, kperp_bins) where kperp_bins cover k_perp >= 0,
        mirror along k_perp axis to cover negative k_perp.
        Returns a grid with shape (kpar_bins, 2*kperp_bins).
        """
        kpar_bins, kperp_bins = grid.shape
        full_grid = np.zeros((kpar_bins, 2 * kperp_bins), dtype=grid.dtype)
        full_grid[:, kperp_bins:] = grid
        full_grid[:, :kperp_bins] = grid[:, ::-1]
        return full_grid

    @staticmethod
    def safe_log10(arr, eps=1e-10):
        return np.sign(arr) * np.log10(np.abs(arr) + eps)

    @staticmethod
    def LOG_Pk_2D(P_true_grid, P_sim_grid, eps=1e-10,min_fact=0.9):

        mask = np.isnan(P_true_grid)
        nan_indices1 = np.where(mask)
        zero_idx1 = np.where(np.abs(P_true_grid) < eps*2)
        P_true_grid[nan_indices1] = 1/eps
        P_true_grid[zero_idx1] = 1/eps


        mask = np.isnan(P_sim_grid)
        nan_indices2 = np.where(mask)
        zero_idx2 = np.where(np.abs(P_sim_grid) < eps*2)
        P_sim_grid[nan_indices2] = 1/eps
        P_sim_grid[zero_idx2] = 1/eps

        #######################################
        vmin = np.array([np.abs(P_true_grid),np.abs(P_sim_grid)]).min() * min_fact

        P_true_grid[nan_indices1] = vmin
        P_true_grid[zero_idx1] = vmin
        P_true_log = np.log10(np.abs(P_true_grid))
        
        P_sim_grid[nan_indices2] = vmin
        P_sim_grid[zero_idx2] = vmin
        P_sim_log = np.log10(np.abs(P_sim_grid))

        res_log = P_sim_log - P_true_log
        frac_res_log = res_log / np.abs(P_true_log)

        return P_true_log, P_sim_log, res_log, frac_res_log
  
    def fast_remap_and_plot_no_mirroring(self, P_true_grid, P_sim_grid, bin_ids=None, 
                                         kpar_centers=None, kperp_centers=None, nbins=None,
                                         xlim=None, ylim=None, eps=1e-10, min_fact=0.9,
                                         cmap1='viridis', cmap2='magma'):
    
        # Use stored values if not provided
        if bin_ids is None:
            bin_ids = self.bin_ids
        if kpar_centers is None:
            kpar_centers = self.kpar_centers
        if kperp_centers is None:
            kperp_centers = self.kperp_centers
        if nbins is None:
            nbins = self.nbins
    
        kpar_bins = len(kpar_centers)
        kperp_bins = len(kperp_centers)
    
        # Compute default extents
        delta_kpar = kpar_centers[1] - kpar_centers[0]
        delta_kperp = kperp_centers[1] - kperp_centers[0]
    
        extent_full = [
            kpar_centers[0] - delta_kpar / 2,
            kpar_centers[-1] + delta_kpar / 2,
            - (kperp_centers[-1] + delta_kperp / 2),
            kperp_centers[-1] + delta_kperp / 2
        ]
    
        P_true_binned = np.zeros((kpar_bins, kperp_bins))
        P_sim_binned = np.zeros((kpar_bins, kperp_bins))
        counts = np.zeros(nbins + 1)  # +1 for invalid bin
    
        P_true_flat = P_true_grid.ravel()
        P_sim_flat = P_sim_grid.ravel()
    
        for i, b in enumerate(bin_ids):
            if b < nbins:
                ipar = b // kperp_bins
                iperp = b % kperp_bins
                P_true_binned[ipar, iperp] += P_true_flat[i]
                P_sim_binned[ipar, iperp] += P_sim_flat[i]
                counts[b] += 1
    
        nonzero = counts[:nbins] > 0
    
        P_true_binned_flat = P_true_binned.ravel()
        P_sim_binned_flat = P_sim_binned.ravel()
    
        P_true_binned_flat[nonzero] /= counts[:nbins][nonzero]
        P_sim_binned_flat[nonzero] /= counts[:nbins][nonzero]
    
        P_true_binned = P_true_binned_flat.reshape(P_true_binned.shape)
        P_sim_binned = P_sim_binned_flat.reshape(P_sim_binned.shape)
    
        # Replace zeros to avoid log issues
        # P_true_binned = np.where(P_true_binned <= 0, eps, P_true_binned)
        # P_sim_binned = np.where(P_sim_binned <= 0, eps, P_sim_binned)
    
        # Mirror to negative k_perp side
        P_true = self.mirror_kperp(P_true_binned)
        P_sim = self.mirror_kperp(P_sim_binned)
    
        P_true_log, P_sim_log, res_log, frac_res_log = self.LOG_Pk_2D(
            P_true, P_sim, eps,min_fact)
    
        vmin = np.array([P_true_log, P_sim_log]).min()
        vmax = np.array([P_true_log, P_sim_log]).max()

        vmax2 = np.abs(res_log).max()
        vmin2 = -1.0* vmax2
    
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    
        im0 = axes[0].imshow(P_true_log.T, origin='lower', extent=extent_full,
                             aspect='auto', cmap=cmap1, vmin=vmin, vmax=vmax)
        axes[0].set_title("True P(k∥, k⊥) [log10]")
        axes[0].set_xlabel(r"$k_\parallel$")
        axes[0].set_ylabel(r"$k_\perp$")
        if xlim is not None:
            axes[0].set_xlim(xlim)
        if ylim is not None:
            axes[0].set_ylim(ylim)
        fig.colorbar(im0, ax=axes[0])
    
        im1 = axes[1].imshow(P_sim_log.T, origin='lower', extent=extent_full,
                             aspect='auto', cmap=cmap1, vmin=vmin, vmax=vmax)
        axes[1].set_title("Simulated P(k∥, k⊥) [log10]")
        axes[1].set_xlabel(r"$k_\parallel$")
        if xlim is not None:
            axes[1].set_xlim(xlim)
        if ylim is not None:
            axes[1].set_ylim(ylim)
        fig.colorbar(im1, ax=axes[1])
    
        im2 = axes[2].imshow(res_log.T, origin='lower', extent=extent_full,
                             aspect='auto', cmap=cmap2, vmin=vmin2, vmax=vmax2)
        axes[2].set_title("Residual (True - Sim) [log10 sign]")
        axes[2].set_xlabel(r"$k_\parallel$")
        if xlim is not None:
            axes[2].set_xlim(xlim)
        if ylim is not None:
            axes[2].set_ylim(ylim)
        fig.colorbar(im2, ax=axes[2])
    
        plt.show()
    
        return P_true_log, P_sim_log, res_log, frac_res_log
    
    
    def plot_Pkmu_comparison(self, k_mesh, mu_mesh, true_pkmu, sim_pkmu, title_prefix="P(k,mu) Comparison",
                             cmap1='viridis', cmap2='RdBu_r', k_logscale=True, eps=1e-10, xlim=None):
    
        if k_mesh.ndim == 1 and mu_mesh.ndim == 1:
            k_mesh, mu_mesh = np.meshgrid(k_mesh, mu_mesh, indexing='ij')

        
        P_true_log, P_sim_log, res_log, frac_res_log = self.LOG_Pk_2D(true_pkmu, sim_pkmu, eps)
    
        k_vals = k_mesh[:, 0]
        mu_vals = mu_mesh[0, :]
    
        # Function to convert centers to edges
        def centers_to_edges(arr):
            edges = np.zeros(len(arr) + 1)
            edges[1:-1] = 0.5 * (arr[:-1] + arr[1:])
            edges[0] = arr[0] - (arr[1] - arr[0]) / 2
            edges[-1] = arr[-1] + (arr[-1] - arr[-2]) / 2
            return edges
    
        # Build edges for k and mirror for negative side
        k_edges = centers_to_edges(k_vals)
        k_edges_neg = -k_edges[::-1]
        k_full_edges = np.concatenate([k_edges_neg[:-1], k_edges])  # avoid duplicate zero edge
    
        # Build edges for mu
        mu_edges = centers_to_edges(mu_vals)
    
        # Mirror data along k axis
        P_true_log_full = np.vstack([P_true_log[::-1, :], P_true_log])
        P_sim_log_full = np.vstack([P_sim_log[::-1, :], P_sim_log])
        # Use frac_res_log instead of res_log here:
        res_log_full = np.vstack([res_log[::-1, :], res_log])
        frac_res_log_full = np.vstack([frac_res_log[::-1, :], frac_res_log])


        vmin = np.array([P_true_log, P_sim_log]).min()
        vmax = np.array([P_true_log, P_sim_log]).max()
        
        vmax2 = np.abs(res_log_full).max()
        vmin2 = -1.0* vmax2

        if xlim == None:
            xlim = [k_full_edges[0], k_full_edges[-1]]
    
        fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    
        # Plot true
        im1 = axes[0].pcolormesh(k_full_edges, mu_edges, P_true_log_full.T, shading='auto', cmap=cmap1, vmin=vmin, vmax=vmax)
        axes[0].set_title(f'{title_prefix}: True Model [log10]')
        axes[0].set_xlabel('$k$ [$h/\\mathrm{Mpc}$]')
        axes[0].set_ylabel('$\\mu$')
        if k_logscale:
            axes[0].set_xscale('linear')  # or 'symlog', see note below
            
        axes[0].set_xlim(xlim)
        axes[0].set_ylim(mu_edges[0], mu_edges[-1])
        plt.colorbar(im1, ax=axes[0])
    
        # Plot simulated
        im2 = axes[1].pcolormesh(k_full_edges, mu_edges, P_sim_log_full.T, shading='auto', cmap=cmap1, vmin=vmin, vmax=vmax)
        axes[1].set_title(f'{title_prefix}: Simulated Realization [log10]')
        axes[1].set_xlabel('$k$ [$h/\\mathrm{Mpc}$]')
        if k_logscale:
            axes[1].set_xscale('linear')
        axes[1].set_xlim(xlim)
        axes[1].set_ylim(mu_edges[0], mu_edges[-1])
        plt.colorbar(im2, ax=axes[1])
    
        # Plot fractional residual (instead of residual)
        # vmax = np.max(np.abs(frac_res_log_full))
        im3 = axes[2].pcolormesh(k_full_edges, mu_edges, res_log_full.T, shading='auto', cmap=cmap2, vmin=vmin2, vmax=vmax2) 
                                 #norm=Normalize(vmin=-vmax, vmax=vmax))
        axes[2].set_title(f'{title_prefix}: Residual (True - Sim) [log10 sign]')
        axes[2].set_xlabel('$k$ [$h/\\mathrm{Mpc}$]')
        if k_logscale:
            axes[2].set_xscale('linear')
        axes[2].set_xlim(xlim)
        axes[2].set_ylim(mu_edges[0], mu_edges[-1])
        plt.colorbar(im3, ax=axes[2])
    
        plt.tight_layout()
        plt.show()















import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg
from scipy.special import legendre
from numpy.polynomial.legendre import leggauss
from scipy.integrate import simpson
from scipy.interpolate import interp1d
import emcee
from getdist import MCSamples, plots
from matplotlib.lines import Line2D

try:
    import camb
except ImportError:
    camb = None
    print("CAMB not installed. CAMB power spectrum will not be available.")















#########################################################################################################################################################################################################
#########################################################################################################################################################################################################
#########################################################################################################################################################################################################






# -----------------------------------------------------------
# Log-likelihood base class
# -----------------------------------------------------------
class LogLikeMultipolesJointBase:
    def __init__(self, k_vals, mu_vals, data_vec, cov, ells,
                 matter_power_spectrum_fn, pkmu_model_fn, pk_multipoles_fn,
                 damping_type='Lorentz'):
        self.k = k_vals
        self.mu = mu_vals
        self.data_vec = data_vec
        self.cov_base = cov
        self.ells = ells
        self.dim = cov.shape[0]
        self.matter_power_spectrum_fn = matter_power_spectrum_fn
        self.pkmu_model_fn = pkmu_model_fn
        self.pk_multipoles_fn = pk_multipoles_fn
        self.damping_type = damping_type

    def model(self, b, f, sigma):
        K, MU = np.meshgrid(self.k, self.mu, indexing='ij')
        P_lin = self.matter_power_spectrum_fn(self.k)
        pkmu = self.pkmu_model_fn(P_lin, K, MU, f, b, sigma, damping_type=self.damping_type)
        p_ells = self.pk_multipoles_fn(self.k, self.mu, pkmu, self.ells)
        return np.concatenate([p_ells[ell] for ell in self.ells])

# -----------------------------------------------------------
# LogLike without jitter
# -----------------------------------------------------------
class LogLikeMultipolesJoint(LogLikeMultipolesJointBase):
    def __init__(self, k_vals, mu_vals, data_vec, cov, ells,
                 matter_power_spectrum_fn, pkmu_model_fn, pk_multipoles_fn,
                 damping_type='Lorentz'):
        super().__init__(k_vals, mu_vals, data_vec, cov, ells,
                         matter_power_spectrum_fn, pkmu_model_fn, pk_multipoles_fn, damping_type)
        self.L = scipy.linalg.cho_factor(cov, lower=True, check_finite=True)

    def log_prior(self, theta):
        b, f, sigma = theta
        if 0.5 < b < 3.0 and 0.0 < f < 2.0 and 0.0 < sigma < 20.0:
            return 0.0
        return -np.inf

    def log_likelihood(self, theta):
        b, f, sigma = theta
        model_vec = self.model(b, f, sigma)
        diff = self.data_vec - model_vec
        y = scipy.linalg.cho_solve(self.L, diff)
        chi2 = np.dot(diff, y)
        return -0.5 * chi2

    def log_posterior(self, theta):
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)

# -----------------------------------------------------------
# LogLike with jitter (extra variance)
# -----------------------------------------------------------
class LogLikeMultipolesJointWithJitter(LogLikeMultipolesJointBase):
    def __init__(self, k_vals, mu_vals, data_vec, cov, ells,
                 matter_power_spectrum_fn, pkmu_model_fn, pk_multipoles_fn,
                 damping_type='Lorentz'):
        super().__init__(k_vals, mu_vals, data_vec, cov, ells,
                         matter_power_spectrum_fn, pkmu_model_fn, pk_multipoles_fn, damping_type)
        self.cov_base = cov
        self.dim = cov.shape[0]

    def log_prior(self, theta):
        b, f, sigma, log_jitter = theta
        if 0.5 < b < 3.0 and 0.0 < f < 2.0 and 0.0 < sigma < 20.0 and -10 < log_jitter < 1:
            return 0.0
        return -np.inf

    def build_cov(self, log_jitter):
        sigma_add = np.exp(log_jitter)
        return self.cov_base + np.eye(self.dim) * sigma_add**2

    def log_likelihood(self, theta):
        b, f, sigma, log_jitter = theta
        model_vec = self.model(b, f, sigma)
        diff = self.data_vec - model_vec

        cov_mod = self.build_cov(log_jitter)
        try:
            L = scipy.linalg.cho_factor(cov_mod, lower=True, check_finite=True)
            y = scipy.linalg.cho_solve(L, diff)
            chi2 = np.dot(diff, y)
            logdet = 2 * np.sum(np.log(np.diag(L[0])))
        except np.linalg.LinAlgError:
            return -np.inf

        return -0.5 * (chi2 + logdet + self.dim * np.log(2 * np.pi))

    def log_posterior(self, theta):
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta)


















#########################################################################################################################################################################################################
#########################################################################################################################################################################################################
#########################################################################################################################################################################################################


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import emcee
from getdist import plots, MCSamples

class MCMC:
    def __init__(self, ndim, nwalkers, nsteps, loglike_obj,
                 true_params=None, par_names=None, par_labels=None,
                 initial_guess=None, spread=None, progress=True,
                 plot_corner=True, show_true_values=True,chain_labels=[], n=5):
        self.ndim = ndim
        self.nwalkers = nwalkers
        self.nsteps = nsteps
        self.loglike_obj = loglike_obj
        self.true_params = true_params
        self.par_names = par_names
        self.par_labels = par_labels
        self.initial_guess = initial_guess if initial_guess is not None else np.ones(ndim)
        self.spread = spread if spread is not None else 0.1 * np.ones(ndim)
        self.progress = progress
        self.plot_corner = plot_corner
        self.show_true_values = show_true_values
        self.n = n
        self.chain_labels = chain_labels

    def run(self):
        # Initialize walkers
        p0 = self.initial_guess + self.spread * np.random.randn(self.nwalkers, self.ndim)

        # Run sampler
        sampler = emcee.EnsembleSampler(self.nwalkers, self.ndim, self.loglike_obj.log_posterior)
        sampler.run_mcmc(p0, self.nsteps, progress=self.progress)

        self.sampler = sampler
        # Flat chain without discard/thinning by default
        self.chain = sampler.get_chain(discard=0, thin=1, flat=True)

        print(self.par_names, self.par_labels, self.true_params)

        if self.plot_corner:
            self.plot_getdist_corner()

        self.plot_walker_evolution()

        gdist_samples = MCSamples(samples=self.chain, names=self.par_names, labels=self.par_labels)
        stats = gdist_samples.getMargeStats()
        means = {name: stats.parWithName(name).mean for name in self.par_names}
        errors = {name: stats.parWithName(name).err for name in self.par_names}

        return sampler, means, errors

    # def plot_getdist_corner(self, discard=0, thin=1, num_plot_contours=2, par_lims=None,
    #                         chains_list=None, labels=None, colors=None):
    #     """
    #     Plot posterior corner plot using GetDist with support for multiple chains.

    #     Parameters
    #     ----------
    #     discard : int
    #         Number of initial steps to discard.
    #     thin : int
    #         Thinning factor.
    #     num_plot_contours : int
    #         Number of contour levels.
    #     par_lims : list or None
    #         Parameter limits to cut chains.
    #     chains_list : list of np.ndarray or None
    #         List of chains to plot. If None, plot only self.sampler chain.
    #     labels : list of str or None
    #         Labels for each chain in chains_list for the legend.
    #     colors : list of str or None
    #         Colors for each chain's contours.
    #     """

    #     # If no multiple chains provided, use current chain only
    #     if chains_list is None:
    #         chains_list = [self.sampler.get_chain(discard=discard, thin=thin, flat=True)]
    #         if par_lims is not None:
    #             chains_list[0] = self.Cut_params(chains_list[0], par_lims)
    #     else:
    #         # Process each chain for cuts and flatten
    #         processed_chains = []
    #         for chain in chains_list:
    #             if chain.ndim == 3:
    #                 chain_flat = chain[discard:, :, :].reshape(-1, chain.shape[2])
    #             elif chain.ndim == 2:
    #                 chain_flat = chain
    #             else:
    #                 raise ValueError("Each chain should be 2D or 3D array")
    #             if par_lims is not None:
    #                 chain_flat = self.Cut_params(chain_flat, par_lims)
    #             processed_chains.append(chain_flat)
    #         chains_list = processed_chains

    #     # Default colors if not provided
    #     if colors is None:
    #         colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    #     # Default labels if not provided
    #     if labels is None:
    #         labels = [f"Chain {i+1}" for i in range(len(chains_list))]

    #     gdist_samples_list = []
    #     means_list = []
    #     errors_list = []
    #     param_limits = {}

    #     # Use param limits based on first chain and true_params
    #     first_stats = MCSamples(samples=chains_list[0], names=self.par_names, labels=self.par_labels).getMargeStats()
    #     for name in self.par_names:
    #         par = first_stats.parWithName(name)
    #         std = par.err
    #         center = self.true_params.get(name, par.mean) if self.true_params else par.mean
    #         param_limits[name] = [center - self.n * std, center + self.n * std]

    #     for chain in chains_list:
    #         gdist_samples = MCSamples(samples=chain, names=self.par_names, labels=self.par_labels)
    #         gdist_samples_list.append(gdist_samples)
    #         stats = gdist_samples.getMargeStats()
    #         means = {name: stats.parWithName(name).mean for name in self.par_names}
    #         errors = {name: stats.parWithName(name).err for name in self.par_names}
    #         means_list.append(means)
    #         errors_list.append(errors)

    #     g = plots.get_subplot_plotter()
    #     g.settings.num_plot_contours = num_plot_contours
    #     g.settings.title_limit = 1
    #     g.settings.linewidth = 1.5
    #     g.settings.alpha_filled_add = 0.85

    #     truths_list = [self.true_params.get(name, None) for name in self.par_names] if self.show_true_values and self.true_params else None

    #     g.triangle_plot(gdist_samples_list,
    #                     filled=True,
    #                     contour_colors=colors[:len(gdist_samples_list)],
    #                     truths=truths_list,
    #                     truth_color='red',
    #                     truth_line_styles=['--'],
    #                     param_limits=param_limits)

    #     axes = g.subplots

    #     # Add mean ± 1σ bands and lines for each chain
    #     for i, name in enumerate(self.par_names):
    #         ax = axes[i, i]
    #         ymin, ymax = ax.get_ylim()
    #         for means, errors, color in zip(means_list, errors_list, colors):
    #             mean = means[name]
    #             std = errors[name]
    #             ax.fill_betweenx([ymin, ymax], mean - std, mean + std, color=color, alpha=0.15)
    #             ax.axvline(mean, color=color, linestyle='-')

    #         if self.show_true_values and self.true_params and name in self.true_params:
    #             true_val = self.true_params[name]
    #             ax.axvline(true_val, color='red', linestyle='--')
    #             ypos = ymax - 0.1 * (ymax - ymin)
    #             ax.text(true_val, ypos, f"True: {true_val:.3g}", color='red',
    #                     fontsize=10, ha='center', va='top',
    #                     bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    #     custom_lines = []
    #     if self.show_true_values and self.true_params:
    #         custom_lines.append(Line2D([0], [0], color='red', linestyle='--', label='True Value'))
    #     custom_lines += [
    #         Line2D([0], [0], color=color, linestyle='-', label=label)
    #         for color, label in zip(colors, labels)
    #     ]

    #     fig = plt.gcf()
    #     fig.subplots_adjust(top=0.85, right=0.8)
    #     fig.legend(handles=custom_lines, loc='upper center', bbox_to_anchor=(0.5, 0.96),
    #                ncol=len(custom_lines), fontsize=11, frameon=False)
    #     plt.suptitle("Posterior Distributions", fontsize=16)
    #     plt.show()

    #     # Print summary tables for each chain
    #     for i, gdist_samples in enumerate(gdist_samples_list):
    #         print(f"\n--- Posterior Summary for {labels[i]} (Mean ± 1σ) ---")
    #         print(gdist_samples.getTable().tableTex())




    def plot_getdist_corner(self, discard=0, thin=1, num_plot_contours=2, par_lims=None,
                            axis_lims=None, chains_list=None, chain_labels=[], colors=None,n_stdev=4):
        """
        Plot posterior corner plot using GetDist with support for multiple chains.
    
        Parameters
        ----------
        discard : int
            Number of initial steps to discard.
        thin : int
            Thinning factor.
        num_plot_contours : int
            Number of contour levels.
        par_lims : list or None
            Parameter limits to cut chains [(min, max), ...] before plotting.
        axis_lims : list or None
            Explicit axis limits for plotting [(min, max), ...] for each parameter.
            If None, defaults to mean ± 4σ for each parameter.
        chains_list : list of np.ndarray or None
            List of chains to plot. If None, plot only self.sampler chain.
        labels : list of str or None
            Labels for each chain in chains_list for the legend.
        colors : list of str or None
            Colors for each chain's contours.
        """
        # If no multiple chains provided, use current chain only
        if chains_list is None:
            chains_list = [self.sampler.get_chain(discard=discard, thin=thin, flat=True)]
            if par_lims is not None:
                chains_list[0] = self.Cut_params(chains_list[0], par_lims)
        else:
            processed_chains = []
            for chain in chains_list:
                if chain.ndim == 3:
                    chain_flat = chain[discard:, :, :].reshape(-1, chain.shape[2])
                elif chain.ndim == 2:
                    chain_flat = chain
                else:
                    raise ValueError("Each chain should be 2D or 3D array")
                if par_lims is not None:
                    chain_flat = self.Cut_params(chain_flat, par_lims)
                processed_chains.append(chain_flat)
            chains_list = processed_chains
    
        if colors is None:
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
        if len(chain_labels) == 0:
            if len(self.chain_labels) == 0:
                chain_labels = [f"Chain {i+1}" for i in range(len(chains_list))]
            else:
                chain_labels = self.chain_labels

                
        gdist_samples_list = []
        means_list = []
        errors_list = []
        param_limits = {}
    
        # Compute default axis limits (mean ± 4σ) if not provided
        first_stats = MCSamples(samples=chains_list[0], names=self.par_names, labels=self.par_labels).getMargeStats()
        # if axis_lims is None:
        #     axis_lims = []
        #     for name in self.par_names:
        #         par = first_stats.parWithName(name)
        #         mean = par.mean
        #         std = par.err
        #         axis_lims.append((mean - 3 * std, mean + 3 * std))


        # Compute default axis limits (mean ± n_stdev * σ) if not provided
        first_stats = MCSamples(samples=chains_list[0], names=self.par_names, labels=self.par_labels).getMargeStats()
        if axis_lims is None:
            axis_lims = []
            for i, name in enumerate(self.par_names):
                # Gather values from all chains for this parameter
                all_vals = np.concatenate([chain[:, i] for chain in chains_list])
                mean = np.mean(all_vals)
                std = np.std(all_vals)
                axis_lims.append((mean - n_stdev * std, mean + n_stdev * std))
                
    
        # Build param_limits dictionary for GetDist
        for idx, name in enumerate(self.par_names):
            param_limits[name] = axis_lims[idx]
    
        # Gather stats for each chain
        for chain in chains_list:
            gdist_samples = MCSamples(samples=chain, names=self.par_names, labels=self.par_labels)
            gdist_samples_list.append(gdist_samples)
            stats = gdist_samples.getMargeStats()
            means = {name: stats.parWithName(name).mean for name in self.par_names}
            errors = {name: stats.parWithName(name).err for name in self.par_names}
            means_list.append(means)
            errors_list.append(errors)
    
        g = plots.get_subplot_plotter()
        g.settings.num_plot_contours = num_plot_contours
        g.settings.title_limit = 1
        g.settings.linewidth = 1.5
        g.settings.alpha_filled_add = 0.85
    
        truths_list = [self.true_params.get(name, None) for name in self.par_names] if self.show_true_values and self.true_params else None


        ###########################
        g.triangle_plot(
        gdist_samples_list,
        filled=True,
        contour_colors=colors[:len(gdist_samples_list)],
        truths=truths_list,
        truth_color='red',
        truth_line_styles=['--'],
        param_limits=param_limits
        )
    
        axes = g.subplots
    
        # Apply axis limits manually to each subplot
        for i, lim in enumerate(axis_lims):
            axes[i, i].set_xlim(lim)
            for j in range(i):
                axes[i, j].set_xlim(axis_lims[j])
                axes[i, j].set_ylim(axis_lims[i])
    
        # === Add red crosses for true values in 2D plots ===
        if self.show_true_values and self.true_params:
            for i in range(len(self.par_names)):
                for j in range(i):
                    ax = axes[i, j]
                    if ax is None:
                        continue
                    name_x = self.par_names[j]
                    name_y = self.par_names[i]
                    if name_x in self.true_params and name_y in self.true_params:
                        true_x = self.true_params[name_x]
                        true_y = self.true_params[name_y]
                        ax.plot(true_x, true_y, marker='x', color='red',
                                markersize=8, mew=2)
    
        # === Mean ± 1σ lines and vertical true value lines in 1D ===
        for i, name in enumerate(self.par_names):
            ax = axes[i, i]
            ymin, ymax = ax.get_ylim()
            for means, errors, color in zip(means_list, errors_list, colors):
                mean = means[name]
                std = errors[name]
                ax.fill_betweenx([ymin, ymax], mean - std, mean + std,
                                 color=color, alpha=0.15)
                ax.axvline(mean, color=color, linestyle='-')
    
            # Vertical red dashed line for true value in 1D plot
            if self.show_true_values and self.true_params and name in self.true_params:
                true_val = self.true_params[name]
                ax.axvline(true_val, color='red', linestyle='--')




        # === Legend on top with True Value and chain labels ===
        custom_lines = []
    

        if self.show_true_values and self.true_params:
            # Format using parameter labels (mathtext) and wrap in $
            true_vals_str = ", ".join(
                f"${self.par_labels[i]}$={self.true_params[self.par_names[i]]:.3g}"
                for i in range(len(self.par_names))
                if self.par_names[i] in self.true_params
            )
            custom_lines.append(
                Line2D(
                    [0], [0],
                    color='red',
                    linestyle='--',
                    marker='x', markersize=8, mew=2, markerfacecolor='none',
                    label=f"True Value ({true_vals_str})"
                )
            )
        
            # Chain entries
            for color, label in zip(colors, chain_labels):
                custom_lines.append(
                    Line2D([0], [0], color=color, linestyle='-', label=label)
                )
        
            fig = plt.gcf()
            fig.subplots_adjust(top=0.85, right=0.8)
            fig.legend(
                handles=custom_lines,
                loc='upper center',
                bbox_to_anchor=(0.5, 0.96),
                ncol=len(custom_lines),
                fontsize=11,
                frameon=False
            )
            plt.suptitle("Posterior Distributions", fontsize=16)

    
        # Summary tables
        for i, gdist_samples in enumerate(gdist_samples_list):
            print(f"\n--- Posterior Summary for {chain_labels[i]} (Mean ± 1σ) ---")
            print(gdist_samples.getTable().tableTex())

    def plot_walker_evolution(self, discard=0, thin=1, par_lims=None):
        chain = self.sampler.get_chain(discard=discard, thin=thin)
        if par_lims is not None:
            chain = self.Cut_params(chain, par_lims)
        print('Chain:', chain.shape)
        fig, axes = plt.subplots(self.ndim, figsize=(10, 6), sharex=True)

        for i in range(self.ndim):
            for walker in chain[:, :, i].T:
                axes[i].plot(walker, alpha=0.3)
            if self.show_true_values and self.true_params and self.par_names[i] in self.true_params:
                val = self.true_params[self.par_names[i]]
                axes[i].axhline(val, color='red', ls='--', label=f"True: {val}")
                axes[i].legend()
            axes[i].set_ylabel(self.par_labels[i])
        axes[-1].set_xlabel("Step")
        plt.suptitle("Walker Evolution", fontsize=14)
        plt.tight_layout()
        plt.show()

    def Cut_params(self, chain, par_lims):
        C = []
        for i in range(chain.T.shape[0]):
            par = chain.T[i]
            lim = par_lims[i]
            flat = par
            cut_idx = np.where((flat > lim[0]) & (flat < lim[1]))
            f = flat[cut_idx]
            try:
                reshaped = f.reshape(par.shape[0], -1)
            except Exception:
                n = len(f) // par.shape[0]
                n_cut = len(f) - (par.shape[0] * n)
                cut_idx = np.random.choice(len(f), size=n_cut)
                fn = np.delete(f, cut_idx)
                reshaped = fn
            C.append(reshaped)
        try:
            chain = np.array(C).T
        except Exception:
            C_truncate = self.uniform_random_truncate_arrays(C)
            chain = np.array(C_truncate).T
        print(chain.shape)
        return chain

    def uniform_random_truncate_arrays(self, arrays, seed=None):
        if seed is not None:
            np.random.seed(seed)

        dims = [arr.ndim for arr in arrays]
        if not all(d == dims[0] for d in dims):
            raise ValueError("All arrays must have the same number of dimensions (all 1D or all 2D)")

        if dims[0] == 1:
            min_len = min(arr.shape[0] for arr in arrays)
            truncated = [arr[np.sort(np.random.choice(arr.shape[0], min_len, replace=False))] for arr in arrays]
            return truncated

        elif dims[0] == 2:
            min_rows = min(arr.shape[0] for arr in arrays)
            min_cols = min(arr.shape[1] for arr in arrays)
            truncated = [
                arr[
                    np.sort(np.random.choice(arr.shape[0], min_rows, replace=False)),
                    :][:,
                    np.sort(np.random.choice(arr.shape[1], min_cols, replace=False))
                ]
                for arr in arrays
            ]
            return truncated

        else:
            raise ValueError("Only 1D or 2D arrays are supported.")


        
