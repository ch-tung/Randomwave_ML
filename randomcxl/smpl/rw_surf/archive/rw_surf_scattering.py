"""Scattering from zero surfaces of a three-dimensional Gaussian random field.

For a real, homogeneous, isotropic Gaussian field ``psi`` with normalized
covariance ``g(r)``, the nodal-surface density is

``rho_S(r) = delta(psi(r)) * |grad psi(r)|``.

This module evaluates its two-point correlation for a general isotropic radial
wavenumber distribution and transforms the mean-subtracted correlation to the
non-forward scattering intensity.  The radial-spectrum and numerical Hankel
helpers are shared with :mod:`rw_line_scattering`; the conditioned-gradient
average and all density normalizations here are specific to a single nodal
surface (an ideal zero-thickness membrane).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Mapping

import numpy as np
from dataclasses import dataclass

from scipy.integrate import simpson
from scipy.special import j0, j1, jv
from scipy.stats import gamma as _scipy_gamma, norm as _scipy_norm, qmc as _scipy_qmc

try:  # Notebook use: smpl is the working directory.
    import rw_line_scattering as _line
except ImportError:  # Package-style use from the repository root, or standalone use.
    try:
        from . import rw_line_scattering as _line
    except ImportError:

        @dataclass
        class _LowQFitResult:
            I0: float
            I2: float
            I_asymptotic: np.ndarray
            I_stabilized: np.ndarray
            fit_mask: np.ndarray
            replaced_mask: np.ndarray
            q_fit_min: float
            q_fit_max: float
            q_replace_max: float
            relative_rmse: float
            q_resolution: float

        class _FallbackLineHelpers:
            """Standalone NumPy/SciPy fallbacks when rw_line_scattering is not present."""

            @staticmethod
            def make_radial_k_quadrature(
                num_nodes: int,
                distribution: str,
                *,
                k0: float = 1.0,
                sigma_k: float | None = None,
                k_min: float | None = None,
                k_max: float | None = None,
                distribution_params: Mapping[str, float] | None = None,
            ) -> tuple[np.ndarray, np.ndarray]:
                n = int(num_nodes)
                k0 = float(k0)
                params = dict(distribution_params or {})
                dist = str(distribution).lower()
                if sigma_k is None:
                    r_sig = float(params.get("r_sigma_k", 0.0))
                    sigma_k = r_sig * k0
                sigma_k = float(sigma_k)

                if dist in ("monochromatic", "delta") or sigma_k <= 0.0:
                    return np.array([k0], dtype=float), np.array([1.0], dtype=float)

                if dist in ("gamma_radial", "gamma"):
                    shape = (k0 / sigma_k) ** 2
                    scale = (sigma_k ** 2) / k0
                    lo = float(_scipy_gamma.ppf(1.0e-9, a=shape, scale=scale)) if k_min is None else float(k_min)
                    hi = float(_scipy_gamma.ppf(1.0 - 1.0e-9, a=shape, scale=scale)) if k_max is None else float(k_max)
                    lo = max(lo, 1.0e-12 * k0)
                    x, w = np.polynomial.legendre.leggauss(n)
                    nodes = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
                    weights = 0.5 * (hi - lo) * w * _scipy_gamma.pdf(nodes, a=shape, scale=scale)
                    weights = np.maximum(weights, 0.0)
                    weights /= np.sum(weights)
                    return nodes, weights

                if dist in ("gaussian", "normal", "gaussian_shell"):
                    lo = max(1.0e-12 * k0, k0 - 6.0 * sigma_k) if k_min is None else max(1.0e-12 * k0, float(k_min))
                    hi = (k0 + 6.0 * sigma_k) if k_max is None else float(k_max)
                    x, w = np.polynomial.legendre.leggauss(n)
                    nodes = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
                    weights = 0.5 * (hi - lo) * w * _scipy_norm.pdf(nodes, loc=k0, scale=sigma_k)
                    weights = np.maximum(weights, 0.0)
                    weights /= np.sum(weights)
                    return nodes, weights

                raise ValueError(f"Unsupported radial k distribution: {distribution!r}")

            @staticmethod
            def sample_k_vectors(
                count: int,
                distribution: str,
                rng: np.random.Generator,
                *,
                k0: float = 1.0,
                sigma_k: float | None = None,
                k_min: float | None = None,
                k_max: float | None = None,
                distribution_params: Mapping[str, float] | None = None,
                use_qmc: bool = False,
                qmc_seed: int = 12345,
            ) -> np.ndarray:
                count = int(count)
                k0 = float(k0)
                params = dict(distribution_params or {})
                dist = str(distribution).lower()
                if sigma_k is None:
                    sigma_k = float(params.get("r_sigma_k", 0.0)) * k0
                sigma_k = float(sigma_k)

                if use_qmc:
                    sobol = _scipy_qmc.Sobol(d=3, scramble=True, seed=int(qmc_seed))
                    u = np.clip(sobol.random(count), 1.0e-12, 1.0 - 1.0e-12)
                else:
                    u = np.clip(rng.random((count, 3)), 1.0e-12, 1.0 - 1.0e-12)

                if dist in ("monochromatic", "delta") or sigma_k <= 0.0:
                    k_mag = np.full(count, k0, dtype=float)
                elif dist in ("gamma_radial", "gamma"):
                    shape = (k0 / sigma_k) ** 2
                    scale = (sigma_k ** 2) / k0
                    k_mag = _scipy_gamma.ppf(u[:, 0], a=shape, scale=scale)
                elif dist in ("gaussian", "normal", "gaussian_shell"):
                    cdf_lo = _scipy_norm.cdf(0.0 if k_min is None else float(k_min), loc=k0, scale=sigma_k)
                    cdf_hi = 1.0 if k_max is None else _scipy_norm.cdf(float(k_max), loc=k0, scale=sigma_k)
                    k_mag = _scipy_norm.ppf(cdf_lo + u[:, 0] * (cdf_hi - cdf_lo), loc=k0, scale=sigma_k)
                else:
                    raise ValueError(f"Unsupported radial k distribution: {distribution!r}")

                cos_t = 2.0 * u[:, 1] - 1.0
                sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
                phi = 2.0 * np.pi * u[:, 2]
                return np.column_stack((
                    k_mag * sin_t * np.cos(phi),
                    k_mag * sin_t * np.sin(phi),
                    k_mag * cos_t,
                ))

            @staticmethod
            def k_radii_from_vectors(k_vectors: np.ndarray) -> np.ndarray:
                return np.linalg.norm(np.asarray(k_vectors, dtype=float), axis=-1)

            @staticmethod
            def radial_covariance_numeric(
                r: np.ndarray | float,
                k_radii: np.ndarray,
                *,
                k_weights: np.ndarray | None = None,
                chunk_size: int | None = None,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                r_arr = np.atleast_1d(np.asarray(r, dtype=float))
                k = np.asarray(k_radii, dtype=float)
                if k_weights is None:
                    w = np.full(k.size, 1.0 / k.size, dtype=float)
                else:
                    w = np.asarray(k_weights, dtype=float)
                    w = w / np.sum(w)

                if chunk_size is None:
                    chunk_size = max(1, min(r_arr.size, int(2_000_000 // max(1, k.size))))

                g = np.empty_like(r_arr)
                gp = np.empty_like(r_arr)
                gpp = np.empty_like(r_arr)
                wk = w * k
                wk2 = wk * k

                for start in range(0, r_arr.size, chunk_size):
                    end = min(r_arr.size, start + chunk_size)
                    rc = r_arr[start:end, None]
                    kr = rc * k[None, :]
                    small = kr < 1.0e-4
                    kr_safe = np.where(small, 1.0, kr)
                    sin_kr = np.sin(kr_safe)
                    cos_kr = np.cos(kr_safe)
                    kr2 = kr * kr
                    kr4 = kr2 * kr2

                    s0 = np.where(small, 1.0 - kr2 / 6.0 + kr4 / 120.0, sin_kr / kr_safe)
                    s1 = np.where(
                        small,
                        -kr / 3.0 + kr * kr2 / 30.0 - kr * kr4 / 840.0,
                        (kr_safe * cos_kr - sin_kr) / (kr_safe * kr_safe),
                    )
                    s2 = np.where(
                        small,
                        -1.0 / 3.0 + kr2 / 10.0 - kr4 / 168.0,
                        ((2.0 - kr_safe * kr_safe) * sin_kr - 2.0 * kr_safe * cos_kr) / (kr_safe ** 3),
                    )
                    g[start:end] = s0 @ w
                    gp[start:end] = s1 @ wk
                    gpp[start:end] = s2 @ wk2

                if np.ndim(r) == 0:
                    return float(g[0]), float(gp[0]), float(gpp[0])
                return g, gp, gpp

            @staticmethod
            def make_r_grid(
                r_min: float,
                r_max: float,
                nr: int,
                *,
                mode: str = "mixed",
                r_split: float | None = None,
                n_small: int | None = None,
            ) -> np.ndarray:
                r_min = float(r_min)
                r_max = float(r_max)
                nr = int(nr)
                if mode == "linear":
                    return np.linspace(r_min, r_max, nr)
                if mode == "log":
                    return np.geomspace(r_min, r_max, nr)
                if r_split is None:
                    r_split = min(r_max * 0.1, max(r_min * 10.0, 5.0))
                if n_small is None:
                    n_small = max(32, nr // 8)
                n_large = max(2, nr - int(n_small) + 1)
                r1 = np.geomspace(r_min, float(r_split), int(n_small), endpoint=False)
                r2 = np.linspace(float(r_split), r_max, n_large)
                return np.concatenate([r1, r2])

            @staticmethod
            def gradient_variance_from_k_radii(
                k_radii: np.ndarray,
                k_weights: np.ndarray | None = None,
            ) -> float:
                k = np.asarray(k_radii, dtype=float)
                if k_weights is None:
                    return float(np.mean(k * k) / 3.0)
                w = np.asarray(k_weights, dtype=float)
                w = w / np.sum(w)
                return float(np.dot(w, k * k) / 3.0)

            @staticmethod
            def standard_normal_matrix(
                n_samp: int,
                dim: int,
                *,
                sampling: str = "qmc",
                random_seed: int = 12345,
            ) -> np.ndarray:
                n_samp = int(n_samp)
                dim = int(dim)
                if sampling == "qmc":
                    sobol = _scipy_qmc.Sobol(d=dim, scramble=True, seed=int(random_seed))
                    u = np.clip(sobol.random(n_samp), 1.0e-12, 1.0 - 1.0e-12)
                    return _scipy_norm.ppf(u)
                rng = np.random.default_rng(int(random_seed))
                return rng.standard_normal((n_samp, dim))

            @staticmethod
            def covariance_factor(sigma: np.ndarray, jitter: float = 1.0e-12) -> np.ndarray:
                sym = 0.5 * (sigma + sigma.T)
                try:
                    return np.linalg.cholesky(sym + jitter * np.eye(sym.shape[0]))
                except np.linalg.LinAlgError:
                    vals, vecs = np.linalg.eigh(sym)
                    vals = np.maximum(vals, 0.0)
                    return vecs * np.sqrt(vals)[None, :]

            @staticmethod
            def tail_window(
                r_grid: np.ndarray,
                r_start: float,
                r_max: float | None = None,
            ) -> np.ndarray:
                r = np.asarray(r_grid, dtype=float)
                r_end = float(r[-1]) if r_max is None else float(r_max)
                r_start = float(r_start)
                w = np.ones_like(r)
                if r_end <= r_start:
                    return w
                mask = r >= r_start
                t = np.clip((r[mask] - r_start) / (r_end - r_start), 0.0, 1.0)
                w[mask] = 0.5 * (1.0 + np.cos(np.pi * t))
                return w

            @staticmethod
            def hankel_transform(
                r_grid: np.ndarray,
                c_r: np.ndarray,
                q_grid: np.ndarray,
            ) -> np.ndarray:
                r = np.asarray(r_grid, dtype=float)
                c = np.asarray(c_r, dtype=float)
                q = np.asarray(q_grid, dtype=float)
                qr = q[:, None] * r[None, :]
                sinc_qr = np.sinc(qr / np.pi)
                integrand = (r * r * c)[None, :] * sinc_qr
                return 4.0 * np.pi * simpson(integrand, x=r, axis=1)

            @staticmethod
            def stabilize_low_q_quadratic(
                q: np.ndarray,
                i_windowed: np.ndarray,
                *,
                r_grid: np.ndarray,
                r_taper_start: float,
                fit_bounds: tuple[float | None, float | None] | None = None,
                q_replace_max: float | None = None,
            ) -> _LowQFitResult:
                q = np.asarray(q, dtype=float)
                iq = np.asarray(i_windowed, dtype=float)
                q_res = float(np.pi / max(float(r_taper_start), np.finfo(float).tiny))
                if fit_bounds is None:
                    q_lo, q_hi = 2.0 * q_res, 6.0 * q_res
                else:
                    q_lo = 2.0 * q_res if fit_bounds[0] is None else float(fit_bounds[0])
                    q_hi = 6.0 * q_res if fit_bounds[1] is None else float(fit_bounds[1])
                fit_mask = (q >= q_lo) & (q <= q_hi)
                if np.count_nonzero(fit_mask) < 3:
                    fit_mask = np.zeros_like(q, dtype=bool)
                    fit_mask[: min(5, q.size)] = True
                design = np.column_stack((np.ones(np.count_nonzero(fit_mask)), q[fit_mask] ** 2))
                coeffs, *_ = np.linalg.lstsq(design, iq[fit_mask], rcond=None)
                i0, i2 = float(coeffs[0]), float(coeffs[1])
                i_asym = i0 + i2 * (q ** 2)
                q_rep = q_lo if q_replace_max is None else float(q_replace_max)
                replaced_mask = q <= q_rep
                i_stab = np.where(replaced_mask, i_asym, iq)
                denom = max(float(np.linalg.norm(iq[fit_mask])), np.finfo(float).tiny)
                rel_rmse = float(np.linalg.norm(iq[fit_mask] - i_asym[fit_mask]) / denom)
                return _LowQFitResult(
                    I0=i0,
                    I2=i2,
                    I_asymptotic=i_asym,
                    I_stabilized=i_stab,
                    fit_mask=fit_mask,
                    replaced_mask=replaced_mask,
                    q_fit_min=q_lo,
                    q_fit_max=q_hi,
                    q_replace_max=q_rep,
                    relative_rmse=rel_rmse,
                    q_resolution=q_res,
                )

        _line = _FallbackLineHelpers



DEFAULT_K0 = 1.0
DEFAULT_N_SAMP = 2**14
DEFAULT_RANDOM_SEED = 12345


# Shared radial-spectrum tools.  Keeping these wrappers in the surface module
# gives the companion notebook one self-contained public namespace while
# retaining exactly the same P(k) conventions as the line calculation.
def make_radial_k_quadrature(
    num_nodes: int,
    distribution: str,
    *,
    k0: float = DEFAULT_K0,
    sigma_k: float | None = None,
    k_min: float | None = None,
    k_max: float | None = None,
    distribution_params: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic radial-k nodes and normalized probability weights."""

    return _line.make_radial_k_quadrature(
        num_nodes,
        distribution,
        k0=k0,
        sigma_k=sigma_k,
        k_min=k_min,
        k_max=k_max,
        distribution_params=distribution_params,
    )


def sample_k_vectors(
    count: int,
    distribution: str,
    rng: np.random.Generator,
    *,
    k0: float = DEFAULT_K0,
    sigma_k: float | None = None,
    k_min: float | None = None,
    k_max: float | None = None,
    distribution_params: Mapping[str, float] | None = None,
    use_qmc: bool = False,
    qmc_seed: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Sample isotropic wavevectors for a single scalar random field."""

    return _line.sample_k_vectors(
        count,
        distribution,
        rng,
        k0=k0,
        sigma_k=sigma_k,
        k_min=k_min,
        k_max=k_max,
        distribution_params=distribution_params,
        use_qmc=use_qmc,
        qmc_seed=qmc_seed,
    )


def k_radii_from_vectors(k_vectors: np.ndarray) -> np.ndarray:
    """Return the positive magnitudes of an array of wavevectors."""

    return _line.k_radii_from_vectors(k_vectors)


def radial_covariance_numeric(
    r: np.ndarray | float,
    k_radii: np.ndarray,
    *,
    k_weights: np.ndarray | None = None,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``g(r)``, ``g'(r)``, and ``g''(r)`` from the sampled P(k)."""

    return _line.radial_covariance_numeric(
        r,
        k_radii,
        k_weights=k_weights,
        chunk_size=chunk_size,
    )


def make_r_grid(
    r_min: float,
    r_max: float,
    nr: int,
    *,
    mode: str = "mixed",
    r_split: float | None = None,
    n_small: int | None = None,
) -> np.ndarray:
    """Build the positive radial grid used by the correlation calculation."""

    return _line.make_r_grid(
        r_min,
        r_max,
        nr,
        mode=mode,
        r_split=r_split,
        n_small=n_small,
    )


def gradient_variance_from_k_radii(
    k_radii: np.ndarray,
    k_weights: np.ndarray | None = None,
) -> float:
    """Return ``a = <k^2>/3``, the variance of one gradient component."""

    return _line.gradient_variance_from_k_radii(k_radii, k_weights=k_weights)


def rho0_from_gradient_variance(a: float) -> float:
    """Return the mean nodal-surface area per volume, ``2*sqrt(a)/pi``."""

    a = float(a)
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("a must be finite and positive.")
    return 2.0 * np.sqrt(a) / np.pi


def rho0_from_k_radii(
    k_radii: np.ndarray,
    k_weights: np.ndarray | None = None,
) -> float:
    """Return ``rho_S,0 = (2/pi)*sqrt(<k^2>/3)``."""

    a = gradient_variance_from_k_radii(k_radii, k_weights=k_weights)
    return rho0_from_gradient_variance(a)


def _as_scalar(value: np.ndarray | float) -> float:
    return float(np.asarray(value, dtype=float))


def conditional_covariance_from_stats(
    r: float,
    a: float,
    g: float,
    gp: float,
    gpp: float,
) -> np.ndarray:
    """Return the 6x6 covariance of both gradients conditioned on two zeros.

    The separation axis is z, so x and y are the two transverse components.
    The component order is ``(u0_x,u0_y,u0_z,ur_x,ur_y,ur_z)``.
    """

    r = float(r)
    if r <= 0.0:
        raise ValueError("r must be positive; the two-zero covariance is singular at r=0.")
    a = float(a)
    g = float(g)
    gp = float(gp)
    gpp = float(gpp)
    denom = max(1.0 - g * g, np.finfo(float).tiny)
    b = -gp / r
    a_z = a - gp * gp / denom
    c_z = -gpp - g * gp * gp / denom
    return np.array(
        [
            [a, 0.0, 0.0, b, 0.0, 0.0],
            [0.0, a, 0.0, 0.0, b, 0.0],
            [0.0, 0.0, a_z, 0.0, 0.0, c_z],
            [b, 0.0, 0.0, a, 0.0, 0.0],
            [0.0, b, 0.0, 0.0, a, 0.0],
            [0.0, 0.0, c_z, 0.0, 0.0, a_z],
        ],
        dtype=float,
    )


def conditional_covariance_from_radial_spectrum(
    r: float,
    k_radii: np.ndarray,
    k_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Return the conditioned two-gradient covariance for a general P(k)."""

    a = gradient_variance_from_k_radii(k_radii, k_weights=k_weights)
    g, gp, gpp = radial_covariance_numeric(r, k_radii, k_weights=k_weights)
    return conditional_covariance_from_stats(
        r,
        a,
        _as_scalar(g),
        _as_scalar(gp),
        _as_scalar(gpp),
    )


def conditional_covariance(r: float, k0: float = DEFAULT_K0) -> np.ndarray:
    """Return the conditioned covariance for ``P(k)=delta(k-k0)``."""

    return conditional_covariance_from_radial_spectrum(r, np.array([float(k0)]))


def standard_normal_samples(
    n_samp: int,
    *,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Generate reusable six-dimensional standard-normal samples."""

    sampling = "qmc" if use_qmc else "random"
    return _line.standard_normal_matrix(
        int(n_samp),
        6,
        sampling=sampling,
        random_seed=int(random_seed),
    )


def sample_MS_from_covariance(
    sigma: np.ndarray,
    z: np.ndarray,
    *,
    jitter_scale: float = 1.0e-12,
) -> float:
    """Estimate ``E[|u0| |ur|]`` for one conditioned covariance matrix."""

    sigma = np.asarray(sigma, dtype=float)
    z = np.asarray(z, dtype=float)
    if sigma.shape != (6, 6):
        raise ValueError("sigma must have shape (6, 6).")
    if z.ndim != 2 or z.shape[1] != 6:
        raise ValueError("z must have shape (n_samp, 6).")
    scale = max(float(np.max(np.diag(sigma))), np.finfo(float).tiny)
    factor = _line.covariance_factor(sigma, float(jitter_scale) * scale)
    samples = z @ factor.T
    values = np.linalg.norm(samples[:, :3], axis=1) * np.linalg.norm(samples[:, 3:], axis=1)
    return float(np.mean(values))


def sample_MS_for_r_general(
    r: float,
    k_radii: np.ndarray,
    z: np.ndarray,
    *,
    k_weights: np.ndarray | None = None,
    jitter_scale: float = 1.0e-12,
) -> float:
    """Estimate the conditional surface-Jacobian average at one separation."""

    sigma = conditional_covariance_from_radial_spectrum(r, k_radii, k_weights=k_weights)
    return sample_MS_from_covariance(sigma, z, jitter_scale=jitter_scale)


def compute_CS_general(
    r_grid: np.ndarray,
    k_radii: np.ndarray,
    n_samp: int = DEFAULT_N_SAMP,
    *,
    k_weights: np.ndarray | None = None,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    progress: bool = True,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``M_S(r)`` and the full surface-density correlation ``C_S(r)``.

    Common normal samples are reused at every r value, substantially reducing
    artificial point-to-point Monte Carlo noise in the subsequent transform.
    """

    r = np.asarray(r_grid, dtype=float)
    if r.ndim != 1 or r.size == 0 or np.any(r <= 0.0):
        raise ValueError("r_grid must be a nonempty, positive one-dimensional array.")
    n_jobs = max(1, int(n_jobs))
    z = standard_normal_samples(n_samp, use_qmc=use_qmc, random_seed=random_seed)
    a = gradient_variance_from_k_radii(k_radii, k_weights=k_weights)
    g, gp, gpp = radial_covariance_numeric(r, k_radii, k_weights=k_weights)
    m_s = np.empty_like(r)
    report_every = max(1, r.size // 20)
    start_time = time.perf_counter()

    def compute_one(index: int) -> float:
        sigma = conditional_covariance_from_stats(
            r[index], a, g[index], gp[index], gpp[index]
        )
        return sample_MS_from_covariance(sigma, z)

    if n_jobs == 1:
        iterator = ((index, compute_one(index)) for index in range(r.size))
    else:
        executor = ThreadPoolExecutor(max_workers=n_jobs)
        iterator = enumerate(executor.map(compute_one, range(r.size)))
    try:
        for index, value in iterator:
            m_s[index] = value
            if progress and ((index + 1) % report_every == 0 or index + 1 == r.size):
                elapsed = time.perf_counter() - start_time
                print(f"M_S: {index + 1}/{r.size} r values ({elapsed:.1f}s)")
    finally:
        if n_jobs != 1:
            executor.shutdown(wait=True)

    p_zeros = 1.0 / (
        2.0 * np.pi * np.sqrt(np.maximum(1.0 - g * g, np.finfo(float).tiny))
    )
    return m_s, p_zeros * m_s


def compute_CS(
    r_grid: np.ndarray,
    k0: float = DEFAULT_K0,
    n_samp: int = DEFAULT_N_SAMP,
    **kwargs: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Monochromatic convenience wrapper around :func:`compute_CS_general`."""

    return compute_CS_general(r_grid, np.array([float(k0)]), n_samp, **kwargs)


def coherent_CS_general(
    c_s: np.ndarray,
    k_radii: np.ndarray,
    k_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Subtract the ``rho_S,0**2`` background plateau."""

    rho0 = rho0_from_k_radii(k_radii, k_weights=k_weights)
    return np.asarray(c_s, dtype=float) - rho0**2


def coherent_CS(c_s: np.ndarray, k0: float = DEFAULT_K0) -> np.ndarray:
    """Subtract the monochromatic surface-density background plateau."""

    return coherent_CS_general(c_s, np.array([float(k0)]))


def tail_window(
    r_grid: np.ndarray,
    r_start: float,
    r_max: float | None = None,
) -> np.ndarray:
    """Return the half-cosine real-space tail window."""

    return _line.tail_window(r_grid, r_start, r_max)


def hankel_transform(
    r_grid: np.ndarray,
    c_r: np.ndarray,
    q_grid: np.ndarray,
) -> np.ndarray:
    """Compute ``4*pi*integral r^2 c(r) sinc(Qr) dr``."""

    return _line.hankel_transform(r_grid, c_r, q_grid)


def compute_IQ(r_grid: np.ndarray, c_s_coherent: np.ndarray, q_grid: np.ndarray) -> np.ndarray:
    """Transform a mean-subtracted surface-density correlation."""

    return hankel_transform(r_grid, c_s_coherent, q_grid)


def surface_low_q_moments_from_CS(
    r_grid: np.ndarray,
    c_s: np.ndarray,
    rho0: float,
    *,
    window: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Return finite-window ``I0`` and ``I2`` from ``C_S-rho0**2``."""

    r = np.asarray(r_grid, dtype=float)
    c = np.asarray(c_s, dtype=float)
    if r.shape != c.shape or r.ndim != 1 or r.size < 2 or np.any(r <= 0.0):
        raise ValueError("r_grid and c_s must be matching positive one-dimensional arrays.")
    coherent = c - float(rho0) ** 2
    if window is None:
        w = np.ones_like(r)
    else:
        w = np.asarray(window, dtype=float)
        if w.shape != r.shape:
            raise ValueError("window must have the same shape as r_grid.")
    moment2 = float(simpson(r**2 * coherent * w, x=r))
    moment4 = float(simpson(r**4 * coherent * w, x=r))
    return {
        "I0": 4.0 * np.pi * moment2,
        "I2": -(2.0 * np.pi / 3.0) * moment4,
        "moment2": moment2,
        "moment4": moment4,
        "coherent": coherent,
        "window": w,
    }
def compute_coherent_transform_diagnostics(
    r_grid: np.ndarray,
    c_s: np.ndarray,
    q_grid: np.ndarray,
    rho0: float,
    *,
    r_taper_start: float | None = None,
    use_asymptotic: bool = False,
    lowq_fit_bounds: tuple[float | None, float | None] | None = None,
    lowq_replace_max: float | None = None,
) -> dict[str, np.ndarray | float | bool]:
    """Window and transform ``C_S-rho0**2``, with optional low-Q stitching."""

    r = np.asarray(r_grid, dtype=float)
    c = np.asarray(c_s, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    if r.shape != c.shape or r.ndim != 1 or np.any(r <= 0.0):
        raise ValueError("r_grid and c_s must be matching positive one-dimensional arrays.")
    if q.ndim != 1 or q.size == 0 or np.any(q <= 0.0):
        raise ValueError("q_grid must be a nonempty positive one-dimensional array.")
    r_max = float(r[-1])
    if r_taper_start is None:
        r_taper_start = 0.75 * r_max
    rho0 = float(rho0)
    coherent = c - rho0**2
    window = tail_window(r, float(r_taper_start), r_max)
    transform_correlation = coherent * window
    i_raw = hankel_transform(r, coherent, q)
    i_windowed = hankel_transform(r, transform_correlation, q)
    fit = _line.stabilize_low_q_quadratic(
        q,
        i_windowed,
        r_grid=r,
        r_taper_start=float(r_taper_start),
        fit_bounds=lowq_fit_bounds,
        q_replace_max=lowq_replace_max,
    )
    i_output = fit.I_stabilized if use_asymptotic else i_windowed
    plateau = np.full_like(c, rho0**2)
    return {
        "CS": c,
        "CS_coherent": coherent,
        "CS_transform_raw": coherent,
        "CS_transform": transform_correlation,
        "w_tail": window,
        "I_coherent_raw": i_raw,
        "I_coherent_windowed": i_output,
        "I_coherent_windowed_original": i_windowed,
        "I_lowQ_asymptotic": fit.I_asymptotic,
        "I_lowQ_stabilized": fit.I_stabilized,
        "lowQ_replaced_mask": fit.replaced_mask,
        "lowQ_fit_mask": fit.fit_mask,
        "lowQ_I0": fit.I0,
        "lowQ_I2": fit.I2,
        "lowQ_fit_min": fit.q_fit_min,
        "lowQ_fit_max": fit.q_fit_max,
        "lowQ_replace_max": fit.q_replace_max,
        "lowQ_relative_rmse": fit.relative_rmse,
        "lowQ_q_resolution": fit.q_resolution,
        "use_asymptotic": bool(use_asymptotic),
        "I_full_windowed": hankel_transform(r, c * window, q),
        "I_plateau_windowed": hankel_transform(r, plateau * window, q),
        "rho0": rho0,
        "rho0_squared": rho0**2,
        "r_max": r_max,
        "r_taper_start": float(r_taper_start),
    }


def membrane_intensity(i_surface: np.ndarray, sigma_m: float) -> np.ndarray:
    """Apply the areal excess-SLD factor, ``I_M = sigma_m**2 I_S``."""

    return float(sigma_m) ** 2 * np.asarray(i_surface, dtype=float)


# =============================================================================
# Anisotropic single-domain (Section 1) and 3D polydomain guiding-field
# (Section 2) extensions for zero-thickness nodal-surface scattering
# =============================================================================

def _normalized_k_weights(
    k_radii: np.ndarray,
    k_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k_radii, dtype=float)
    if k.ndim != 1 or k.size == 0 or np.any(k <= 0.0):
        raise ValueError("k_radii must be a nonempty positive one-dimensional array.")
    if k_weights is None:
        w = np.full(k.size, 1.0 / k.size, dtype=float)
    else:
        w = np.asarray(k_weights, dtype=float)
        if w.shape != k.shape or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
            raise ValueError("k_weights must be nonnegative and match k_radii.")
        w = w / float(np.sum(w))
    return k, w


def k_rms_from_k_radii(
    k_radii: np.ndarray,
    k_weights: np.ndarray | None = None,
) -> float:
    """Return ``k_rms = sqrt(<k^2>)``."""

    k, w = _normalized_k_weights(k_radii, k_weights)
    return float(np.sqrt(np.dot(w, k * k)))


def bingham_partition_and_order(
    gamma: float,
    *,
    n_quad: int = 128,
) -> tuple[float, float, float]:
    """Return ``(Z_shifted, S2, shift)`` for ``W(u) = exp(Gamma * P_2(u)) / (2*pi*Z)``.

    Uses a constant exponent shift ``shift = max(0, gamma, -0.5*gamma)`` so that
    ``Z_shifted = integral_{-1}^1 exp(gamma * P_2(u) - shift) du`` never overflows.
    The true partition function is ``Z(gamma) = Z_shifted * exp(shift)``.
    """

    gamma = float(gamma)
    u, w = np.polynomial.legendre.leggauss(int(n_quad))
    p2 = 0.5 * (3.0 * u * u - 1.0)
    arg = gamma * p2
    shift = float(np.max(arg))
    ew = w * np.exp(arg - shift)
    z_shifted = float(np.sum(ew))
    s2 = float(np.dot(ew, p2) / z_shifted)
    return z_shifted, s2, shift


def anisotropic_gradient_variances(
    k_radii: np.ndarray,
    gamma: float,
    k_weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Return ``(m_perp, m_parallel, S2)`` from Eq. (18) of the manuscript."""

    k_rms = k_rms_from_k_radii(k_radii, k_weights)
    k2 = k_rms * k_rms
    _, s2, _ = bingham_partition_and_order(gamma)
    m_parallel = (k2 / 3.0) * (1.0 + 2.0 * s2)
    m_perp = (k2 / 3.0) * (1.0 - s2)
    return float(m_perp), float(m_parallel), float(s2)


def anisotropic_rho0(
    k_radii: np.ndarray,
    gamma: float,
    k_weights: np.ndarray | None = None,
    *,
    n_quad: int = 64,
) -> float:
    """Return the mean nodal-surface area per unit volume ``<sigma>`` (Eq. 20)."""

    m_perp, m_parallel, _ = anisotropic_gradient_variances(
        k_radii, gamma, k_weights=k_weights
    )
    x_gl, w_gl = np.polynomial.legendre.leggauss(int(n_quad))
    x = 0.5 * (x_gl + 1.0)
    w = 0.5 * w_gl
    integrand = np.sqrt(np.maximum(0.0, m_perp + (m_parallel - m_perp) * x * x))
    return float((2.0 / np.pi) * np.dot(w, integrand))


def guiding_tensor_basis() -> np.ndarray:
    """Return the five orthogonal symmetric traceless 3x3 basis matrices E_1..E_5."""

    s3 = 1.0 / np.sqrt(3.0)
    return np.array(
        [
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]],
            [[s3, 0.0, 0.0], [0.0, s3, 0.0], [0.0, 0.0, -2.0 * s3]],
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        ],
        dtype=float,
    )


def make_guiding_q_quadrature(
    lambda_chi: float,
    *,
    sigma_q_rel: float = 0.15,
    num_nodes: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized radial quadrature ``(q_nodes, q_weights)`` for ``P_chi(q)``.

    The quadrature is rescaled so that ``q_rms = sqrt(<q^2>) = 2*pi / lambda_chi``
    matches Eq. (46) of the manuscript.
    """

    lambda_chi = float(lambda_chi)
    if not np.isfinite(lambda_chi) or lambda_chi <= 0.0:
        raise ValueError("lambda_chi must be finite and positive.")
    q_rms_target = 2.0 * np.pi / lambda_chi
    sigma_q_rel = float(sigma_q_rel)
    if sigma_q_rel <= 0.0:
        return np.array([q_rms_target], dtype=float), np.array([1.0], dtype=float)

    q_raw, w = make_radial_k_quadrature(
        int(num_nodes),
        "gaussian",
        k0=q_rms_target,
        sigma_k=sigma_q_rel * q_rms_target,
    )
    q_rms_raw = float(np.sqrt(np.dot(w, q_raw * q_raw)))
    q_nodes = q_raw * (q_rms_target / q_rms_raw)
    return q_nodes, w


def guiding_covariance_gchi(
    r_grid: np.ndarray,
    lambda_chi: float,
    *,
    sigma_q_rel: float = 0.15,
    num_q_nodes: int = 256,
) -> np.ndarray:
    """Compute isotropic guiding-field covariance ``g_chi(r) = <sinc(q r)>`` (Eq. 45).

    If ``lambda_chi`` is infinite (flat guiding-field limit), returns ``ones``.
    """

    r = np.asarray(r_grid, dtype=float)
    if np.isinf(lambda_chi):
        return np.ones_like(r, dtype=float)
    q_nodes, q_weights = make_guiding_q_quadrature(
        lambda_chi, sigma_q_rel=sigma_q_rel, num_nodes=num_q_nodes
    )
    qr = r[:, None] * q_nodes[None, :]
    sinc_qr = np.sinc(qr / np.pi)
    return sinc_qr @ q_weights


def _principal_eigenvectors_3x3(tensors: np.ndarray) -> np.ndarray:
    """Return unit eigenvectors for the largest eigenvalue of symmetric (..., 3, 3) tensors."""

    _, vecs = np.linalg.eigh(tensors)
    return vecs[..., :, -1]


def guiding_nematic_correlation(
    r_grid: np.ndarray,
    lambda_chi: float,
    *,
    sigma_q_rel: float = 0.15,
    n_dir: int = 2048,
    random_seed: int = DEFAULT_RANDOM_SEED,
    use_qmc: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``g_chi(r)`` and nematic director correlation ``S_{2,chi}(r)`` (Eq. 51)."""

    r = np.asarray(r_grid, dtype=float)
    g_chi = guiding_covariance_gchi(r, lambda_chi, sigma_q_rel=sigma_q_rel)
    if np.isinf(lambda_chi):
        return g_chi, np.ones_like(r, dtype=float)

    basis = guiding_tensor_basis()
    sampling = "qmc" if use_qmc else "random"
    coeffs = _line.standard_normal_matrix(
        int(n_dir), 10, sampling=sampling, random_seed=int(random_seed)
    )
    chi0 = np.einsum("da,aij->dij", coeffs[:, :5], basis)
    chi_perp = np.einsum("da,aij->dij", coeffs[:, 5:], basis)
    n1 = _principal_eigenvectors_3x3(chi0)

    s2_chi = np.empty_like(r, dtype=float)
    for idx, gc in enumerate(g_chi):
        gc_c = float(np.clip(gc, -1.0, 1.0))
        root = float(np.sqrt(max(0.0, 1.0 - gc_c * gc_c)))
        chi_r = gc_c * chi0 + root * chi_perp
        n2 = _principal_eigenvectors_3x3(chi_r)
        dot = np.sum(n1 * n2, axis=1)
        s2_chi[idx] = float(np.mean(0.5 * (3.0 * dot * dot - 1.0)))
    return g_chi, s2_chi


def make_hemisphere_quadrature(
    n_mu: int = 24,
    n_phi: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a product Gauss-Legendre (mu in [0, 1]) x uniform azimuth grid on S^2_+.

    Returns
    -------
    k_hat : np.ndarray, shape (n_mu * n_phi, 3)
        Unit wave vectors on the upper hemisphere.
    weights : np.ndarray, shape (n_mu * n_phi,)
        Quadrature weights summing to 2 (matching integral_{-1}^1 du = 2 after
        using inversion symmetry of the integrand).
    mu_nodes : np.ndarray, shape (n_mu,)
        Distinct positive z-direction cosines ``k_hat_z`` on the hemisphere.
    """

    n_mu = int(n_mu)
    n_phi = int(n_phi)
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_mu)
    mu = 0.5 * (x_gl + 1.0)
    w_mu = 0.5 * w_gl
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

    kx = (sin_t[:, None] * np.cos(phi)[None, :]).ravel()
    ky = (sin_t[:, None] * np.sin(phi)[None, :]).ravel()
    kz = np.broadcast_to(mu[:, None], (n_mu, n_phi)).ravel()
    k_hat = np.column_stack((kx, ky, kz))
    weights = np.broadcast_to((2.0 / n_phi) * w_mu[:, None], (n_mu, n_phi)).ravel().copy()
    return k_hat, weights, mu


def _batch_sample_MS(
    sigma_batch: np.ndarray,
    z_grad: np.ndarray,
    *,
    jitter_scale: float = 1.0e-12,
) -> np.ndarray:
    """Evaluate ``E[|y_1| |y_2|]`` for a batch of (B, 6, 6) conditional covariances."""

    sym = 0.5 * (sigma_batch + np.swapaxes(sigma_batch, -1, -2))
    diag_max = np.max(np.diagonal(sym, axis1=-2, axis2=-1), axis=-1)
    scales = np.maximum(diag_max, np.finfo(float).tiny)
    eye6 = np.eye(6, dtype=float)[None, :, :]
    reg = sym + (float(jitter_scale) * scales)[:, None, None] * eye6
    try:
        factors = np.linalg.cholesky(reg)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, 0.0)
        factors = vecs * np.sqrt(vals)[:, None, :]

    samples = np.einsum("bij,mj->bmi", factors, z_grad)
    norm1 = np.linalg.norm(samples[:, :, :3], axis=2)
    norm2 = np.linalg.norm(samples[:, :, 3:], axis=2)
    return np.mean(norm1 * norm2, axis=1)


def _radial_cosine_basis(
    r: float,
    mu_nodes: np.ndarray,
    k: np.ndarray,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``(f0, one_minus_f0, f1, f2)`` at ``s = r * mu_nodes``."""

    s = float(r) * mu_nodes
    ks = s[:, None] * k[None, :]
    cos_ks = np.cos(ks)
    sin_ks = np.sin(ks)
    sin_half = np.sin(0.5 * ks)

    wk = w * k
    wk2 = wk * k
    f0 = cos_ks @ w
    one_minus_f0 = 2.0 * ((sin_half * sin_half) @ w)
    f1 = -(sin_ks @ wk)
    f2 = -(cos_ks @ wk2)
    return f0, one_minus_f0, f1, f2


def compute_CS_single_domain_powder(
    r_grid: np.ndarray,
    k_radii: np.ndarray,
    gamma: float,
    n_samp: int = 2048,
    *,
    k_weights: np.ndarray | None = None,
    n_theta: int = 24,
    n_u: int = 64,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    progress: bool = True,
) -> dict[str, np.ndarray | float]:
    """Compute the orientation-averaged single-domain correlation ``C_0(r; Gamma)``.

    Evaluates the exact cylindrical Bessel integrals (Eqs. 10, 14, 15) on a
    Gauss-Legendre grid in ``cos(theta) in [0, 1]`` and averages
    ``<sigma(0) sigma(r)>`` uniformly over separation directions (the ``Lambda = 0``
    incoherent single-domain limit of Sec. 3.1, and the exact ``lambda_chi -> inf``
    flat-guiding-field benchmark).
    """

    r = np.asarray(r_grid, dtype=float)
    if r.ndim != 1 or r.size == 0 or np.any(r <= 0.0):
        raise ValueError("r_grid must be a nonempty positive one-dimensional array.")

    k, w_k = _normalized_k_weights(k_radii, k_weights)
    gamma = float(gamma)
    m_perp, m_parallel, s2 = anisotropic_gradient_variances(k, gamma, k_weights=w_k)
    rho0 = anisotropic_rho0(k, gamma, k_weights=w_k)

    # Gauss-Legendre quadrature over u in [0, 1] (integrands are even in u)
    x_u, w_u_raw = np.polynomial.legendre.leggauss(int(n_u))
    u = 0.5 * (x_u + 1.0)
    su = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    p2_u = 0.5 * (3.0 * u * u - 1.0)
    z_shifted, _, shift = bingham_partition_and_order(gamma)
    # Integral over [-1, 1] of even function = 2 * integral over [0, 1]
    wu = (w_u_raw * np.exp(gamma * p2_u - shift)) / z_shifted

    # Gauss-Legendre quadrature over cos(theta) in [0, 1]
    x_t, w_t_raw = np.polynomial.legendre.leggauss(int(n_theta))
    cos_t = 0.5 * (x_t + 1.0)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    w_theta = 0.5 * w_t_raw

    z_grad = standard_normal_samples(
        int(n_samp), use_qmc=use_qmc, random_seed=int(random_seed)
    )

    wk = w_k * k
    wk2 = wk * k
    ku = k[:, None] * u[None, :]
    ksu = k[:, None] * su[None, :]
    wu_k = w_k[:, None] * wu[None, :]
    wu_k_u = wk[:, None] * (wu * u)[None, :]
    wu_k_su = wk[:, None] * (wu * su)[None, :]
    wu_k2_u2 = wk2[:, None] * (wu * u * u)[None, :]
    wu_k2_usu = wk2[:, None] * (wu * u * su)[None, :]
    wu_k2_su2 = wk2[:, None] * (wu * (1.0 - u * u))[None, :]

    m_diag = np.diag([m_perp, m_perp, m_parallel])
    c_s = np.empty_like(r, dtype=float)
    report_every = max(1, r.size // 10)
    t0 = time.perf_counter()

    for idx, r_val in enumerate(r):
        sigmas = np.empty((int(n_theta), 6, 6), dtype=float)
        g_vals = np.empty(int(n_theta), dtype=float)
        one_minus_g2 = np.empty(int(n_theta), dtype=float)

        for it in range(int(n_theta)):
            z_val = r_val * cos_t[it]
            rho_val = r_val * sin_t[it]
            c_arg = ku * z_val
            b_arg = ksu * rho_val
            cos_c = np.cos(c_arg)
            sin_c = np.sin(c_arg)
            j0_b = j0(b_arg)
            j1_b = j1(b_arg)
            j2_b = jv(2, b_arg)

            g_val = float(np.sum(wu_k * cos_c * j0_b))
            dz_g = float(-np.sum(wu_k_u * sin_c * j0_b))
            drho_g = float(-np.sum(wu_k_su * cos_c * j1_b))
            dzz_g = float(-np.sum(wu_k2_u2 * cos_c * j0_b))
            drhoz_g = float(np.sum(wu_k2_usu * sin_c * j1_b))
            drhorho_g = float(-0.5 * np.sum(wu_k2_su2 * cos_c * (j0_b - j2_b)))
            dphi_term = drho_g / rho_val if rho_val > 1.0e-12 else drhorho_g

            grad = np.array([drho_g, 0.0, dz_g], dtype=float)
            hess = np.array(
                [
                    [drhorho_g, 0.0, drhoz_g],
                    [0.0, dphi_term, 0.0],
                    [drhoz_g, 0.0, dzz_g],
                ],
                dtype=float,
            )

            denom = max(1.0 - g_val * g_val, np.finfo(float).tiny)
            gg = np.outer(grad, grad) / denom
            blk_diag = m_diag - gg
            blk_off = -hess - g_val * gg

            sigmas[it, :3, :3] = blk_diag
            sigmas[it, 3:, 3:] = blk_diag
            sigmas[it, :3, 3:] = blk_off
            sigmas[it, 3:, :3] = blk_off.T
            g_vals[it] = g_val
            one_minus_g2[it] = denom

        ms_theta = _batch_sample_MS(sigmas, z_grad)
        p_theta = 1.0 / (2.0 * np.pi * np.sqrt(one_minus_g2))
        c_s[idx] = float(np.dot(w_theta, p_theta * ms_theta))

        if progress and ((idx + 1) % report_every == 0 or idx + 1 == r.size):
            elapsed = time.perf_counter() - t0
            print(f"Single-domain powder (Gamma={gamma:g}): {idx + 1}/{r.size} ({elapsed:.1f}s)")

    return {
        "r_grid": r,
        "C_S": c_s,
        "C_S_coherent": c_s - rho0 * rho0,
        "rho0": rho0,
        "gamma": gamma,
        "S2_gamma": s2,
        "m_perp": m_perp,
        "m_parallel": m_parallel,
        "k_rms": k_rms_from_k_radii(k, w_k),
        "lambda_psi": 2.0 * np.pi / k_rms_from_k_radii(k, w_k),
    }


def _batch_cholesky_3x3(
    m_batch: np.ndarray,
    *,
    jitter_scale: float = 1.0e-12,
) -> np.ndarray:
    """Compute Cholesky factors for a batch of (B, 3, 3) positive-definite matrices."""

    sym = 0.5 * (m_batch + np.swapaxes(m_batch, -1, -2))
    diag_max = np.max(np.diagonal(sym, axis1=-2, axis2=-1), axis=-1)
    scales = np.maximum(diag_max, np.finfo(float).tiny)
    eye3 = np.eye(3, dtype=float)[None, :, :]
    reg = sym + (float(jitter_scale) * scales)[:, None, None] * eye3
    try:
        return np.linalg.cholesky(reg)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, 0.0)
        return vecs * np.sqrt(vals)[:, None, :]


def _whitened_antithetic_normals(
    n_samp: int,
    *,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Return 6D antithetic (z1, +/-z2) standard normals whitened to exact mean 0 and cov I_6."""

    n_samp = int(n_samp)
    half = max(4, n_samp // 2)
    z = standard_normal_samples(half, use_qmc=use_qmc, random_seed=int(random_seed))
    z_flip = z.copy()
    z_flip[:, 3:] = -z_flip[:, 3:]
    za = np.vstack((z, z_flip))
    za -= np.mean(za, axis=0, keepdims=True)
    cov = (za.T @ za) / float(za.shape[0])
    l_cov = np.linalg.cholesky(cov)
    return np.linalg.solve(l_cov, za.T).T


def _batch_sample_MS_paired(
    sigma_batch: np.ndarray,
    l11_batch: np.ndarray,
    l22_batch: np.ndarray,
    z_grad_t: np.ndarray,
    p_dir: np.ndarray,
    *,
    jitter_scale: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``p * E[|y_1| |y_2|]`` and its exact paired control-variate difference.

    Expects ``z_grad_t`` of shape ``(6, n_grad)`` (contiguous transpose) for BLAS
    ``matmul`` evaluation.  Subtracts ``(1 / 2pi) * |L_11 z_1| * |L_22 z_2|``
    sample-by-sample using the exact same 6D normal draws, cancelling uncorrelated
    large-r Monte Carlo baseline noise to machine precision.
    """

    sym = 0.5 * (sigma_batch + np.swapaxes(sigma_batch, -1, -2))
    diag_max = np.max(np.diagonal(sym, axis1=-2, axis2=-1), axis=-1)
    scales = np.maximum(diag_max, np.finfo(float).tiny)
    eye6 = np.eye(6, dtype=float)[None, :, :]
    reg = sym + (float(jitter_scale) * scales)[:, None, None] * eye6
    try:
        factors = np.linalg.cholesky(reg)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(sym)
        vals = np.maximum(vals, 0.0)
        factors = vecs * np.sqrt(vals)[:, None, :]

    # Contiguous BLAS matmul: (B, 6, 6) @ (6, M) -> (B, 6, M)
    samples = factors @ z_grad_t
    y1 = samples[:, :3, :]
    y2 = samples[:, 3:, :]
    prod_cond = np.sqrt(np.sum(y1 * y1, axis=1) * np.sum(y2 * y2, axis=1))

    y1_unc = l11_batch @ z_grad_t[:3, :]
    y2_unc = l22_batch @ z_grad_t[3:, :]
    prod_unc = np.sqrt(np.sum(y1_unc * y1_unc, axis=1) * np.sum(y2_unc * y2_unc, axis=1))

    cs_raw = p_dir * np.mean(prod_cond, axis=1)
    c_coh = np.mean(p_dir[:, None] * prod_cond - prod_unc / (2.0 * np.pi), axis=1)
    return cs_raw, c_coh


def compute_CS_polydomain(
    r_grid: np.ndarray,
    k_radii: np.ndarray,
    gamma: float,
    domain_ratio: float,
    *,
    k_weights: np.ndarray | None = None,
    sigma_q_rel: float = 0.15,
    n_dir: int = 128,
    n_grad: int = 4096,
    n_mu: int | None = None,
    n_phi: int = 24,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    progress: bool = True,
) -> dict[str, np.ndarray | float]:
    """Compute polydomain nodal-surface correlation ``C_S(r)`` via the 3D Guiding Field.

    Implements the scale-separated two-director conditional Gaussian formulation of
    Sec. 2.1 and Sec. 2.3:
      1. Guiding tensor ``chi(r) = sum_{a=1}^5 chi_a(r) E_a`` with covariance
         ``g_chi(r)`` and characteristic wavelength ``lambda_chi = domain_ratio * lambda_psi``.
      2. Correlated two-point sampling ``chi(r) = g_chi(r) chi(0) + sqrt(1 - g_chi^2) chi_perp``
         and principal unit eigenvectors ``(n_1, n_2)``.
      3. Two-director spectral weight
         ``W(k_hat; n_1, n_2) = exp[(Gamma/2)*(P_2(k_hat.n_1) + P_2(k_hat.n_2))] / (2*pi*Z(Gamma))``.
      4. Batched 6D conditional Gaussian Cholesky sampling of ``(y_1, y_2)`` conditioned
         on ``tilde_psi(0) = tilde_psi(r) = 0``, using whitened antithetic 6D draws and
         an exact paired control variate to cancel large-r Monte Carlo noise to machine
         precision.

    When ``n_mu is None`` (recommended), a 3-band adaptive polar Gauss-Legendre order
    prevents high-r oscillatory aliasing in ``cos(k * r * mu)`` while keeping small-r
    evaluation fast.

    In the flat guiding-field limit ``domain_ratio = np.inf``, ``g_chi(r) = 1`` and
    ``n_2 = n_1`` everywhere, reproducing the orientation-averaged single-domain
    correlation at the exact same ``gamma``.
    """

    r = np.asarray(r_grid, dtype=float)
    if r.ndim != 1 or r.size == 0 or np.any(r <= 0.0):
        raise ValueError("r_grid must be a nonempty positive one-dimensional array.")

    k, w_k = _normalized_k_weights(k_radii, k_weights)
    gamma = float(gamma)
    domain_ratio = float(domain_ratio)
    if domain_ratio <= 0.0:
        raise ValueError("domain_ratio = lambda_chi / lambda_psi must be positive (or np.inf).")

    k_rms = k_rms_from_k_radii(k, w_k)
    lambda_psi = 2.0 * np.pi / k_rms
    lambda_chi = np.inf if np.isinf(domain_ratio) else domain_ratio * lambda_psi

    z_shifted, s2_gamma, shift = bingham_partition_and_order(gamma)
    m_perp, m_parallel, _ = anisotropic_gradient_variances(k, gamma, k_weights=w_k)
    rho0 = anisotropic_rho0(k, gamma, k_weights=w_k)

    g_chi = guiding_covariance_gchi(r, lambda_chi, sigma_q_rel=sigma_q_rel)

    # Reusable guiding-tensor normal coefficients (10D: 5 for chi(0), 5 for chi_perp)
    basis = guiding_tensor_basis()
    sampling = "qmc" if use_qmc else "random"
    n_dir = int(n_dir)
    coeffs = _line.standard_normal_matrix(
        n_dir, 10, sampling=sampling, random_seed=int(random_seed)
    )
    chi0_raw = np.einsum("da,aij->dij", coeffs[:, :5], basis)
    chi_perp_raw = np.einsum("da,aij->dij", coeffs[:, 5:], basis)
    n1_raw = _principal_eigenvectors_3x3(chi0_raw)

    # Exact SO(3) variance reduction: by rotational invariance of isotropic chi,
    # rotate each (chi0, chi_perp) pair so n1 lies in the x-z plane at a
    # Gauss-Legendre stratified polar cosine cos(theta_1) in [0, 1].
    x_gl_d, w_gl_d = np.polynomial.legendre.leggauss(n_dir)
    cos_t1 = 0.5 * (x_gl_d + 1.0)
    sin_t1 = np.sqrt(np.maximum(0.0, 1.0 - cos_t1 * cos_t1))
    w_dir = 0.5 * w_gl_d  # sums to 1

    ref = np.where(
        (np.abs(n1_raw[:, 2]) < 0.9)[:, None],
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    e1 = np.cross(ref, n1_raw)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n1_raw, e1)

    n1 = np.column_stack((sin_t1, np.zeros(n_dir), cos_t1))
    f1 = np.column_stack((cos_t1, np.zeros(n_dir), -sin_t1))
    f2 = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (n_dir, 3))

    frame_src = np.stack((e1, e2, n1_raw), axis=-1)
    frame_dst = np.stack((f1, f2, n1), axis=-1)
    rot = np.einsum("dij,dkj->dik", frame_dst, frame_src)

    chi0 = np.einsum("dij,djk,dlk->dil", rot, chi0_raw, rot)
    chi_perp = np.einsum("dij,djk,dlk->dil", rot, chi_perp_raw, rot)

    # Reusable whitened antithetic 6D gradient normals, transposed for BLAS matmul
    z_grad = _whitened_antithetic_normals(
        int(n_grad), use_qmc=use_qmc, random_seed=int(random_seed) + 1009
    )
    z_grad_t = np.ascontiguousarray(z_grad.T)  # (6, n_grad)

    n_phi_int = int(n_phi)
    k2_mean = k_rms * k_rms
    flat_limit = bool(np.isinf(lambda_chi))

    def _build_band_cache(n_mu_band: int) -> dict[str, np.ndarray]:
        k_hat, w_omega, mu_nodes = make_hemisphere_quadrature(
            n_mu=int(n_mu_band), n_phi=n_phi_int
        )
        u1 = n1 @ k_hat.T
        p2_1 = 0.5 * (3.0 * u1 * u1 - 1.0)
        raw_n1 = np.exp(0.5 * (gamma * p2_1 - shift))
        norm_n1 = np.sqrt(np.maximum((raw_n1 * raw_n1) @ w_omega, np.finfo(float).tiny))
        amp_n1 = raw_n1 / norm_n1[:, None]

        kx, ky, kz = k_hat[:, 0], k_hat[:, 1], k_hat[:, 2]
        kk_basis = np.column_stack((kx * kx, kx * ky, kx * kz, ky * ky, ky * kz, kz * kz))

        w_sq1 = (amp_n1 * amp_n1) * w_omega[None, :]
        m6_1 = k2_mean * (w_sq1 @ kk_basis)
        m11 = np.empty((n_dir, 3, 3), dtype=float)
        m11[:, 0, 0] = m6_1[:, 0]
        m11[:, 0, 1] = m11[:, 1, 0] = m6_1[:, 1]
        m11[:, 0, 2] = m11[:, 2, 0] = m6_1[:, 2]
        m11[:, 1, 1] = m6_1[:, 3]
        m11[:, 1, 2] = m11[:, 2, 1] = m6_1[:, 4]
        m11[:, 2, 2] = m6_1[:, 5]
        l11 = _batch_cholesky_3x3(m11)

        return {
            "k_hat": k_hat,
            "w_omega": w_omega,
            "mu_nodes": mu_nodes,
            "amp_n1": amp_n1,
            "kx": kx,
            "ky": ky,
            "kz": kz,
            "kk_basis": kk_basis,
            "m11": m11,
            "l11": l11,
            "w_mat_const": w_sq1,
        }

    # Build 3-band adaptive polar quadrature (or single fixed band if n_mu is specified)
    k_mean = float(np.dot(w_k, k))
    k_std = float(np.sqrt(max(0.0, np.dot(w_k, (k - k_mean) ** 2))))
    k_eff_hi = k_rms + 3.0 * k_std
    if n_mu is not None:
        band_n_mu = [int(n_mu)]
        band_ids = np.zeros(r.size, dtype=int)
    else:
        kr_hi = k_eff_hi * r
        n_mu_lo = 32
        n_mu_mid = 64
        n_mu_hi = max(96, int(np.ceil(0.75 * float(np.max(kr_hi)))))
        band_n_mu = [n_mu_lo, n_mu_mid, n_mu_hi]
        band_ids = np.where(kr_hi <= 35.0, 0, np.where(kr_hi <= 75.0, 1, 2))

    used_bands = sorted(set(int(b) for b in band_ids))
    band_caches = {b: _build_band_cache(band_n_mu[b]) for b in used_bands}
    n_mu_max_used = max(band_n_mu[b] for b in used_bands)

    c_s_raw = np.empty_like(r, dtype=float)
    c_coh = np.empty_like(r, dtype=float)
    s2_chi = np.empty_like(r, dtype=float)
    report_every = max(1, r.size // 10)
    t0 = time.perf_counter()

    for idx, r_val in enumerate(r):
        cache = band_caches[int(band_ids[idx])]
        k_hat = cache["k_hat"]
        w_omega = cache["w_omega"]
        mu_nodes = cache["mu_nodes"]
        amp_n1 = cache["amp_n1"]
        kx = cache["kx"]
        ky = cache["ky"]
        kz = cache["kz"]
        kk_basis = cache["kk_basis"]
        m11 = cache["m11"]
        l11 = cache["l11"]

        if flat_limit:
            w_mat = cache["w_mat_const"]
            w_sum = np.ones(n_dir, dtype=float)
            m22 = m11
            l22 = l11
            s2_chi[idx] = 1.0
        else:
            gc = float(np.clip(g_chi[idx], -1.0, 1.0))
            root = float(np.sqrt(max(0.0, 1.0 - gc * gc)))
            chi_r = gc * chi0 + root * chi_perp
            n2 = _principal_eigenvectors_3x3(chi_r)
            dot12 = np.sum(n1 * n2, axis=1)
            s2_chi[idx] = float(np.dot(w_dir, 0.5 * (3.0 * dot12 * dot12 - 1.0)))

            u2 = n2 @ k_hat.T
            p2_2 = 0.5 * (3.0 * u2 * u2 - 1.0)
            raw_n2 = np.exp(0.5 * (gamma * p2_2 - shift))
            norm_n2 = np.sqrt(np.maximum((raw_n2 * raw_n2) @ w_omega, np.finfo(float).tiny))
            amp_n2 = raw_n2 / norm_n2[:, None]
            w_mat = (amp_n1 * amp_n2) * w_omega[None, :]
            w_sum = np.minimum(1.0, np.sum(w_mat, axis=1))

            w_sq2 = (amp_n2 * amp_n2) * w_omega[None, :]
            m6_2 = k2_mean * (w_sq2 @ kk_basis)
            m22 = np.empty((n_dir, 3, 3), dtype=float)
            m22[:, 0, 0] = m6_2[:, 0]
            m22[:, 0, 1] = m22[:, 1, 0] = m6_2[:, 1]
            m22[:, 0, 2] = m22[:, 2, 0] = m6_2[:, 2]
            m22[:, 1, 1] = m6_2[:, 3]
            m22[:, 1, 2] = m22[:, 2, 1] = m6_2[:, 4]
            m22[:, 2, 2] = m6_2[:, 5]
            l22 = _batch_cholesky_3x3(m22)

        f0_mu, omf0_mu, f1_mu, f2_mu = _radial_cosine_basis(r_val, mu_nodes, k, w_k)
        f0 = np.repeat(f0_mu, n_phi_int)
        omf0 = np.repeat(omf0_mu, n_phi_int)
        f1 = np.repeat(f1_mu, n_phi_int)
        f2 = np.repeat(f2_mu, n_phi_int)

        basis_r = np.column_stack(
            (
                f0,
                omf0,
                kx * f1,
                ky * f1,
                kz * f1,
                kk_basis[:, 0] * f2,
                kk_basis[:, 1] * f2,
                kk_basis[:, 2] * f2,
                kk_basis[:, 3] * f2,
                kk_basis[:, 4] * f2,
                kk_basis[:, 5] * f2,
            )
        )
        mom = w_mat @ basis_r  # (n_dir, 11)

        g_val = np.clip(mom[:, 0], -1.0, 1.0)
        one_minus_g = np.maximum(0.0, (1.0 - w_sum) + mom[:, 1])
        denom = np.maximum(one_minus_g * (1.0 + g_val), np.finfo(float).tiny)

        grad = mom[:, 2:5]
        hess = np.empty((n_dir, 3, 3), dtype=float)
        hess[:, 0, 0] = mom[:, 5]
        hess[:, 0, 1] = hess[:, 1, 0] = mom[:, 6]
        hess[:, 0, 2] = hess[:, 2, 0] = mom[:, 7]
        hess[:, 1, 1] = mom[:, 8]
        hess[:, 1, 2] = hess[:, 2, 1] = mom[:, 9]
        hess[:, 2, 2] = mom[:, 10]

        gg_over_d = np.einsum("di,dj->dij", grad, grad) / denom[:, None, None]
        sigmas = np.empty((n_dir, 6, 6), dtype=float)
        sigmas[:, :3, :3] = m11 - gg_over_d
        sigmas[:, 3:, 3:] = m22 - gg_over_d
        off = -hess - g_val[:, None, None] * gg_over_d
        sigmas[:, :3, 3:] = off
        sigmas[:, 3:, :3] = np.swapaxes(off, -1, -2)

        p_dir = 1.0 / (2.0 * np.pi * np.sqrt(denom))
        cs_dir, c_coh_dir = _batch_sample_MS_paired(sigmas, l11, l22, z_grad_t, p_dir)
        c_s_raw[idx] = float(np.dot(w_dir, cs_dir))
        c_coh[idx] = float(np.dot(w_dir, c_coh_dir))

        if progress and ((idx + 1) % report_every == 0 or idx + 1 == r.size):
            elapsed = time.perf_counter() - t0
            label = "inf" if flat_limit else f"{domain_ratio:g}"
            print(
                f"Polydomain (lambda_chi/lambda_psi={label}, Gamma={gamma:g}, n_mu_max={n_mu_max_used}): "
                f"{idx + 1}/{r.size} ({elapsed:.1f}s)"
            )

    c_s_cv = rho0 * rho0 + c_coh
    return {
        "r_grid": r,
        "C_S": c_s_cv,
        "C_S_raw": c_s_raw,
        "C_S_coherent": c_coh,
        "rho0": rho0,
        "g_chi": g_chi,
        "S2_chi": s2_chi,
        "gamma": gamma,
        "S2_gamma": s2_gamma,
        "m_perp": m_perp,
        "m_parallel": m_parallel,
        "k_rms": k_rms,
        "lambda_psi": lambda_psi,
        "lambda_chi": lambda_chi,
        "domain_ratio": domain_ratio,
        "n_mu": n_mu_max_used,
    }
