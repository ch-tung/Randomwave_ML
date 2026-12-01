"""Unified random-wave nodal-surface scattering tools.

This single notebook-facing module combines isotropic, anisotropic/lamellar,
finite-thickness, directional, and polydomain scattering calculations.  It is
self-contained for notebook use and may optionally reuse the repository's
``rw_line_scattering`` helpers when imported as part of the package.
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

try:  # Package-style use from the repository root.
    from .. import rw_line_scattering as _line
except ImportError:  # Notebook use: smpl is the working directory, or standalone use.
    try:
        import rw_line_scattering as _line
        if not hasattr(_line, "standard_normal_matrix"):
            raise ImportError("incompatible top-level rw_line_scattering module")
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
        "gaussian_radial",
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
    *,
    gamma_shape: float | None = None,
    gamma_scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``(f0, one_minus_f0, f1, f2)`` at ``s = r * mu_nodes``.

    When ``gamma_shape`` and ``gamma_scale`` are provided, uses the exact closed-form
    gamma characteristic function ``(1 - i*scale*s)^(-shape)`` so there is zero
    radial-quadrature aliasing at arbitrarily large ``r``.
    """

    s = float(r) * mu_nodes
    if gamma_shape is not None and gamma_scale is not None:
        a = float(gamma_shape)
        th = float(gamma_scale)
        ts = th * s
        d = 1.0 - 1j * ts
        f0 = np.real(d ** (-a))
        f1 = -a * th * np.imag(d ** (-(a + 1.0)))
        f2 = -a * (a + 1.0) * (th * th) * np.real(d ** (-(a + 2.0)))
        # Avoid cancellation in 1 - f0 at very small s
        small = np.abs(ts) < 1.0e-3
        m2 = a * (a + 1.0) * (th * th)
        m4 = m2 * (a + 2.0) * (a + 3.0) * (th * th)
        one_minus_f0 = np.where(
            small,
            0.5 * m2 * (s * s) - (1.0 / 24.0) * m4 * (s ** 4),
            1.0 - f0,
        )
        return f0, one_minus_f0, f1, f2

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
    gamma_shape: float | None = None,
    gamma_scale: float | None = None,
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
    # Use antithetic (chi0, +chi_perp) and (chi0, -chi_perp) pairs at matched
    # SO(3) Gauss-Legendre polar angles to cancel odd relative-director noise.
    basis = guiding_tensor_basis()
    sampling = "qmc" if use_qmc else "random"
    n_dir = int(n_dir)
    if n_dir < 2 or (n_dir % 2) != 0:
        raise ValueError("n_dir must be an even integer >= 2 for antithetic chi_perp pairing.")
    n_half = n_dir // 2
    coeffs_half = _line.standard_normal_matrix(
        n_half, 10, sampling=sampling, random_seed=int(random_seed)
    )
    chi0_half = np.einsum("da,aij->dij", coeffs_half[:, :5], basis)
    chi_perp_half = np.einsum("da,aij->dij", coeffs_half[:, 5:], basis)
    n1_half_raw = _principal_eigenvectors_3x3(chi0_half)

    x_gl_d, w_gl_d = np.polynomial.legendre.leggauss(n_half)
    cos_t1_h = 0.5 * (x_gl_d + 1.0)
    sin_t1_h = np.sqrt(np.maximum(0.0, 1.0 - cos_t1_h * cos_t1_h))
    w_half = 0.5 * w_gl_d  # sums to 1

    ref = np.where(
        (np.abs(n1_half_raw[:, 2]) < 0.9)[:, None],
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 0.0]),
    )
    e1 = np.cross(ref, n1_half_raw)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(n1_half_raw, e1)

    n1_h = np.column_stack((sin_t1_h, np.zeros(n_half), cos_t1_h))
    f1 = np.column_stack((cos_t1_h, np.zeros(n_half), -sin_t1_h))
    f2 = np.broadcast_to(np.array([0.0, 1.0, 0.0]), (n_half, 3))

    frame_src = np.stack((e1, e2, n1_half_raw), axis=-1)
    frame_dst = np.stack((f1, f2, n1_h), axis=-1)
    rot = np.einsum("dij,dkj->dik", frame_dst, frame_src)

    chi0_rot = np.einsum("dij,djk,dlk->dil", rot, chi0_half, rot)
    chi_perp_rot = np.einsum("dij,djk,dlk->dil", rot, chi_perp_half, rot)

    chi0 = np.concatenate((chi0_rot, chi0_rot), axis=0)
    chi_perp = np.concatenate((chi_perp_rot, -chi_perp_rot), axis=0)
    n1 = np.concatenate((n1_h, n1_h), axis=0)
    w_dir = np.concatenate((0.5 * w_half, 0.5 * w_half), axis=0)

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

        f0_mu, omf0_mu, f1_mu, f2_mu = _radial_cosine_basis(
            r_val, mu_nodes, k, w_k, gamma_shape=gamma_shape, gamma_scale=gamma_scale
        )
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


# Preserve the compact isotropic implementations before the general section
# replaces shared public names with their superset versions.
_isotropic_guiding_covariance_gchi = guiding_covariance_gchi
_isotropic_guiding_nematic_correlation = guiding_nematic_correlation
_isotropic_compute_CS_polydomain = compute_CS_polydomain
_ISOTROPIC_DEFAULT_K0 = DEFAULT_K0
_ISOTROPIC_PUBLIC_NAMES = [
    name
    for name, value in list(globals().items())
    if not name.startswith("_") and getattr(value, "__module__", None) == __name__
]

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import simpson
from scipy.fft import dct
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator
from scipy.special import eval_legendre, j0, roots_genlaguerre, spherical_jn

DEFAULT_GAMMA = 0.0
DEFAULT_N_U = 24
DEFAULT_N_PHI = 48
DEFAULT_N_MU = 16
DEFAULT_N_SAMP = 2**12
DEFAULT_RANDOM_SEED = 12345


@dataclass(frozen=True)
class RadialSpectrum:
    """Normalized quadrature representation of the radial probability P(k)."""

    k: np.ndarray
    weights: np.ndarray
    name: str = "custom"
    gamma_shape: float | None = None
    gamma_scale: float | None = None

    def __post_init__(self) -> None:
        k = np.asarray(self.k, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        if k.ndim != 1 or weights.ndim != 1 or k.shape != weights.shape or k.size == 0:
            raise ValueError("k and weights must be matching nonempty one-dimensional arrays.")
        if np.any(~np.isfinite(k)) or np.any(k <= 0.0):
            raise ValueError("All radial wavenumbers must be finite and positive.")
        if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("Radial weights must be finite and nonnegative.")
        total = float(np.sum(weights))
        if total <= 0.0:
            raise ValueError("At least one radial weight must be positive.")
        object.__setattr__(self, "k", k.copy())
        object.__setattr__(self, "weights", weights / total)
        if (self.gamma_shape is None) != (self.gamma_scale is None):
            raise ValueError("gamma_shape and gamma_scale must be specified together.")
        if self.gamma_shape is not None:
            if float(self.gamma_shape) <= 0.0 or float(self.gamma_scale) <= 0.0:
                raise ValueError("gamma_shape and gamma_scale must be positive.")
            object.__setattr__(self, "gamma_shape", float(self.gamma_shape))
            object.__setattr__(self, "gamma_scale", float(self.gamma_scale))

    @property
    def mean_k(self) -> float:
        return float(np.dot(self.weights, self.k))

    @property
    def mean_k2(self) -> float:
        return float(np.dot(self.weights, self.k**2))

    @property
    def mean_k4(self) -> float:
        return float(np.dot(self.weights, self.k**4))


@dataclass(frozen=True)
class AngularQuadrature:
    """Normalized angular quadrature for the axisymmetric spectrum."""

    directions: np.ndarray
    weights: np.ndarray
    gamma: float
    n_u: int
    n_phi: int


@dataclass(frozen=True)
class CovarianceResult:
    """Field covariance and spatial derivatives at one or more vectors."""

    r_vectors: np.ndarray
    g: np.ndarray
    gradient: np.ndarray
    hessian: np.ndarray
    gradient_covariance: np.ndarray
    gamma: float
    n_u: int
    n_phi: int
    third_derivative: np.ndarray | None = None
    fourth_derivative: np.ndarray | None = None
    hessian_covariance: np.ndarray | None = None


@dataclass(frozen=True)
class SurfaceCorrelationResult:
    """Directional and powder-averaged zero-level surface correlations."""

    r: np.ndarray
    mu: np.ndarray
    mu_weights: np.ndarray
    covariance: CovarianceResult
    conditional_moment: np.ndarray
    conditional_moment_standard_error: np.ndarray
    C_directional: np.ndarray
    C_directional_standard_error: np.ndarray
    C_powder: np.ndarray
    C_powder_standard_error: np.ndarray
    rho0: float
    rho0_standard_error: float
    background: float
    background_standard_error: float
    gamma: float
    n_samp: int
    min_conditional_eigenvalue: float
    elapsed_seconds: float


@dataclass(frozen=True)
class PowderIntensityResult:
    """Mean-subtracted, tapered spherical transform of a powder correlation."""

    r: np.ndarray
    q: np.ndarray
    C_powder: np.ndarray
    background: float
    C_coherent: np.ndarray
    window: np.ndarray
    C_transform: np.ndarray
    I_raw: np.ndarray
    I: np.ndarray
    tail_offset: float
    tail_offset_start: float
    r_taper_start: float
    r_max: float


@dataclass(frozen=True)
class LegendreIntensityResult:
    """Single-domain intensity multipoles about the domain normal.

    ``coefficients[j]`` is :math:`a_ell(Q)` in
    ``I(Q,mu)=sum_ell a_ell(Q) P_ell(mu)``.  Only even orders are stored.
    For positive ``thickness`` the coefficients include the same conditioned
    gradient--Hessian curvature model as :func:`compute_thickness_scattering`.
    """

    r: np.ndarray
    q: np.ndarray
    ell: np.ndarray
    coefficients: np.ndarray
    coefficients_raw: np.ndarray
    window: np.ndarray
    tail_offset: np.ndarray
    gamma: float
    thickness: float
    physical_thickness: float
    n_samp: int
    n_mu: int
    n_thickness_quadrature: int
    elapsed_seconds: float


@dataclass(frozen=True)
class DirectionalIntensityResult:
    """Intrinsic single-domain intensity sampled directly in ``mu=Qhat.n``.

    ``I`` and ``I_raw`` have shape ``(n_mu, n_q)``.  The angular samples are
    not reconstructed from a finite global polynomial series.
    """

    r: np.ndarray
    q: np.ndarray
    mu: np.ndarray
    mu_weights: np.ndarray
    I: np.ndarray
    I_raw: np.ndarray
    window: np.ndarray
    tail_offset: np.ndarray
    gamma: float
    thickness: float
    physical_thickness: float
    n_samp: int
    n_separation_mu: int
    n_thickness_quadrature: int
    elapsed_seconds: float


@dataclass(frozen=True)
class CylindricalSpectrumGrid:
    """Cylindrical correlation grid and its Fourier--Bessel transform.

    Arrays ``C_connected`` and ``C_transform`` have shape
    ``(n_rho, n_z)`` on the nonnegative quadrant.  Arrays ``I_raw`` and ``I``
    have shape ``(n_q_perp, n_q_parallel)``.  The longitudinal transform uses
    a DCT-I, while the transverse transform uses a direct, reusable
    zeroth-order Hankel quadrature.  In the high-level GRF calculation these
    arrays store the regular outer partition; the singular inner partition is
    integrated separately on its native polar grid and added to the returned
    directional spectrum.
    """

    rho: np.ndarray
    z: np.ndarray
    q_perp: np.ndarray
    q_parallel: np.ndarray
    C_connected: np.ndarray
    window: np.ndarray
    C_transform: np.ndarray
    I_raw: np.ndarray
    I: np.ndarray
    transverse_singularity_amplitude: float
    q_max: float
    radial_nyquist_ratio: float
    longitudinal_nyquist_ratio: float


@dataclass(frozen=True)
class CylindricalDirectionalIntensityResult:
    """Directional spectrum sampled from a cylindrical transform grid."""

    directional: DirectionalIntensityResult
    spectrum_grid: CylindricalSpectrumGrid
    powder_reference: np.ndarray
    powder_from_directional: np.ndarray
    powder_relative_l2_error: float
    minimum_intensity: float
    negative_fraction: float
    gaussian_window_scale: float | None
    singularity_split_scale: float
    gaussian_window_scale_perpendicular: float | None = None
    gaussian_window_scale_parallel: float | None = None


@dataclass(frozen=True)
class DomainAngularKernel:
    """Positive discrete kernel mapping intrinsic ``mu`` to detector azimuth."""

    domain_alignment: float
    phi: np.ndarray
    mu: np.ndarray
    mu_weights: np.ndarray
    weights: np.ndarray
    n_alpha: int
    normalization_error: float
    minimum_weight: float


@dataclass(frozen=True)
class CurvatureDiagnostics:
    """Surface-weighted diagnostics for the local tubular model."""

    mean_curvature_rms: float
    gaussian_curvature_mean: float
    maximum_principal_curvature_rms: float
    tube_ratio_mean: float
    tube_ratio_p95: float
    invalid_tube_fraction: float


@dataclass(frozen=True)
class InterphaseStatistics:
    """One-point finite-thickness statistics conditioned on ``psi=0``."""

    thickness: float
    physical_thickness: float
    normalized_volume_density: float
    normalized_volume_density_standard_error: float
    volume_fraction: float
    volume_fraction_standard_error: float
    surface_density: float
    curvature_diagnostics: CurvatureDiagnostics


@dataclass(frozen=True)
class ThicknessScatteringResult:
    """Curvature-corrected finite-thickness powder scattering.

    Intensities are normalized by ``(Delta rho * d_z)**2`` and therefore
    approach the geometric zero-surface intensity as ``thickness -> 0``.
    ``C_powder`` is the normalized real-space correlation at ``Q=0``.
    """

    r: np.ndarray
    q: np.ndarray
    thickness: float
    physical_thickness: float
    gamma: float
    C_powder: np.ndarray
    C_powder_standard_error: np.ndarray
    background_zero: float
    normalized_volume_density: float
    normalized_volume_density_standard_error: float
    volume_fraction: float
    volume_fraction_standard_error: float
    I: np.ndarray
    I_raw: np.ndarray
    tail_offset: np.ndarray
    window: np.ndarray
    curvature_diagnostics: CurvatureDiagnostics
    n_samp: int
    n_thickness_quadrature: int
    min_conditional_eigenvalue: float
    elapsed_seconds: float
    sampling_method: str = "gaussian"
    importance_effective_sample_size: float = float("nan")
    importance_max_weight: float = float("nan")
    zero_control_C_powder: np.ndarray | None = None
    zero_control_background: float = float("nan")
    zero_control_I: np.ndarray | None = None
    directional_active_fraction: float = 1.0
    directional_cutoff_r: np.ndarray | None = None
    directional_decorrelation_tolerance: float | None = None
    sample_count_min: int = 0
    sample_count_mean: float = float("nan")
    radial_discretization_error: np.ndarray | None = None
    valid_q: np.ndarray | None = None


def p2(u: ArrayLike) -> np.ndarray:
    """Return the second Legendre polynomial P2(u)."""

    values = np.asarray(u, dtype=float)
    return 0.5 * (3.0 * values**2 - 1.0)


def angular_spectrum_u(u: ArrayLike, gamma: float, *, n_normalize: int = 256) -> np.ndarray:
    """Return the normalized marginal density of ``u`` on ``[-1, 1]``.

    The returned density integrates to one in ``du``.  The azimuth is uniform.
    """

    nodes, weights = np.polynomial.legendre.leggauss(int(n_normalize))
    log_values = float(gamma) * p2(nodes)
    shift = float(np.max(log_values))
    normalization = float(np.dot(weights, np.exp(log_values - shift)))
    return np.exp(float(gamma) * p2(u) - shift) / normalization


def make_angular_quadrature(
    gamma: float = DEFAULT_GAMMA,
    *,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
) -> AngularQuadrature:
    """Construct product Gauss--Legendre/uniform-azimuth angular quadrature."""

    n_u = int(n_u)
    n_phi = int(n_phi)
    if n_u < 2 or n_phi < 4:
        raise ValueError("Require n_u >= 2 and n_phi >= 4.")
    u, u_weights = np.polynomial.legendre.leggauss(n_u)
    log_weight = float(gamma) * p2(u)
    log_weight -= float(np.max(log_weight))
    u_weights = u_weights * np.exp(log_weight)
    u_weights /= np.sum(u_weights)
    phi = 2.0 * np.pi * np.arange(n_phi, dtype=float) / n_phi
    transverse = np.sqrt(np.maximum(0.0, 1.0 - u**2))
    directions = np.stack(
        np.broadcast_arrays(
            transverse[:, None] * np.cos(phi)[None, :],
            transverse[:, None] * np.sin(phi)[None, :],
            u[:, None] * np.ones((1, n_phi)),
        ),
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(u_weights / n_phi, n_phi)
    return AngularQuadrature(directions, weights, float(gamma), n_u, n_phi)


def radial_spectrum(
    k: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    name: str = "custom",
) -> RadialSpectrum:
    """Create a normalized radial spectrum from explicit nodes and weights."""

    k_array = np.asarray(k, dtype=float)
    if weights is None:
        weights = np.ones(k_array.size, dtype=float)
    return RadialSpectrum(k_array, np.asarray(weights, dtype=float), str(name))


def make_radial_spectrum(
    num_nodes: int,
    distribution: str,
    *,
    k0: float = 1.0,
    sigma_k: float | None = None,
    k_min: float | None = None,
    k_max: float | None = None,
    distribution_params: Mapping[str, float] | None = None,
) -> RadialSpectrum:
    """Build P(k) using the radial distributions shared with the line tools."""

    k, weights = _line.make_radial_k_quadrature(
        int(num_nodes),
        distribution,
        k0=float(k0),
        sigma_k=sigma_k,
        k_min=k_min,
        k_max=k_max,
        distribution_params=distribution_params,
    )
    if distribution == "gamma_radial":
        if sigma_k is None:
            sigma_k = 0.15 * float(k0)
        shape = (float(k0) / float(sigma_k)) ** 2
        scale = float(sigma_k) ** 2 / float(k0)
        return RadialSpectrum(k, weights, str(distribution), shape, scale)
    return RadialSpectrum(k, weights, str(distribution))


def gamma_radial_spectrum(
    mean_k: float,
    r_sigma_k: float,
    num_nodes: int,
) -> RadialSpectrum:
    """Return Gauss--Laguerre quadrature for a gamma-distributed ``P(k)``.

    The gamma shape and scale are chosen so that ``E[k]=mean_k`` and
    ``std(k)/E[k]=r_sigma_k``.  Generalized Gauss--Laguerre quadrature makes
    these first two moments exact (up to floating-point roundoff), which is
    useful when ``r_sigma_k`` is an effective fitted parameter.
    """

    mean_k = float(mean_k)
    r_sigma_k = float(r_sigma_k)
    num_nodes = int(num_nodes)
    if mean_k <= 0.0 or r_sigma_k <= 0.0:
        raise ValueError("mean_k and r_sigma_k must be positive.")
    if num_nodes < 2:
        raise ValueError("num_nodes must be at least two.")
    shape = 1.0 / r_sigma_k**2
    scale = mean_k / shape
    nodes, weights = roots_genlaguerre(num_nodes, shape - 1.0)
    return RadialSpectrum(scale * nodes, weights, "gamma_radial", shape, scale)


def radial_spectrum_from_pdf(
    pdf: Callable[[np.ndarray], ArrayLike],
    k_min: float,
    k_max: float,
    num_nodes: int,
    *,
    name: str = "pdf",
) -> RadialSpectrum:
    """Gauss--Legendre quadrature for an arbitrary nonnegative radial density."""

    if not (0.0 <= float(k_min) < float(k_max)):
        raise ValueError("Require 0 <= k_min < k_max.")
    nodes, base_weights = np.polynomial.legendre.leggauss(int(num_nodes))
    k = 0.5 * (float(k_max) - float(k_min)) * nodes + 0.5 * (float(k_max) + float(k_min))
    density = np.asarray(pdf(k), dtype=float)
    if density.shape != k.shape or np.any(~np.isfinite(density)) or np.any(density < 0.0):
        raise ValueError("pdf(k) must return finite nonnegative values with the shape of k.")
    weights = 0.5 * (float(k_max) - float(k_min)) * base_weights * density
    return RadialSpectrum(k, weights, str(name))


def make_r_grid(
    r_min: float,
    r_max: float,
    nr: int,
    *,
    mode: str = "mixed",
    r_split: float | None = None,
    n_small: int | None = None,
) -> np.ndarray:
    """Use the positive separation-grid convention of the existing tools."""

    return _line.make_r_grid(r_min, r_max, nr, mode=mode, r_split=r_split, n_small=n_small)


def make_powder_mu_quadrature(n_mu: int = DEFAULT_N_MU) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and weights for the axisymmetric powder average.

    The covariance and zero-level surface correlation are even in the
    separation cosine ``mu``.  Consequently

    ``(1/2) int_{-1}^{1} C(mu) dmu = int_0^1 C(mu) dmu``.

    Using all nodes on ``[0, 1]`` avoids evaluating duplicate ``+/-mu``
    directions and resolves the narrow transverse contribution of a strongly
    aligned lamellar field much better at fixed ``n_mu``.
    """

    if int(n_mu) < 2:
        raise ValueError("n_mu must be at least 2.")
    nodes, weights = np.polynomial.legendre.leggauss(int(n_mu))
    return 0.5 * (nodes + 1.0), 0.5 * weights


def _spectral_quadrature(
    spectrum: RadialSpectrum,
    angular: AngularQuadrature,
) -> tuple[np.ndarray, np.ndarray]:
    wavevectors = (spectrum.k[:, None, None] * angular.directions[None, :, :]).reshape(-1, 3)
    weights = (spectrum.weights[:, None] * angular.weights[None, :]).reshape(-1)
    return wavevectors, weights


def _gamma_radial_moment(shape: float, scale: float, order: int) -> float:
    """Return ``E[k**order]`` for a gamma radial density and integer order."""

    value = float(scale) ** int(order)
    if order >= 0:
        for index in range(int(order)):
            value *= float(shape) + index
    else:
        for index in range(-int(order)):
            value /= float(shape) - index - 1.0
    return value


def _evaluate_isotropic_gamma_covariance(
    vectors: np.ndarray,
    spectrum: RadialSpectrum,
    *,
    n_u: int,
    n_phi: int,
    derivative_order: int = 2,
) -> CovarianceResult:
    """Evaluate isotropic gamma-radial derivatives without angular aliasing.

    The closed gamma characteristic function supplies radial derivatives
    through fourth order.  Converting those derivatives to isotropic Cartesian
    tensors avoids the severe large-``r`` aliasing that an angular plane-wave
    quadrature otherwise introduces in the gradient--Hessian covariance.
    """

    shape = float(spectrum.gamma_shape)
    scale = float(spectrum.gamma_scale)
    flat = vectors.reshape(-1, 3)
    radii = np.linalg.norm(flat, axis=1)
    g = np.empty_like(radii)
    gp = np.empty_like(radii)
    gpp = np.empty_like(radii)
    gppp = np.empty_like(radii) if derivative_order == 4 else None
    gpppp = np.empty_like(radii) if derivative_order == 4 else None

    # Direct complex formulas suffer cancellation at the origin.  A short
    # even-power series is both faster and accurate in this small-r regime.
    small = radii * spectrum.mean_k < 5.0e-2
    if np.any(small):
        rs = radii[small]
        radial_derivatives = []
        for order in range(5 if derivative_order == 4 else 3):
            values = np.zeros_like(rs)
            for power in range((order + 1) // 2, 7):
                exponent = 2 * power - order
                coefficient = (
                    (-1.0) ** power
                    * _gamma_radial_moment(shape, scale, 2 * power)
                    / ((2 * power + 1) * math.factorial(exponent))
                )
                values += coefficient * rs**exponent
            radial_derivatives.append(values)
        g[small], gp[small], gpp[small] = radial_derivatives[:3]
        if derivative_order == 4:
            gppp[small], gpppp[small] = radial_derivatives[3:]

    large = ~small
    if np.any(large):
        rl = radii[large]
        denominator = 1.0 - 1j * scale * rl
        moments = [
            denominator ** (-(shape - 1.0)) / ((shape - 1.0) * scale),
            denominator ** (-shape),
            shape * scale * denominator ** (-(shape + 1.0)),
            shape * (shape + 1.0) * scale**2 * denominator ** (-(shape + 2.0)),
            shape
            * (shape + 1.0)
            * (shape + 2.0)
            * scale**3
            * denominator ** (-(shape + 3.0)),
        ]
        radial_derivatives = []
        for order in range(5 if derivative_order == 4 else 3):
            derivative = np.zeros_like(rl, dtype=complex)
            for index in range(order + 1):
                derivative += (
                    math.factorial(order)
                    * (-1.0) ** (order - index)
                    * (1j**index)
                    * moments[index]
                    / (math.factorial(index) * rl ** (order - index + 1))
                )
            radial_derivatives.append(np.imag(derivative))
        g[large], gp[large], gpp[large] = radial_derivatives[:3]
        if derivative_order == 4:
            gppp[large], gpppp[large] = radial_derivatives[3:]

    mean_k2 = _gamma_radial_moment(shape, scale, 2)
    gradient_covariance = (mean_k2 / 3.0) * np.eye(3)
    gradient = np.zeros_like(flat)
    hessian = np.empty((flat.shape[0], 3, 3), dtype=float)
    third = (
        np.empty((flat.shape[0], 3, 3, 3), dtype=float)
        if derivative_order == 4
        else None
    )
    fourth = (
        np.empty((flat.shape[0], 3, 3, 3, 3), dtype=float)
        if derivative_order == 4
        else None
    )
    identity = np.eye(3)
    delta_fourth = (
        np.einsum("ij,kl->ijkl", identity, identity)
        + np.einsum("ik,jl->ijkl", identity, identity)
        + np.einsum("il,jk->ijkl", identity, identity)
    )
    for index, radius in enumerate(radii):
        if radius == 0.0:
            hessian[index] = -(mean_k2 / 3.0) * identity
            if derivative_order == 4:
                third[index] = 0.0
                fourth[index] = (
                    _gamma_radial_moment(shape, scale, 4) / 15.0
                ) * delta_fourth
        else:
            unit = flat[index] / radius
            outer = np.outer(unit, unit)
            gradient[index] = gp[index] * unit
            hessian[index] = gpp[index] * outer + (gp[index] / radius) * (identity - outer)
            if derivative_order == 4:
                c3 = gpp[index] / radius - gp[index] / radius**2
                d3 = (
                    gppp[index]
                    - 3.0 * gpp[index] / radius
                    + 3.0 * gp[index] / radius**2
                )
                third[index] = (
                    c3
                    * (
                        np.einsum("ij,k->ijk", identity, unit)
                        + np.einsum("ik,j->ijk", identity, unit)
                        + np.einsum("jk,i->ijk", identity, unit)
                    )
                    + d3 * np.einsum("i,j,k->ijk", unit, unit, unit)
                )
                e4 = gpp[index] / radius**2 - gp[index] / radius**3
                f4 = (
                    gppp[index] / radius
                    - 3.0 * gpp[index] / radius**2
                    + 3.0 * gp[index] / radius**3
                )
                g4 = (
                    gpppp[index]
                    - 6.0 * gppp[index] / radius
                    + 15.0 * gpp[index] / radius**2
                    - 15.0 * gp[index] / radius**3
                )
                delta_unit = (
                    np.einsum("ij,k,l->ijkl", identity, unit, unit)
                    + np.einsum("ik,j,l->ijkl", identity, unit, unit)
                    + np.einsum("il,j,k->ijkl", identity, unit, unit)
                    + np.einsum("jk,i,l->ijkl", identity, unit, unit)
                    + np.einsum("jl,i,k->ijkl", identity, unit, unit)
                    + np.einsum("kl,i,j->ijkl", identity, unit, unit)
                )
                fourth[index] = (
                    e4 * delta_fourth
                    + f4 * delta_unit
                    + g4 * np.einsum("i,j,k,l->ijkl", unit, unit, unit, unit)
                )

    leading_shape = vectors.shape[:-1]
    hessian_covariance = None
    if derivative_order == 4:
        hessian_covariance = (
            _gamma_radial_moment(shape, scale, 4) / 15.0
        ) * delta_fourth
    return CovarianceResult(
        vectors.copy(),
        g.reshape(leading_shape),
        gradient.reshape(leading_shape + (3,)),
        hessian.reshape(leading_shape + (3, 3)),
        gradient_covariance,
        0.0,
        int(n_u),
        int(n_phi),
        None if third is None else third.reshape(leading_shape + (3, 3, 3)),
        None if fourth is None else fourth.reshape(leading_shape + (3, 3, 3, 3)),
        hessian_covariance,
    )


def evaluate_covariance(
    r_vectors: ArrayLike,
    spectrum: RadialSpectrum,
    *,
    gamma: float = DEFAULT_GAMMA,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    angular_quadrature: AngularQuadrature | None = None,
    point_chunk_size: int = 32,
    derivative_order: int = 2,
) -> CovarianceResult:
    """Evaluate ``g`` and spatial derivatives by spectral quadrature.

    ``r_vectors`` has final dimension three.  The output retains all leading
    dimensions.  Derivatives are with respect to the separation vector.
    ``derivative_order=4`` additionally returns the third and fourth
    derivatives required to condition endpoint gradients and Hessians.
    """

    vectors = np.asarray(r_vectors, dtype=float)
    if vectors.shape == (3,):
        vectors = vectors[None, :]
    if vectors.ndim < 2 or vectors.shape[-1] != 3 or np.any(~np.isfinite(vectors)):
        raise ValueError("r_vectors must be finite with final dimension three.")
    leading_shape = vectors.shape[:-1]
    flat_vectors = vectors.reshape(-1, 3)
    derivative_order = int(derivative_order)
    if derivative_order not in (2, 4):
        raise ValueError("derivative_order must be 2 or 4.")
    if (
        np.isclose(float(gamma), 0.0)
        and spectrum.gamma_shape is not None
        and spectrum.gamma_scale is not None
    ):
        if angular_quadrature is not None and not np.isclose(angular_quadrature.gamma, 0.0):
            raise ValueError("gamma must match angular_quadrature.gamma.")
        return _evaluate_isotropic_gamma_covariance(
            vectors,
            spectrum,
            n_u=n_u if angular_quadrature is None else angular_quadrature.n_u,
            n_phi=n_phi if angular_quadrature is None else angular_quadrature.n_phi,
            derivative_order=derivative_order,
        )
    if angular_quadrature is None:
        angular_quadrature = make_angular_quadrature(gamma, n_u=n_u, n_phi=n_phi)
    elif not np.isclose(float(gamma), angular_quadrature.gamma):
        raise ValueError("gamma must match angular_quadrature.gamma.")
    directions = angular_quadrature.directions
    angular_weights = angular_quadrature.weights
    angular_second_moment = np.einsum(
        "m,mi,mj->ij", angular_weights, directions, directions, optimize=True
    )
    angular_fourth_moment = None
    if derivative_order == 4:
        angular_fourth_moment = np.einsum(
            "m,mi,mj,mk,ml->ijkl",
            angular_weights,
            directions,
            directions,
            directions,
            directions,
            optimize=True,
        )
    radial_second_moment = spectrum.mean_k2
    radial_fourth_moment = spectrum.mean_k4
    if spectrum.gamma_shape is not None and spectrum.gamma_scale is not None:
        radial_second_moment = (
            spectrum.gamma_shape
            * (spectrum.gamma_shape + 1.0)
            * spectrum.gamma_scale**2
        )
        radial_fourth_moment = _gamma_radial_moment(
            spectrum.gamma_shape, spectrum.gamma_scale, 4
        )
    gradient_covariance = radial_second_moment * angular_second_moment
    hessian_covariance = None
    if derivative_order == 4:
        hessian_covariance = radial_fourth_moment * angular_fourth_moment
    g = np.empty(flat_vectors.shape[0], dtype=float)
    gradient = np.empty((flat_vectors.shape[0], 3), dtype=float)
    hessian = np.empty((flat_vectors.shape[0], 3, 3), dtype=float)
    third_derivative = None
    fourth_derivative = None
    if derivative_order == 4:
        third_derivative = np.empty((flat_vectors.shape[0], 3, 3, 3), dtype=float)
        fourth_derivative = np.empty((flat_vectors.shape[0], 3, 3, 3, 3), dtype=float)
    chunk = max(1, int(point_chunk_size))
    if spectrum.gamma_shape is not None and spectrum.gamma_scale is not None:
        # For a gamma radial density, integrate k analytically.  This avoids
        # interpreting radial quadrature nodes as discrete waves at very long
        # separations.  E[k^n exp(i k t)] is a shifted gamma characteristic
        # function, leaving only the configured angular quadrature numerical.
        shape_parameter = spectrum.gamma_shape
        scale_parameter = spectrum.gamma_scale
        first_prefactor = shape_parameter * scale_parameter
        second_prefactor = shape_parameter * (shape_parameter + 1.0) * scale_parameter**2
        third_prefactor = (
            shape_parameter
            * (shape_parameter + 1.0)
            * (shape_parameter + 2.0)
            * scale_parameter**3
        )
        fourth_prefactor = (
            shape_parameter
            * (shape_parameter + 1.0)
            * (shape_parameter + 2.0)
            * (shape_parameter + 3.0)
            * scale_parameter**4
        )
        for start in range(0, flat_vectors.shape[0], chunk):
            stop = min(start + chunk, flat_vectors.shape[0])
            projection = flat_vectors[start:stop] @ directions.T
            denominator = 1.0 - 1j * scale_parameter * projection
            moment0 = denominator ** (-shape_parameter)
            moment1 = first_prefactor * denominator ** (-(shape_parameter + 1.0))
            moment2 = second_prefactor * denominator ** (-(shape_parameter + 2.0))
            g[start:stop] = np.real(moment0) @ angular_weights
            gradient[start:stop] = -(
                np.imag(moment1) * angular_weights[None, :]
            ) @ directions
            hessian[start:stop] = -np.einsum(
                "pm,mi,mj->pij",
                np.real(moment2) * angular_weights[None, :],
                directions,
                directions,
                optimize=True,
            )
            if derivative_order == 4:
                moment3 = third_prefactor * denominator ** (-(shape_parameter + 3.0))
                moment4 = fourth_prefactor * denominator ** (-(shape_parameter + 4.0))
                third_derivative[start:stop] = np.einsum(
                    "pm,mi,mj,mk->pijk",
                    np.imag(moment3) * angular_weights[None, :],
                    directions,
                    directions,
                    directions,
                    optimize=True,
                )
                fourth_derivative[start:stop] = np.einsum(
                    "pm,mi,mj,mk,ml->pijkl",
                    np.real(moment4) * angular_weights[None, :],
                    directions,
                    directions,
                    directions,
                    directions,
                    optimize=True,
                )
    else:
        wavevectors, spectral_weights = _spectral_quadrature(spectrum, angular_quadrature)
        for start in range(0, flat_vectors.shape[0], chunk):
            stop = min(start + chunk, flat_vectors.shape[0])
            phase = flat_vectors[start:stop] @ wavevectors.T
            cosine = np.cos(phase)
            sine = np.sin(phase)
            weighted_cosine = cosine * spectral_weights[None, :]
            g[start:stop] = np.sum(weighted_cosine, axis=1)
            gradient[start:stop] = -(sine * spectral_weights[None, :]) @ wavevectors
            hessian[start:stop] = -np.einsum(
                "pm,mi,mj->pij", weighted_cosine, wavevectors, wavevectors, optimize=True
            )
            if derivative_order == 4:
                weighted_sine = sine * spectral_weights[None, :]
                third_derivative[start:stop] = np.einsum(
                    "pm,mi,mj,mk->pijk",
                    weighted_sine,
                    wavevectors,
                    wavevectors,
                    wavevectors,
                    optimize=True,
                )
                fourth_derivative[start:stop] = np.einsum(
                    "pm,mi,mj,mk,ml->pijkl",
                    weighted_cosine,
                    wavevectors,
                    wavevectors,
                    wavevectors,
                    wavevectors,
                    optimize=True,
                )
    return CovarianceResult(
        vectors.reshape(leading_shape + (3,)),
        g.reshape(leading_shape),
        gradient.reshape(leading_shape + (3,)),
        hessian.reshape(leading_shape + (3, 3)),
        0.5 * (gradient_covariance + gradient_covariance.T),
        angular_quadrature.gamma,
        angular_quadrature.n_u,
        angular_quadrature.n_phi,
        None if third_derivative is None else third_derivative.reshape(leading_shape + (3, 3, 3)),
        None if fourth_derivative is None else fourth_derivative.reshape(leading_shape + (3, 3, 3, 3)),
        None if hessian_covariance is None else np.asarray(hessian_covariance, dtype=float),
    )


def conditional_gradient_covariance(
    g: float,
    gradient: ArrayLike,
    hessian: ArrayLike,
    gradient_covariance: ArrayLike,
) -> np.ndarray:
    """Return Cov[(grad psi_0, grad psi_r) | psi_0=psi_r=0]."""

    g = float(g)
    d = np.asarray(gradient, dtype=float)
    h = np.asarray(hessian, dtype=float)
    a = np.asarray(gradient_covariance, dtype=float)
    if d.shape != (3,) or h.shape != (3, 3) or a.shape != (3, 3):
        raise ValueError("Expected gradient (3,), Hessian (3,3), and gradient covariance (3,3).")
    denominator = max(1.0 - g * g, np.finfo(float).tiny)
    endpoint = a - np.outer(d, d) / denominator
    cross = -h - g * np.outer(d, d) / denominator
    sigma = np.block([[endpoint, cross], [cross.T, endpoint]])
    return 0.5 * (sigma + sigma.T)


_HESSIAN_COMPONENTS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _compact_hessian(tensor: np.ndarray) -> np.ndarray:
    values = np.asarray(tensor, dtype=float)
    return np.stack([values[..., i, j] for i, j in _HESSIAN_COMPONENTS], axis=-1)


def _expand_hessian(components: np.ndarray) -> np.ndarray:
    values = np.asarray(components, dtype=float)
    if values.shape[-1] != 6:
        raise ValueError("Hessian components must have final dimension six.")
    output = np.zeros(values.shape[:-1] + (3, 3), dtype=float)
    for index, (i, j) in enumerate(_HESSIAN_COMPONENTS):
        output[..., i, j] = values[..., index]
        output[..., j, i] = values[..., index]
    return output


def one_point_gradient_hessian_covariance(
    gradient_covariance: ArrayLike,
    hessian_covariance: ArrayLike,
) -> np.ndarray:
    """Return ``Cov[(grad psi, Hess psi) | psi=0]`` in 3+6 coordinates."""

    gradient_covariance = np.asarray(gradient_covariance, dtype=float)
    hessian_covariance = np.asarray(hessian_covariance, dtype=float)
    if gradient_covariance.shape != (3, 3) or hessian_covariance.shape != (3, 3, 3, 3):
        raise ValueError("Expected gradient covariance (3,3) and Hessian covariance (3,3,3,3).")
    hessian_block = np.empty((6, 6), dtype=float)
    for a, (i, j) in enumerate(_HESSIAN_COMPONENTS):
        for b, (k, l) in enumerate(_HESSIAN_COMPONENTS):
            hessian_block[a, b] = hessian_covariance[i, j, k, l]
    unconditional = np.zeros((9, 9), dtype=float)
    unconditional[:3, :3] = gradient_covariance
    unconditional[3:, 3:] = hessian_block
    field_cross = np.concatenate((np.zeros(3), _compact_hessian(-gradient_covariance)))
    conditional = unconditional - np.outer(field_cross, field_cross)
    return 0.5 * (conditional + conditional.T)


def conditional_gradient_hessian_covariance(
    g: float,
    gradient: ArrayLike,
    hessian: ArrayLike,
    third_derivative: ArrayLike,
    fourth_derivative: ArrayLike,
    gradient_covariance: ArrayLike,
    hessian_covariance: ArrayLike,
) -> np.ndarray:
    """Return the conditioned 18-D endpoint gradient--Hessian covariance.

    Each endpoint uses coordinates ``(grad_x, grad_y, grad_z, H_xx, H_yy,
    H_zz, H_xy, H_xz, H_yz)``.  Conditioning is on both field values being
    zero; the returned law therefore supplies all geometry required by the
    two-point Kac--Rice expectation.
    """

    g = float(g)
    d1 = np.asarray(gradient, dtype=float)
    d2 = np.asarray(hessian, dtype=float)
    d3 = np.asarray(third_derivative, dtype=float)
    d4 = np.asarray(fourth_derivative, dtype=float)
    grad0 = np.asarray(gradient_covariance, dtype=float)
    hess0 = np.asarray(hessian_covariance, dtype=float)
    if d1.shape != (3,) or d2.shape != (3, 3) or d3.shape != (3, 3, 3):
        raise ValueError("Separation derivatives have incompatible shapes.")
    if d4.shape != (3, 3, 3, 3) or grad0.shape != (3, 3) or hess0.shape != (3, 3, 3, 3):
        raise ValueError("Fourth-order or origin covariance has an incompatible shape.")

    endpoint = np.zeros((9, 9), dtype=float)
    endpoint[:3, :3] = grad0
    for a, (i, j) in enumerate(_HESSIAN_COMPONENTS):
        for b, (k, l) in enumerate(_HESSIAN_COMPONENTS):
            endpoint[3 + a, 3 + b] = hess0[i, j, k, l]

    cross = np.zeros((9, 9), dtype=float)
    cross[:3, :3] = -d2
    for i in range(3):
        for b, (j, k) in enumerate(_HESSIAN_COMPONENTS):
            cross[i, 3 + b] = -d3[i, j, k]
            cross[3 + b, i] = d3[j, k, i]
    for a, (i, j) in enumerate(_HESSIAN_COMPONENTS):
        for b, (k, l) in enumerate(_HESSIAN_COMPONENTS):
            cross[3 + a, 3 + b] = d4[i, j, k, l]
    unconditional = np.block([[endpoint, cross], [cross.T, endpoint]])

    same_hessian_field = _compact_hessian(-grad0)
    separated_hessian_field = _compact_hessian(d2)
    field_cross = np.zeros((18, 2), dtype=float)
    field_cross[:3, 1] = -d1
    field_cross[3:9, 0] = same_hessian_field
    field_cross[3:9, 1] = separated_hessian_field
    field_cross[9:12, 0] = d1
    field_cross[12:18, 0] = separated_hessian_field
    field_cross[12:18, 1] = same_hessian_field
    denominator = max(1.0 - g * g, np.finfo(float).tiny)
    inverse_field = np.array([[1.0, -g], [-g, 1.0]], dtype=float) / denominator
    conditional = unconditional - field_cross @ inverse_field @ field_cross.T
    return 0.5 * (conditional + conditional.T)


def implicit_surface_geometry(
    gradients: ArrayLike,
    hessians: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return normals, mean curvature, Gaussian curvature, and ``max|k_i|``.

    The sign convention uses the shape operator ``-P Hess(psi) P/|grad psi|``
    so its parallel-surface Jacobian is ``1 - 2 H s + K s**2``.
    """

    gradients = np.asarray(gradients, dtype=float)
    hessians = np.asarray(hessians, dtype=float)
    if gradients.ndim != 2 or gradients.shape[1] != 3:
        raise ValueError("gradients must have shape (n,3).")
    if hessians.shape != (gradients.shape[0], 3, 3):
        raise ValueError("hessians must have shape (n,3,3).")
    norms = np.linalg.norm(gradients, axis=1)
    scale = max(float(np.sqrt(np.mean(norms**2))), 1.0)
    safe_norms = np.maximum(norms, np.finfo(float).eps * scale)
    normals = gradients / safe_norms[:, None]
    normal_hessian_normal = np.einsum(
        "ni,nij,nj->n", normals, hessians, normals, optimize=True
    )
    mean_curvature = -0.5 * (np.trace(hessians, axis1=1, axis2=2) - normal_hessian_normal) / safe_norms

    a = hessians
    cofactors = np.empty_like(a)
    cofactors[:, 0, 0] = a[:, 1, 1] * a[:, 2, 2] - a[:, 1, 2] * a[:, 2, 1]
    cofactors[:, 1, 1] = a[:, 0, 0] * a[:, 2, 2] - a[:, 0, 2] * a[:, 2, 0]
    cofactors[:, 2, 2] = a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]
    cofactors[:, 0, 1] = cofactors[:, 1, 0] = a[:, 0, 2] * a[:, 2, 1] - a[:, 0, 1] * a[:, 2, 2]
    cofactors[:, 0, 2] = cofactors[:, 2, 0] = a[:, 0, 1] * a[:, 1, 2] - a[:, 0, 2] * a[:, 1, 1]
    cofactors[:, 1, 2] = cofactors[:, 2, 1] = a[:, 1, 0] * a[:, 0, 2] - a[:, 0, 0] * a[:, 1, 2]
    gaussian_curvature = np.einsum(
        "ni,nij,nj->n", normals, cofactors, normals, optimize=True
    ) / safe_norms**2
    discriminant = np.sqrt(np.maximum(mean_curvature**2 - gaussian_curvature, 0.0))
    maximum_principal_curvature = np.maximum(
        np.abs(mean_curvature + discriminant),
        np.abs(mean_curvature - discriminant),
    )
    return normals, mean_curvature, gaussian_curvature, maximum_principal_curvature


def _thickness_kernels(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    sinc = np.empty_like(x)
    first = np.empty_like(x)
    second = np.empty_like(x)
    small = np.abs(x) < 1.0e-3
    xs = x[small]
    x2 = xs * xs
    sinc[small] = 1.0 - x2 / 6.0 + x2**2 / 120.0 - x2**3 / 5040.0
    first[small] = xs / 3.0 - xs * x2 / 30.0 + xs * x2**2 / 840.0
    second[small] = 1.0 / 3.0 - x2 / 10.0 + x2**2 / 168.0 - x2**3 / 6480.0
    large = ~small
    xl = x[large]
    sinc[large] = np.sin(xl) / xl
    first[large] = (np.sin(xl) - xl * np.cos(xl)) / xl**2
    second[large] = (
        np.sin(xl) / xl + 2.0 * np.cos(xl) / xl**2 - 2.0 * np.sin(xl) / xl**3
    )
    return sinc, first, second


@lru_cache(maxsize=8)
def _normalized_legendre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache normalized normal-coordinate Gauss--Legendre rules."""

    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return nodes, 0.5 * weights


def planar_slab_form_factor(
    q_values: ArrayLike,
    physical_thickness: float,
) -> np.ndarray:
    """Return the normalized flat-slab intensity form factor.

    This is the decoupled reference ``P(Q)=sinc(Q*d_z/2)**2`` for scattering
    normal to a planar layer of thickness ``d_z``.  It deliberately excludes
    surface-normal, curvature, and positional correlations retained by the
    conditional finite-thickness estimator.
    """

    q_values = np.asarray(q_values, dtype=float)
    thickness = float(physical_thickness)
    if np.any(q_values < 0.0):
        raise ValueError("q_values must be nonnegative.")
    if thickness < 0.0:
        raise ValueError("physical_thickness must be nonnegative.")
    return np.sinc(0.5 * thickness * q_values / np.pi) ** 2


def finite_thickness_factor(
    q_vectors: ArrayLike,
    normals: ArrayLike,
    mean_curvature: ArrayLike,
    gaussian_curvature: ArrayLike,
    physical_thickness: float,
) -> np.ndarray:
    """Evaluate the analytical normalized local thickness factor ``F(Q)``."""

    q_vectors = np.asarray(q_vectors, dtype=float)
    normals = np.asarray(normals, dtype=float)
    mean_curvature = np.asarray(mean_curvature, dtype=float)
    gaussian_curvature = np.asarray(gaussian_curvature, dtype=float)
    thickness = float(physical_thickness)
    if q_vectors.ndim == 1:
        q_vectors = q_vectors[None, :]
    if q_vectors.ndim != 2 or q_vectors.shape[1] != 3:
        raise ValueError("q_vectors must have shape (n_q,3).")
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals must have shape (n_sample,3).")
    if mean_curvature.shape != (normals.shape[0],) or gaussian_curvature.shape != (normals.shape[0],):
        raise ValueError("Curvature arrays must match the number of normals.")
    if thickness < 0.0:
        raise ValueError("physical_thickness must be nonnegative.")
    if thickness == 0.0:
        return np.ones((normals.shape[0], q_vectors.shape[0]), dtype=complex)
    projected_q = normals @ q_vectors.T
    x = 0.5 * thickness * projected_q
    sinc, first, second = _thickness_kernels(x)
    return (
        sinc
        - 1j * thickness * mean_curvature[:, None] * first
        + 0.25 * thickness**2 * gaussian_curvature[:, None] * second
    )


def powder_thickness_kernel(
    q_values: ArrayLike,
    separation_vector: ArrayLike,
    normals0: ArrayLike,
    mean_curvature0: ArrayLike,
    gaussian_curvature0: ArrayLike,
    normals1: ArrayLike,
    mean_curvature1: ArrayLike,
    gaussian_curvature1: ArrayLike,
    physical_thickness: float,
    *,
    n_s: int = 4,
) -> np.ndarray:
    """Powder-average the product of two local thickness amplitudes.

    The wavevector-direction integral is performed analytically as
    ``j0(Q*|r+s0*n0-s1*n1|)``.  Only the two bounded normal-coordinate
    integrals remain; product Gauss--Legendre quadrature evaluates them
    without the large-``Qr`` angular aliasing of a direct sphere rule.
    """

    q_values = np.asarray(q_values, dtype=float)
    separation = np.asarray(separation_vector, dtype=float)
    normals0 = np.asarray(normals0, dtype=float)
    normals1 = np.asarray(normals1, dtype=float)
    mean0 = np.asarray(mean_curvature0, dtype=float)
    mean1 = np.asarray(mean_curvature1, dtype=float)
    gaussian0 = np.asarray(gaussian_curvature0, dtype=float)
    gaussian1 = np.asarray(gaussian_curvature1, dtype=float)
    physical_thickness = float(physical_thickness)
    n_s = int(n_s)
    if q_values.ndim != 1 or np.any(q_values < 0.0):
        raise ValueError("q_values must be a nonnegative one-dimensional array.")
    if separation.shape != (3,):
        raise ValueError("separation_vector must have shape (3,).")
    if normals0.shape != normals1.shape or normals0.ndim != 2 or normals0.shape[1] != 3:
        raise ValueError("Endpoint normals must have matching shape (n_sample,3).")
    expected = (normals0.shape[0],)
    if any(values.shape != expected for values in (mean0, mean1, gaussian0, gaussian1)):
        raise ValueError("Curvature arrays must match the endpoint normals.")
    if physical_thickness < 0.0 or n_s < 2:
        raise ValueError("Require nonnegative physical_thickness and n_s >= 2.")
    radius = float(np.linalg.norm(separation))
    base = np.sinc(q_values * radius / np.pi)
    if physical_thickness == 0.0:
        return np.broadcast_to(base, (normals0.shape[0], q_values.size)).copy()
    nodes, normalized_weights = _normalized_legendre_rule(n_s)
    offsets = 0.5 * physical_thickness * nodes
    output = np.zeros((normals0.shape[0], q_values.size), dtype=float)
    for index0, offset0 in enumerate(offsets):
        jacobian0 = 1.0 - 2.0 * mean0 * offset0 + gaussian0 * offset0**2
        displaced0 = separation[None, :] + offset0 * normals0
        for index1, offset1 in enumerate(offsets):
            jacobian1 = 1.0 - 2.0 * mean1 * offset1 + gaussian1 * offset1**2
            displaced = displaced0 - offset1 * normals1
            displaced_radius = np.linalg.norm(displaced, axis=1)
            output += (
                normalized_weights[index0]
                * normalized_weights[index1]
                * (jacobian0 * jacobian1)[:, None]
                * np.sinc(displaced_radius[:, None] * q_values[None, :] / np.pi)
            )
    return output


def thickness_legendre_kernel(
    q_values: ArrayLike,
    separation_vector: ArrayLike,
    normals0: ArrayLike,
    mean_curvature0: ArrayLike,
    gaussian_curvature0: ArrayLike,
    normals1: ArrayLike,
    mean_curvature1: ArrayLike,
    gaussian_curvature1: ArrayLike,
    physical_thickness: float,
    ell: ArrayLike,
    *,
    n_s: int = 4,
) -> np.ndarray:
    """Project the correlated tubular kernel onto detector Legendre modes.

    For a displaced endpoint pair
    ``d=r+s0*n0-s1*n1``, the wavevector-direction projection is analytical,

    ``(2*l+1) i**l j_l(Q*|d|) P_l(d_z/|d|)``.

    Only even ``l`` are accepted, so the returned kernel is real.  The two
    bounded normal-coordinate integrals retain both curvature Jacobians and
    are evaluated with the same Gauss--Legendre convention as
    :func:`powder_thickness_kernel`.  The result has shape
    ``(n_sample, n_ell, n_q)``; its ``ell=0`` slice is exactly the powder
    kernel.
    """

    q_values = np.asarray(q_values, dtype=float)
    separation = np.asarray(separation_vector, dtype=float)
    normals0 = np.asarray(normals0, dtype=float)
    normals1 = np.asarray(normals1, dtype=float)
    mean0 = np.asarray(mean_curvature0, dtype=float)
    mean1 = np.asarray(mean_curvature1, dtype=float)
    gaussian0 = np.asarray(gaussian_curvature0, dtype=float)
    gaussian1 = np.asarray(gaussian_curvature1, dtype=float)
    ell_values = np.asarray(ell, dtype=int)
    physical_thickness = float(physical_thickness)
    n_s = int(n_s)
    if q_values.ndim != 1 or np.any(q_values < 0.0):
        raise ValueError("q_values must be a nonnegative one-dimensional array.")
    if separation.shape != (3,):
        raise ValueError("separation_vector must have shape (3,).")
    if normals0.shape != normals1.shape or normals0.ndim != 2 or normals0.shape[1] != 3:
        raise ValueError("Endpoint normals must have matching shape (n_sample,3).")
    expected = (normals0.shape[0],)
    if any(values.shape != expected for values in (mean0, mean1, gaussian0, gaussian1)):
        raise ValueError("Curvature arrays must match the endpoint normals.")
    if ell_values.ndim != 1 or ell_values.size == 0:
        raise ValueError("ell must be a nonempty one-dimensional array.")
    if np.any(ell_values < 0) or np.any(ell_values % 2) or np.unique(ell_values).size != ell_values.size:
        raise ValueError("ell must contain distinct nonnegative even orders.")
    if physical_thickness < 0.0 or n_s < 2:
        raise ValueError("Require nonnegative physical_thickness and n_s >= 2.")

    def projected(displaced: np.ndarray) -> np.ndarray:
        radius = np.linalg.norm(displaced, axis=1)
        safe_radius = np.maximum(radius, np.finfo(float).tiny)
        cosine = displaced[:, 2] / safe_radius
        values = np.empty(
            (displaced.shape[0], ell_values.size, q_values.size), dtype=float
        )
        qr = radius[:, None] * q_values[None, :]
        for order_index, order in enumerate(ell_values):
            values[:, order_index, :] = (
                (2 * order + 1)
                * (-1.0) ** (order // 2)
                * eval_legendre(int(order), cosine)[:, None]
                * spherical_jn(int(order), qr)
            )
        return values

    if physical_thickness == 0.0:
        base = projected(np.broadcast_to(separation, normals0.shape))
        return base
    nodes, normalized_weights = _normalized_legendre_rule(n_s)
    offsets = 0.5 * physical_thickness * nodes
    output = np.zeros(
        (normals0.shape[0], ell_values.size, q_values.size), dtype=float
    )
    for index0, offset0 in enumerate(offsets):
        jacobian0 = 1.0 - 2.0 * mean0 * offset0 + gaussian0 * offset0**2
        displaced0 = separation[None, :] + offset0 * normals0
        for index1, offset1 in enumerate(offsets):
            jacobian1 = 1.0 - 2.0 * mean1 * offset1 + gaussian1 * offset1**2
            displaced = displaced0 - offset1 * normals1
            output += (
                normalized_weights[index0]
                * normalized_weights[index1]
                * (jacobian0 * jacobian1)[:, None, None]
                * projected(displaced)
            )
    return output


def directional_thickness_kernel(
    q_values: ArrayLike,
    intrinsic_mu: ArrayLike,
    separation_vector: ArrayLike,
    normals0: ArrayLike,
    mean_curvature0: ArrayLike,
    gaussian_curvature0: ArrayLike,
    normals1: ArrayLike,
    mean_curvature1: ArrayLike,
    gaussian_curvature1: ArrayLike,
    physical_thickness: float,
    *,
    n_s: int = 4,
) -> np.ndarray:
    """Direct intrinsic-angle projection of the correlated tubular kernel.

    The common azimuth of the axisymmetric endpoint geometry is integrated
    analytically.  For displaced pair vector ``d`` and ``eta=Qhat.n``, the
    positive-angle phase average is

    ``cos(Q*eta*d_z) J0(Q*sqrt(1-eta**2)*|d_perp|)``.

    The output shape is ``(n_sample,n_eta,n_q)``.
    """

    q_values = np.asarray(q_values, dtype=float)
    eta = np.asarray(intrinsic_mu, dtype=float)
    separation = np.asarray(separation_vector, dtype=float)
    normals0 = np.asarray(normals0, dtype=float)
    normals1 = np.asarray(normals1, dtype=float)
    mean0 = np.asarray(mean_curvature0, dtype=float)
    mean1 = np.asarray(mean_curvature1, dtype=float)
    gaussian0 = np.asarray(gaussian_curvature0, dtype=float)
    gaussian1 = np.asarray(gaussian_curvature1, dtype=float)
    thickness = float(physical_thickness)
    if q_values.ndim != 1 or np.any(q_values < 0.0):
        raise ValueError("q_values must be a nonnegative one-dimensional array.")
    if eta.ndim != 1 or eta.size == 0 or np.any(np.abs(eta) > 1.0):
        raise ValueError("intrinsic_mu must be a nonempty array in [-1,1].")
    if separation.shape != (3,):
        raise ValueError("separation_vector must have shape (3,).")
    if normals0.shape != normals1.shape or normals0.ndim != 2 or normals0.shape[1] != 3:
        raise ValueError("Endpoint normals must have matching shape (n_sample,3).")
    expected = (normals0.shape[0],)
    if any(values.shape != expected for values in (mean0, mean1, gaussian0, gaussian1)):
        raise ValueError("Curvature arrays must match the endpoint normals.")
    if thickness < 0.0 or int(n_s) < 2:
        raise ValueError("Require nonnegative physical_thickness and n_s >= 2.")
    eta_transverse = np.sqrt(np.maximum(0.0, 1.0 - eta**2))

    def projected(displaced: np.ndarray) -> np.ndarray:
        axial = displaced[:, 2]
        transverse_radius = np.linalg.norm(displaced[:, :2], axis=1)
        axial_phase = (
            axial[:, None, None]
            * eta[None, :, None]
            * q_values[None, None, :]
        )
        transverse_phase = (
            transverse_radius[:, None, None]
            * eta_transverse[None, :, None]
            * q_values[None, None, :]
        )
        return np.cos(axial_phase) * j0(transverse_phase)

    if thickness == 0.0:
        return projected(np.broadcast_to(separation, normals0.shape))
    nodes, normalized_weights = _normalized_legendre_rule(int(n_s))
    offsets = 0.5 * thickness * nodes
    output = np.zeros(
        (normals0.shape[0], eta.size, q_values.size), dtype=float
    )
    for index0, offset0 in enumerate(offsets):
        jacobian0 = 1.0 - 2.0 * mean0 * offset0 + gaussian0 * offset0**2
        displaced0 = separation[None, :] + offset0 * normals0
        for index1, offset1 in enumerate(offsets):
            jacobian1 = 1.0 - 2.0 * mean1 * offset1 + gaussian1 * offset1**2
            displaced = displaced0 - offset1 * normals1
            output += (
                normalized_weights[index0]
                * normalized_weights[index1]
                * (jacobian0 * jacobian1)[:, None, None]
                * projected(displaced)
            )
    return output


def _thin_thickness_kernel_second_order(
    q_values: np.ndarray,
    separation_vector: np.ndarray,
    normals0: np.ndarray,
    mean_curvature0: np.ndarray,
    gaussian_curvature0: np.ndarray,
    normals1: np.ndarray,
    mean_curvature1: np.ndarray,
    gaussian_curvature1: np.ndarray,
    physical_thickness: float,
) -> np.ndarray:
    """Return the tubular powder kernel through order ``d_z**2``.

    The expression follows by expanding ``j0(Q|r+s0*n0-s1*n1|)`` and both
    quadratic tubular Jacobians before taking the exact symmetric normal
    moments.  It is used only at small ``Q*d_z`` and avoids all displaced-point
    quadrature.  Curvature, normals, and their endpoint correlations remain
    sample-by-sample inside the conditional expectation.
    """

    q_values = np.asarray(q_values, dtype=float)
    separation = np.asarray(separation_vector, dtype=float)
    radius = float(np.linalg.norm(separation))
    radial_direction = separation / radius
    x = q_values * radius
    f = spherical_jn(0, x)
    fp = -q_values * spherical_jn(1, x)
    fpp = -(q_values**2) * spherical_jn(1, x, derivative=True)
    tangential = fp / radius
    cosine0 = normals0 @ radial_direction
    cosine1 = normals1 @ radial_direction
    curvature_term = (
        (gaussian_curvature0 + gaussian_curvature1)[:, None] * f[None, :]
    )
    mean_term = (
        -2.0 * mean_curvature0[:, None] * cosine0[:, None] * fp[None, :]
        + 2.0 * mean_curvature1[:, None] * cosine1[:, None] * fp[None, :]
    )
    normal_hessian = (
        fpp[None, :] * (cosine0[:, None] ** 2 + cosine1[:, None] ** 2)
        + tangential[None, :]
        * (2.0 - cosine0[:, None] ** 2 - cosine1[:, None] ** 2)
    )
    correction = (physical_thickness**2 / 12.0) * (
        curvature_term + mean_term + 0.5 * normal_hessian
    )
    return f[None, :] + correction


def _phase_adaptive_powder_thickness_kernel(
    q_values: np.ndarray,
    separation_vector: np.ndarray,
    normals0: np.ndarray,
    mean_curvature0: np.ndarray,
    gaussian_curvature0: np.ndarray,
    normals1: np.ndarray,
    mean_curvature1: np.ndarray,
    gaussian_curvature1: np.ndarray,
    physical_thickness: float,
    *,
    maximum_n_s: int,
    phase_switch: float,
) -> np.ndarray:
    """Use the two-point normal rule while ``Q*d_z`` is small.

    At small phase the two-point Gauss rule is used; it integrates each
    quadratic tubular Jacobian exactly at zero phase.  The higher rule is used
    only after the oscillatory phase reaches ``phase_switch``.  This keeps the
    full correlated curvature estimator while reducing displaced-radius work
    over the low-Q part of the grid.
    """

    q_values = np.asarray(q_values, dtype=float)
    maximum_n_s = int(maximum_n_s)
    if maximum_n_s <= 2 or physical_thickness == 0.0:
        return powder_thickness_kernel(
            q_values, separation_vector, normals0, mean_curvature0,
            gaussian_curvature0, normals1, mean_curvature1,
            gaussian_curvature1, physical_thickness, n_s=max(2, maximum_n_s),
        )
    low = q_values * float(physical_thickness) <= float(phase_switch)
    if np.all(low):
        return powder_thickness_kernel(
            q_values, separation_vector, normals0, mean_curvature0,
            gaussian_curvature0, normals1, mean_curvature1,
            gaussian_curvature1, physical_thickness, n_s=2,
        )
    if not np.any(low):
        return powder_thickness_kernel(
            q_values, separation_vector, normals0, mean_curvature0,
            gaussian_curvature0, normals1, mean_curvature1,
            gaussian_curvature1, physical_thickness, n_s=maximum_n_s,
        )
    output = np.empty((normals0.shape[0], q_values.size), dtype=float)
    output[:, low] = powder_thickness_kernel(
        q_values[low], separation_vector, normals0, mean_curvature0,
        gaussian_curvature0, normals1, mean_curvature1,
        gaussian_curvature1, physical_thickness, n_s=2,
    )
    output[:, ~low] = powder_thickness_kernel(
        q_values[~low], separation_vector, normals0, mean_curvature0,
        gaussian_curvature0, normals1, mean_curvature1,
        gaussian_curvature1, physical_thickness, n_s=maximum_n_s,
    )
    return output


def standard_normal_samples(
    n_samp: int,
    *,
    dimension: int = 6,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Generate common Gaussian samples for all separations."""

    method = "qmc" if use_qmc else "random"
    return _line.standard_normal_matrix(
        int(n_samp), int(dimension), sampling=method, random_seed=int(random_seed)
    )


def _covariance_factor(sigma: np.ndarray, jitter_scale: float) -> tuple[np.ndarray, float]:
    eigenvalues = np.linalg.eigvalsh(sigma)
    minimum = float(np.min(eigenvalues))
    scale = max(float(np.max(np.diag(sigma))), np.finfo(float).tiny)
    factor = _line.covariance_factor(sigma, float(jitter_scale) * scale)
    return factor, minimum


_PAIR_GRADIENT_INDICES = np.array([0, 1, 2, 9, 10, 11], dtype=int)
_PAIR_HESSIAN_INDICES = np.array(
    [3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16, 17], dtype=int
)


def _regularized_positive_covariance(
    covariance: ArrayLike,
    jitter_scale: float,
) -> tuple[np.ndarray, float]:
    """Return a strictly positive covariance and its raw minimum eigenvalue."""

    matrix = np.asarray(covariance, dtype=float)
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    minimum = float(eigenvalues[0])
    scale = max(float(np.max(np.diag(matrix))), float(np.max(np.abs(eigenvalues))), 1.0)
    floor = max(float(jitter_scale) * scale, np.finfo(float).eps * scale)
    eigenvalues = np.maximum(eigenvalues, floor)
    repaired = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (repaired + repaired.T), minimum


def _importance_normal_blocks(
    n_samp: int,
    *,
    use_qmc: bool,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return four equally sampled normal blocks for the defensive mixture."""

    n_samp = int(n_samp)
    if n_samp < 4 or n_samp % 4:
        raise ValueError("Gradient importance sampling requires n_samp divisible by four.")
    block_size = n_samp // 4
    if use_qmc:
        _line.qmc_power_from_n_samp(block_size)
    blocks = [
        standard_normal_samples(
            block_size,
            dimension=18,
            use_qmc=use_qmc,
            random_seed=int(random_seed) + 104729 * component,
        )
        for component in range(4)
    ]
    return np.vstack(blocks), np.repeat(np.arange(4, dtype=int), block_size)


def _gradient_importance_samples(
    covariance: ArrayLike,
    normal_samples: np.ndarray,
    component_indices: np.ndarray,
    *,
    importance_scale: float,
    jitter_scale: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Sample a gradient-tilted Gaussian law with exact mixture weights.

    The four equally weighted components retain the target gradient law,
    narrow endpoint 0, narrow endpoint 1, or narrow both endpoints.  Hessians
    are subsequently drawn from the exact target conditional law given the
    proposed gradients.  The returned likelihood ratio is therefore the full
    joint ratio ``p(grad,Hess)/q(grad,Hess) = p(grad)/q(grad)``.
    """

    scale = float(importance_scale)
    if not (0.0 < scale <= 1.0):
        raise ValueError("importance_scale must lie in (0, 1].")
    z = np.asarray(normal_samples, dtype=float)
    components = np.asarray(component_indices, dtype=int)
    if z.ndim != 2 or z.shape[1] != 18 or components.shape != (z.shape[0],):
        raise ValueError("Importance normal samples must have shape (n,18).")
    if np.any((components < 0) | (components > 3)):
        raise ValueError("Importance component indices must lie between zero and three.")

    target_covariance, raw_minimum = _regularized_positive_covariance(
        covariance, jitter_scale
    )
    gradient_covariance = target_covariance[
        np.ix_(_PAIR_GRADIENT_INDICES, _PAIR_GRADIENT_INDICES)
    ]
    gradient_factor = np.linalg.cholesky(gradient_covariance)
    hessian_gradient = target_covariance[
        np.ix_(_PAIR_HESSIAN_INDICES, _PAIR_GRADIENT_INDICES)
    ]
    regression = np.linalg.solve(gradient_covariance, hessian_gradient.T).T
    hessian_covariance = target_covariance[
        np.ix_(_PAIR_HESSIAN_INDICES, _PAIR_HESSIAN_INDICES)
    ] - regression @ hessian_gradient.T
    hessian_covariance, _ = _regularized_positive_covariance(
        hessian_covariance, jitter_scale
    )
    hessian_factor = np.linalg.cholesky(hessian_covariance)

    component_scales = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [scale, scale, scale, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, scale, scale, scale],
            [scale, scale, scale, scale, scale, scale],
        ],
        dtype=float,
    )
    base_gradients = z[:, :6] @ gradient_factor.T
    proposal_scales = component_scales[components]
    gradients = base_gradients * proposal_scales
    hessians = gradients @ regression.T + z[:, 6:] @ hessian_factor.T

    samples = np.empty((z.shape[0], 18), dtype=float)
    samples[:, _PAIR_GRADIENT_INDICES] = gradients
    samples[:, _PAIR_HESSIAN_INDICES] = hessians

    # Evaluate the equally weighted Gaussian mixture without forming inverse
    # covariance matrices.  A defensive target component bounds every weight
    # by four, while the three narrowed components resolve small gradients.
    whitened_target = np.linalg.solve(gradient_factor, gradients.T).T
    target_quadratic = np.einsum("ni,ni->n", whitened_target, whitened_target)
    log_determinant = 2.0 * float(np.sum(np.log(np.diag(gradient_factor))))
    normalizer = 6.0 * np.log(2.0 * np.pi) + log_determinant
    log_target = -0.5 * (target_quadratic + normalizer)
    log_components = np.empty((z.shape[0], 4), dtype=float)
    for component, proposal_scale in enumerate(component_scales):
        transformed = gradients / proposal_scale
        whitened = np.linalg.solve(gradient_factor, transformed.T).T
        quadratic = np.einsum("ni,ni->n", whitened, whitened)
        log_components[:, component] = -0.5 * (quadratic + normalizer) - float(
            np.sum(np.log(proposal_scale))
        )
    maximum_log = np.max(log_components, axis=1)
    log_mixture = maximum_log + np.log(
        np.mean(np.exp(log_components - maximum_log[:, None]), axis=1)
    )
    weights = np.exp(log_target - log_mixture)
    effective_sample_size = float(np.sum(weights) ** 2 / np.sum(weights**2))
    return (
        samples,
        weights,
        effective_sample_size,
        float(np.max(weights)),
        raw_minimum,
    )


def mean_surface_density(
    gradient_covariance: ArrayLike,
    *,
    n_samp: int = DEFAULT_N_SAMP,
    normal_samples: np.ndarray | None = None,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[float, float]:
    """Estimate the mean zero-level area density and a nominal sampling error."""

    covariance = np.asarray(gradient_covariance, dtype=float)
    if covariance.shape != (3, 3):
        raise ValueError("gradient_covariance must have shape (3,3).")
    if normal_samples is None:
        normal_samples = standard_normal_samples(
            n_samp, use_qmc=use_qmc, random_seed=random_seed
        )[:, :3]
    else:
        normal_samples = np.asarray(normal_samples, dtype=float)
        if normal_samples.ndim != 2 or normal_samples.shape[1] < 3:
            raise ValueError("normal_samples must have at least three columns.")
        normal_samples = normal_samples[:, :3]
    factor = _line.covariance_factor(covariance, 1.0e-14 * float(np.max(np.diag(covariance))))
    norms = np.linalg.norm(normal_samples @ factor.T, axis=1)
    p_zero = 1.0 / np.sqrt(2.0 * np.pi)
    estimate = p_zero * float(np.mean(norms))
    standard_error = p_zero * float(np.std(norms, ddof=1) / np.sqrt(norms.size))
    return estimate, standard_error


def mean_surface_density_quadrature(
    gradient_covariance: ArrayLike,
    *,
    n_u: int = 64,
    n_phi: int = 64,
) -> float:
    """Evaluate the mean zero-level area density by angular quadrature.

    For ``z ~ N(0, I_3)``, write ``z = R n`` with a uniform unit vector
    ``n`` and ``E[R] = 2*sqrt(2/pi)``.  Kac--Rice then reduces the mean
    density to ``(2/pi) E_n[sqrt(n.T @ G @ n)]``.  This avoids carrying a
    Monte Carlo normalization error into the large-volume transform.
    """

    covariance = np.asarray(gradient_covariance, dtype=float)
    if covariance.shape != (3, 3):
        raise ValueError("gradient_covariance must have shape (3,3).")
    angular = make_angular_quadrature(0.0, n_u=n_u, n_phi=n_phi)
    directional_variance = np.einsum(
        "ni,ij,nj->n", angular.directions, covariance, angular.directions, optimize=True
    )
    mean_scale = float(
        np.dot(angular.weights, np.sqrt(np.maximum(directional_variance, 0.0)))
    )
    return 2.0 * mean_scale / np.pi


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probability: float) -> float:
    order = np.argsort(values)
    sorted_values = np.asarray(values, dtype=float)[order]
    sorted_weights = np.asarray(weights, dtype=float)[order]
    cumulative = np.cumsum(sorted_weights)
    if cumulative[-1] <= 0.0:
        return float("nan")
    return float(np.interp(float(probability) * cumulative[-1], cumulative, sorted_values))


def _curvature_diagnostics(
    gradient_norms: np.ndarray,
    mean_curvature: np.ndarray,
    gaussian_curvature: np.ndarray,
    maximum_principal_curvature: np.ndarray,
    physical_thickness: float,
) -> CurvatureDiagnostics:
    weights = np.asarray(gradient_norms, dtype=float)
    normalization = max(float(np.sum(weights)), np.finfo(float).tiny)
    tube_ratio = 0.5 * float(physical_thickness) * maximum_principal_curvature
    return CurvatureDiagnostics(
        float(np.sqrt(np.dot(weights, mean_curvature**2) / normalization)),
        float(np.dot(weights, gaussian_curvature) / normalization),
        float(np.sqrt(np.dot(weights, maximum_principal_curvature**2) / normalization)),
        float(np.dot(weights, tube_ratio) / normalization),
        _weighted_quantile(tube_ratio, weights, 0.95),
        float(np.dot(weights, tube_ratio >= 1.0) / normalization),
    )


def isotropic_interphase_volume_fraction(
    spectrum: RadialSpectrum,
    thickness: float,
) -> float:
    """Return the curvature-corrected isotropic small-thickness expression."""

    thickness = float(thickness)
    if thickness < 0.0:
        raise ValueError("thickness must be nonnegative.")
    mu2 = spectrum.mean_k2
    physical_thickness = thickness * np.pi / np.sqrt(mu2)
    return float(
        2.0
        * physical_thickness
        / np.pi
        * np.sqrt(mu2 / 3.0)
        * (1.0 - mu2 * physical_thickness**2 / 72.0)
    )


def mean_interphase_statistics(
    spectrum: RadialSpectrum,
    thickness: float = 0.0,
    *,
    gamma: float = DEFAULT_GAMMA,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_samp: int = DEFAULT_N_SAMP,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    jitter_scale: float = 1.0e-12,
) -> InterphaseStatistics:
    """Estimate volume fraction and curvature diagnostics from the 9-D law.

    The thickness is ``d_z / (pi/k_rms)``.  The returned volume fraction uses
    the local tubular Jacobian exactly through order ``s**2``; it does not
    contain a self-avoidance or overlap correction.
    """

    thickness = float(thickness)
    if thickness < 0.0:
        raise ValueError("thickness must be nonnegative.")
    physical_thickness = thickness * np.pi / np.sqrt(spectrum.mean_k2)
    origin = evaluate_covariance(
        np.zeros((1, 3)),
        spectrum,
        gamma=gamma,
        n_u=n_u,
        n_phi=n_phi,
        derivative_order=4,
    )
    one_covariance = one_point_gradient_hessian_covariance(
        origin.gradient_covariance, origin.hessian_covariance
    )
    factor, _ = _covariance_factor(one_covariance, jitter_scale)
    normals = standard_normal_samples(
        n_samp,
        dimension=9,
        use_qmc=use_qmc,
        random_seed=random_seed,
    )
    samples = normals @ factor.T
    gradients = samples[:, :3]
    hessians = _expand_hessian(samples[:, 3:])
    gradient_norms = np.linalg.norm(gradients, axis=1)
    _, mean_curvature, gaussian_curvature, maximum_principal_curvature = (
        implicit_surface_geometry(gradients, hessians)
    )
    local_weight = gradient_norms * (1.0 + gaussian_curvature * physical_thickness**2 / 12.0)
    p_zero = 1.0 / np.sqrt(2.0 * np.pi)
    normalized_density = p_zero * float(np.mean(local_weight))
    normalized_density_se = p_zero * float(
        np.std(local_weight, ddof=1) / np.sqrt(local_weight.size)
    )
    surface_density = mean_surface_density_quadrature(origin.gradient_covariance)
    diagnostics = _curvature_diagnostics(
        gradient_norms,
        mean_curvature,
        gaussian_curvature,
        maximum_principal_curvature,
        physical_thickness,
    )
    return InterphaseStatistics(
        thickness,
        physical_thickness,
        normalized_density,
        normalized_density_se,
        physical_thickness * normalized_density,
        physical_thickness * normalized_density_se,
        surface_density,
        diagnostics,
    )


def mean_interphase_statistics_series(
    spectrum: RadialSpectrum,
    thickness_values: Sequence[float],
    *,
    gamma: float = DEFAULT_GAMMA,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_samp: int = DEFAULT_N_SAMP,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    jitter_scale: float = 1.0e-12,
) -> list[InterphaseStatistics]:
    """Evaluate several thicknesses using one shared 9-D geometry sample."""

    requested = np.asarray(thickness_values, dtype=float)
    if requested.ndim != 1 or requested.size == 0 or np.any(requested < 0.0):
        raise ValueError("thickness_values must be a nonempty nonnegative sequence.")
    origin = evaluate_covariance(
        np.zeros((1, 3)),
        spectrum,
        gamma=gamma,
        n_u=n_u,
        n_phi=n_phi,
        derivative_order=4,
    )
    one_covariance = one_point_gradient_hessian_covariance(
        origin.gradient_covariance, origin.hessian_covariance
    )
    factor, _ = _covariance_factor(one_covariance, jitter_scale)
    z = standard_normal_samples(
        n_samp,
        dimension=9,
        use_qmc=use_qmc,
        random_seed=random_seed,
    )
    samples = z @ factor.T
    gradients = samples[:, :3]
    hessians = _expand_hessian(samples[:, 3:])
    gradient_norms = np.linalg.norm(gradients, axis=1)
    _, mean_curvature, gaussian_curvature, maximum_principal_curvature = (
        implicit_surface_geometry(gradients, hessians)
    )
    p_zero = 1.0 / np.sqrt(2.0 * np.pi)
    surface_density = mean_surface_density_quadrature(origin.gradient_covariance)
    output: list[InterphaseStatistics] = []
    for thickness in requested:
        physical_thickness = float(thickness) * np.pi / np.sqrt(spectrum.mean_k2)
        local_weight = gradient_norms * (
            1.0 + gaussian_curvature * physical_thickness**2 / 12.0
        )
        density = p_zero * float(np.mean(local_weight))
        density_se = p_zero * float(
            np.std(local_weight, ddof=1) / np.sqrt(local_weight.size)
        )
        output.append(
            InterphaseStatistics(
                float(thickness),
                physical_thickness,
                density,
                density_se,
                physical_thickness * density,
                physical_thickness * density_se,
                surface_density,
                _curvature_diagnostics(
                    gradient_norms,
                    mean_curvature,
                    gaussian_curvature,
                    maximum_principal_curvature,
                    physical_thickness,
                ),
            )
        )
    return output


def compute_surface_correlation(
    r_grid: ArrayLike,
    spectrum: RadialSpectrum,
    *,
    gamma: float = DEFAULT_GAMMA,
    level: float = 0.0,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_mu: int = DEFAULT_N_MU,
    n_samp: int = DEFAULT_N_SAMP,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    point_chunk_size: int = 32,
    jitter_scale: float = 1.0e-12,
    n_jobs: int = 1,
    progress: bool = True,
    angular_refinement: Sequence[tuple[float, int, int]] | None = None,
    decorrelation_cutoff: float | None = None,
) -> SurfaceCorrelationResult:
    """Compute directional and powder-averaged zero-level correlations.

    Common normal samples are reused for all ``r`` and ``mu``.  This induces
    correlated Monte Carlo errors but greatly suppresses artificial roughness
    in the subsequent transform.  Reported standard errors are sample-based
    diagnostics; for scrambled Sobol sampling they are deliberately nominal.

    ``angular_refinement`` optionally supplies increasing
    ``(upper_r, n_u, n_phi)`` bands.  It is useful for aligned spectra because
    their small transverse covariance requires progressively finer angular
    resolution at long separation.  Beyond ``decorrelation_cutoff`` the joint
    gradient law is set to its independently sampled far-field limit; choose
    that cutoff only after the physical covariance has decayed.
    """

    if float(level) != 0.0:
        raise NotImplementedError("This implementation currently supports the zero level only.")
    r = np.asarray(r_grid, dtype=float)
    if r.ndim != 1 or r.size < 2 or np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_grid must be a finite positive one-dimensional array.")
    isotropic = np.isclose(float(gamma), 0.0)
    if isotropic:
        mu = np.array([0.0], dtype=float)
        mu_weights = np.array([1.0], dtype=float)
    else:
        mu, mu_weights = make_powder_mu_quadrature(n_mu)
    transverse = np.sqrt(np.maximum(0.0, 1.0 - mu**2))
    unit_vectors = np.column_stack((transverse, np.zeros_like(mu), mu))
    vectors = r[:, None, None] * unit_vectors[None, :, :]
    start_time = time.perf_counter()
    cutoff = np.inf if decorrelation_cutoff is None else float(decorrelation_cutoff)
    if cutoff <= 0.0:
        raise ValueError("decorrelation_cutoff must be positive.")

    if angular_refinement is None:
        refinement = [(cutoff, int(n_u), int(n_phi))]
    else:
        refinement = [(float(limit), int(order_u), int(order_phi)) for limit, order_u, order_phi in angular_refinement]
        if not refinement or any(limit <= 0.0 for limit, _, _ in refinement):
            raise ValueError("angular_refinement must contain positive upper-r limits.")
        if np.any(np.diff([item[0] for item in refinement]) <= 0.0):
            raise ValueError("angular_refinement upper-r limits must increase strictly.")
        if refinement[-1][0] < min(cutoff, float(r[-1])):
            raise ValueError("angular_refinement must cover all separations through the cutoff.")

    finest_u = max(item[1] for item in refinement)
    finest_phi = max(item[2] for item in refinement)
    origin_covariance = evaluate_covariance(
        np.zeros((1, 3)),
        spectrum,
        gamma=gamma,
        n_u=finest_u,
        n_phi=finest_phi,
        point_chunk_size=point_chunk_size,
    )
    covariance_g = np.zeros((r.size, mu.size), dtype=float)
    covariance_gradient = np.zeros((r.size, mu.size, 3), dtype=float)
    covariance_hessian = np.zeros((r.size, mu.size, 3, 3), dtype=float)
    lower_limit = -np.inf
    for upper_limit, order_u, order_phi in refinement:
        band = (r > lower_limit) & (r <= min(upper_limit, cutoff))
        if np.any(band):
            band_covariance = evaluate_covariance(
                vectors[band],
                spectrum,
                gamma=gamma,
                n_u=order_u,
                n_phi=order_phi,
                point_chunk_size=point_chunk_size,
            )
            covariance_g[band] = band_covariance.g
            covariance_gradient[band] = band_covariance.gradient
            covariance_hessian[band] = band_covariance.hessian
        lower_limit = upper_limit
        if upper_limit >= cutoff:
            break
    covariance = CovarianceResult(
        vectors,
        covariance_g,
        covariance_gradient,
        covariance_hessian,
        origin_covariance.gradient_covariance,
        float(gamma),
        finest_u,
        finest_phi,
    )
    z = standard_normal_samples(n_samp, use_qmc=use_qmc, random_seed=random_seed)
    _rho0_mc, rho0_se = mean_surface_density(
        covariance.gradient_covariance, normal_samples=z[:, :3]
    )
    rho0 = mean_surface_density_quadrature(covariance.gradient_covariance)
    # The infinite-separation estimator uses the same six-dimensional normal
    # points as every finite-r estimate.  Subtracting this sampled plateau
    # cancels the otherwise volume-amplified finite-QMC factorization offset.
    independent_covariance = np.block(
        [
            [covariance.gradient_covariance, np.zeros((3, 3))],
            [np.zeros((3, 3)), covariance.gradient_covariance],
        ]
    )
    independent_factor, _ = _covariance_factor(independent_covariance, jitter_scale)
    independent_samples = z @ independent_factor.T
    independent_values = np.linalg.norm(independent_samples[:, :3], axis=1) * np.linalg.norm(
        independent_samples[:, 3:], axis=1
    )
    independent_moment = float(np.mean(independent_values))
    independent_moment_se = float(np.std(independent_values, ddof=1) / np.sqrt(independent_values.size))
    background = float(np.mean(independent_values) / (2.0 * np.pi))
    background_se = float(
        np.std(independent_values, ddof=1) / (2.0 * np.pi * np.sqrt(independent_values.size))
    )
    n_r = r.size
    n_direction = mu.size
    conditional_moment = np.empty((n_r, n_direction), dtype=float)
    conditional_se = np.empty_like(conditional_moment)
    c_directional = np.empty_like(conditional_moment)
    c_directional_se = np.empty_like(conditional_moment)
    c_powder = np.empty(n_r, dtype=float)
    c_powder_se = np.empty(n_r, dtype=float)
    min_eigenvalue = np.inf

    def compute_one(index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        moments = np.empty(n_direction, dtype=float)
        moment_errors = np.empty(n_direction, dtype=float)
        correlations = np.empty(n_direction, dtype=float)
        correlation_errors = np.empty(n_direction, dtype=float)
        powder_samples = np.zeros(z.shape[0], dtype=float)
        local_min = np.inf
        if r[index] > cutoff:
            moments.fill(independent_moment)
            moment_errors.fill(independent_moment_se)
            correlations.fill(background)
            correlation_errors.fill(background_se)
            return (
                moments,
                moment_errors,
                correlations,
                correlation_errors,
                background,
                background_se,
                float(np.min(np.linalg.eigvalsh(independent_covariance))),
            )
        isotropic = np.isclose(float(gamma), 0.0)
        active_directions = 1 if isotropic else n_direction
        for j in range(active_directions):
            g_value = float(covariance.g[index, j])
            sigma = conditional_gradient_covariance(
                g_value,
                covariance.gradient[index, j],
                covariance.hessian[index, j],
                covariance.gradient_covariance,
            )
            factor, eigenvalue = _covariance_factor(sigma, jitter_scale)
            local_min = min(local_min, eigenvalue)
            samples = z @ factor.T
            values = np.linalg.norm(samples[:, :3], axis=1) * np.linalg.norm(samples[:, 3:], axis=1)
            p_zeros = 1.0 / (
                2.0 * np.pi * np.sqrt(max(1.0 - g_value * g_value, np.finfo(float).tiny))
            )
            moments[j] = float(np.mean(values))
            moment_errors[j] = float(np.std(values, ddof=1) / np.sqrt(values.size))
            correlations[j] = p_zeros * moments[j]
            correlation_errors[j] = p_zeros * moment_errors[j]
            if isotropic:
                powder_samples = p_zeros * values
            else:
                powder_samples += mu_weights[j] * p_zeros * values
        if isotropic and n_direction > 1:
            moments[1:] = moments[0]
            moment_errors[1:] = moment_errors[0]
            correlations[1:] = correlations[0]
            correlation_errors[1:] = correlation_errors[0]
        return (
            moments,
            moment_errors,
            correlations,
            correlation_errors,
            float(np.mean(powder_samples)),
            float(np.std(powder_samples, ddof=1) / np.sqrt(powder_samples.size)),
            local_min,
        )

    n_jobs = max(1, int(n_jobs))
    if n_jobs == 1:
        iterator = ((index, compute_one(index)) for index in range(n_r))
        executor = None
    else:
        executor = ThreadPoolExecutor(max_workers=n_jobs)
        iterator = enumerate(executor.map(compute_one, range(n_r)))
    report_every = max(1, n_r // 20)
    try:
        for index, result in iterator:
            (
                conditional_moment[index],
                conditional_se[index],
                c_directional[index],
                c_directional_se[index],
                c_powder[index],
                c_powder_se[index],
                local_min,
            ) = result
            min_eigenvalue = min(min_eigenvalue, local_min)
            if progress and ((index + 1) % report_every == 0 or index + 1 == n_r):
                elapsed = time.perf_counter() - start_time
                print(f"C_S powder: {index + 1}/{n_r} r values ({elapsed:.1f}s)")
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    elapsed = time.perf_counter() - start_time
    return SurfaceCorrelationResult(
        r,
        mu,
        mu_weights,
        covariance,
        conditional_moment,
        conditional_se,
        c_directional,
        c_directional_se,
        c_powder,
        c_powder_se,
        rho0,
        rho0_se,
        background,
        background_se,
        float(gamma),
        int(n_samp),
        float(min_eigenvalue),
        float(elapsed),
    )


def compute_powder_intensity(
    r_grid: ArrayLike,
    c_powder: ArrayLike,
    q_grid: ArrayLike,
    rho0: float,
    *,
    r_taper_start: float | None = None,
    background: float | None = None,
    remove_tail_offset: bool = True,
    tail_offset_start: float | None = None,
) -> PowderIntensityResult:
    """Subtract the long-range background, taper, and spherically transform.

    If ``background`` is omitted, the theoretical value ``rho0**2`` is used.
    Conditional-QMC calculations should pass their consistently sampled
    infinite-separation plateau to cancel finite-sample factorization error.
    By default, the residual constant measured in the taper interval is also
    removed.  This is a control-variate correction for the tiny Monte Carlo
    plateau error that would otherwise be amplified by the ``r**2`` Fourier
    measure, especially at low ``Q``.
    """

    r = np.asarray(r_grid, dtype=float)
    c = np.asarray(c_powder, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    if r.ndim != 1 or r.shape != c.shape or r.size < 2 or np.any(r <= 0.0):
        raise ValueError("r_grid and c_powder must be matching positive one-dimensional arrays.")
    if q.ndim != 1 or q.size == 0 or np.any(q < 0.0):
        raise ValueError("q_grid must be a nonempty nonnegative one-dimensional array.")
    r_max = float(r[-1])
    if r_taper_start is None:
        r_taper_start = 0.8 * r_max
    if not (float(r[0]) <= float(r_taper_start) < r_max):
        raise ValueError("r_taper_start must lie inside the r grid.")
    background_value = float(rho0) ** 2 if background is None else float(background)
    coherent = c - background_value
    if tail_offset_start is None:
        tail_offset_start = float(r_taper_start)
    tail_offset_start = float(tail_offset_start)
    if not (float(r[0]) <= tail_offset_start < r_max):
        raise ValueError("tail_offset_start must lie inside the r grid.")
    tail_offset = 0.0
    if bool(remove_tail_offset):
        tail = r >= tail_offset_start
        tail_r = r[tail]
        tail_c = coherent[tail]
        if tail_r.size < 2:
            raise ValueError("tail_offset_start must retain at least two r values.")
        tail_offset = float(np.trapezoid(tail_c, x=tail_r) / (tail_r[-1] - tail_r[0]))
        coherent = coherent - tail_offset
    window = _line.tail_window(r, float(r_taper_start), r_max)
    transform_correlation = coherent * window
    i_raw = _line.hankel_transform(r, coherent, q)
    intensity = _line.hankel_transform(r, transform_correlation, q)
    return PowderIntensityResult(
        r,
        q,
        c,
        background_value,
        coherent,
        window,
        transform_correlation,
        i_raw,
        intensity,
        tail_offset,
        tail_offset_start,
        float(r_taper_start),
        r_max,
    )


def intensity_from_correlation(
    result: SurfaceCorrelationResult,
    q_grid: ArrayLike,
    *,
    r_taper_start: float | None = None,
    r_max: float | None = None,
) -> PowderIntensityResult:
    """Transform a surface correlation, optionally restricting its r support."""

    if r_max is None:
        mask = np.ones(result.r.shape, dtype=bool)
    else:
        mask = result.r <= float(r_max)
        if np.count_nonzero(mask) < 4:
            raise ValueError("r_max must retain at least four separation values.")
    return compute_powder_intensity(
        result.r[mask],
        result.C_powder[mask],
        q_grid,
        result.rho0,
        r_taper_start=r_taper_start,
        background=result.background,
    )


def legendre_intensity_from_surface_correlation(
    result: SurfaceCorrelationResult,
    q_grid: ArrayLike,
    *,
    l_max: int = 12,
    r_taper_start: float | None = None,
    remove_tail_offset: bool = True,
) -> LegendreIntensityResult:
    """Transform one single-domain correlation into even intensity modes.

    This operates on the directional correlation *before* any macroscopic
    domain average.  If
    ``C(r,mu_r)=sum_l c_l(r) P_l(mu_r)``, then

    ``a_l(Q)=4*pi*(-1)**(l/2) int r**2 c_l(r) j_l(Qr) dr``.

    The ``l=0`` coefficient is therefore the existing powder intensity.  A
    common radial taper is applied to every mode, and the small residual mean
    of each mode in the taper interval can be removed as a QMC tail control.
    """

    q = np.asarray(q_grid, dtype=float)
    if q.ndim != 1 or q.size == 0 or np.any(~np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    l_max = int(l_max)
    if l_max < 0:
        raise ValueError("l_max must be nonnegative.")
    ell = np.arange(0, l_max + 1, 2, dtype=int)
    r = np.asarray(result.r, dtype=float)
    if r_taper_start is None:
        r_taper_start = 0.8 * float(r[-1])
    r_taper_start = float(r_taper_start)
    if not (float(r[0]) <= r_taper_start < float(r[-1])):
        raise ValueError("r_taper_start must lie inside the r grid.")

    coherent_directional = np.asarray(result.C_directional, dtype=float) - float(
        result.background
    )
    radial_modes = np.zeros((ell.size, r.size), dtype=float)
    if result.mu.size == 1:
        radial_modes[0] = coherent_directional[:, 0]
    else:
        for order_index, order in enumerate(ell):
            radial_modes[order_index] = (2 * order + 1) * np.sum(
                result.mu_weights[None, :]
                * coherent_directional
                * eval_legendre(int(order), result.mu)[None, :],
                axis=1,
            )
    tail = r >= r_taper_start
    if np.count_nonzero(tail) < 2:
        raise ValueError("r_taper_start must retain at least two radial samples.")
    tail_offset = np.zeros(ell.size, dtype=float)
    if remove_tail_offset:
        tail_offset = np.trapezoid(radial_modes[:, tail], x=r[tail], axis=1) / (
            r[tail][-1] - r[tail][0]
        )
        radial_modes = radial_modes - tail_offset[:, None]
    window = _line.tail_window(r, r_taper_start, float(r[-1]))
    coefficients_raw = np.empty((ell.size, q.size), dtype=float)
    coefficients = np.empty_like(coefficients_raw)
    qr = r[:, None] * q[None, :]
    for order_index, order in enumerate(ell):
        kernel = (
            4.0
            * np.pi
            * (-1.0) ** (order // 2)
            * r[:, None] ** 2
            * spherical_jn(int(order), qr)
        )
        coefficients_raw[order_index] = simpson(
            radial_modes[order_index, :, None] * kernel, x=r, axis=0
        )
        coefficients[order_index] = simpson(
            radial_modes[order_index, :, None] * window[:, None] * kernel,
            x=r,
            axis=0,
        )
    return LegendreIntensityResult(
        r,
        q,
        ell,
        coefficients,
        coefficients_raw,
        window,
        np.broadcast_to(tail_offset[:, None], coefficients.shape).copy(),
        float(result.gamma),
        0.0,
        0.0,
        int(result.n_samp),
        int(result.mu.size),
        0,
        0.0,
    )


def domain_orientation_moments(
    domain_alignment: float,
    ell: ArrayLike,
    *,
    n_v: int = 160,
) -> np.ndarray:
    """Return ``S_l(Lambda)=<P_l(n.z)>`` for the domain ODF.

    ``domain_alignment`` is the macroscopic parameter Lambda and is distinct
    from the microscopic wavevector-alignment parameter ``gamma`` (Gamma).
    The exponential is shifted before quadrature so large positive Lambda is
    numerically stable.  ``Lambda=inf`` returns the perfectly aligned limit.
    """

    alignment = float(domain_alignment)
    orders = np.asarray(ell, dtype=int)
    if alignment < 0.0 or np.isnan(alignment):
        raise ValueError("domain_alignment must be nonnegative.")
    if orders.ndim != 1 or np.any(orders < 0):
        raise ValueError("ell must be a one-dimensional array of nonnegative orders.")
    if np.isinf(alignment):
        return np.ones(orders.shape, dtype=float)
    nodes, weights = np.polynomial.legendre.leggauss(int(n_v))
    log_weight = alignment * p2(nodes)
    shifted = np.exp(log_weight - np.max(log_weight))
    normalization = float(np.dot(weights, shifted))
    moments = np.array(
        [np.dot(weights, shifted * eval_legendre(int(order), nodes)) / normalization for order in orders],
        dtype=float,
    )
    if alignment == 0.0:
        moments[orders > 0] = 0.0
    return moments


def _interpolate_legendre_coefficients(
    result: LegendreIntensityResult, q_values: np.ndarray
) -> np.ndarray:
    flat_q = np.asarray(q_values, dtype=float).ravel()
    output = np.empty((result.ell.size, flat_q.size), dtype=float)
    for index, values in enumerate(result.coefficients):
        output[index] = np.interp(flat_q, result.q, values, left=np.nan, right=np.nan)
    return output.reshape((result.ell.size,) + np.asarray(q_values).shape)


def single_domain_intensity(
    result: LegendreIntensityResult,
    q_values: ArrayLike,
    mu: ArrayLike,
) -> np.ndarray:
    """Evaluate ``I_Gamma(Q,mu)`` from its microscopic Legendre modes."""

    q_array, mu_array = np.broadcast_arrays(
        np.asarray(q_values, dtype=float), np.asarray(mu, dtype=float)
    )
    if np.any(q_array < 0.0) or np.any(np.abs(mu_array) > 1.0 + 1.0e-12):
        raise ValueError("Require Q >= 0 and |mu| <= 1.")
    coefficients = _interpolate_legendre_coefficients(result, q_array)
    output = np.zeros(q_array.shape, dtype=float)
    for index, order in enumerate(result.ell):
        output += coefficients[index] * eval_legendre(int(order), mu_array)
    return output


def domain_averaged_detector_intensity(
    result: LegendreIntensityResult,
    q_values: ArrayLike,
    phi: ArrayLike,
    domain_alignment: float,
    *,
    n_v: int = 160,
) -> np.ndarray:
    """Evaluate the 2-D detector intensity after the Lambda domain average.

    The incident beam is along ``x`` and ``phi`` is measured from detector
    ``z`` toward ``y``.  Thus ``Qhat=(0,sin(phi),cos(phi))``.
    """

    q_array, phi_array = np.broadcast_arrays(
        np.asarray(q_values, dtype=float), np.asarray(phi, dtype=float)
    )
    coefficients = _interpolate_legendre_coefficients(result, q_array)
    moments = domain_orientation_moments(domain_alignment, result.ell, n_v=n_v)
    output = np.zeros(q_array.shape, dtype=float)
    cosine = np.cos(phi_array)
    for index, order in enumerate(result.ell):
        output += (
            coefficients[index]
            * moments[index]
            * eval_legendre(int(order), cosine)
        )
    return output


def detector_ring_average(
    result: LegendreIntensityResult,
    domain_alignment: float,
    q_values: ArrayLike | None = None,
    *,
    n_v: int = 160,
) -> np.ndarray:
    """Return the analytical detector-ring average.

    For even modes, ``<P_l(cos(phi))>_phi = P_l(0)**2``.  This detector-ring
    average is generally not the three-dimensional powder average.
    """

    q = result.q if q_values is None else np.asarray(q_values, dtype=float)
    coefficients = _interpolate_legendre_coefficients(result, q)
    factors = detector_ring_mode_factors(
        domain_alignment, result.ell, n_v=n_v
    )
    return np.tensordot(factors, coefficients, axes=(0, 0))


def detector_ring_mode_factors(
    domain_alignment: float,
    ell: ArrayLike,
    *,
    n_v: int = 160,
) -> np.ndarray:
    """Return ``S_l(Lambda) P_l(0)**2`` for detector-ring averaging."""

    orders = np.asarray(ell, dtype=int)
    return domain_orientation_moments(
        domain_alignment, orders, n_v=n_v
    ) * eval_legendre(orders, 0.0) ** 2


def make_intrinsic_mu_quadrature(n_mu: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return positive Gauss--Legendre nodes and weights on ``[-1,1]``."""

    if int(n_mu) < 4:
        raise ValueError("n_mu must be at least four.")
    mu, weights = np.polynomial.legendre.leggauss(int(n_mu))
    return np.asarray(mu, dtype=float), np.asarray(weights, dtype=float)


def directional_intensity_from_surface_correlation(
    result: SurfaceCorrelationResult,
    q_grid: ArrayLike,
    *,
    n_intrinsic_mu: int = 65,
    r_taper_start: float | None = None,
    q_chunk_size: int = 16,
    remove_tail_offset: bool = True,
) -> DirectionalIntensityResult:
    """Directly transform ``C(r,mu_r)`` to ``I_Gamma(Q,mu_Q)``.

    The separation azimuth is integrated analytically.  For intrinsic
    direction cosine ``eta`` the angular phase is

    ``cos(Q*r*eta*mu_r) J0(Q*r*sqrt(1-eta**2)*sqrt(1-mu_r**2))``.

    This avoids a finite Legendre reconstruction entirely.  The stored
    intrinsic angular nodes are a positive Gauss--Legendre rule suitable for
    the subsequent domain-orientation average.
    """

    q = np.asarray(q_grid, dtype=float)
    if q.ndim != 1 or q.size == 0 or np.any(~np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    if int(q_chunk_size) < 1:
        raise ValueError("q_chunk_size must be positive.")
    r = np.asarray(result.r, dtype=float)
    if r_taper_start is None:
        r_taper_start = 0.8 * float(r[-1])
    r_taper_start = float(r_taper_start)
    if not (float(r[0]) <= r_taper_start < float(r[-1])):
        raise ValueError("r_taper_start must lie inside the r grid.")
    intrinsic_mu, intrinsic_weights = make_intrinsic_mu_quadrature(n_intrinsic_mu)
    window = _line.tail_window(r, r_taper_start, float(r[-1]))
    tail = r >= r_taper_start
    if np.count_nonzero(tail) < 2:
        raise ValueError("r_taper_start must retain at least two radial samples.")

    # For Gamma=0 the microscopic intensity is isotropic.  The established
    # spherical transform is both faster and more accurate than evaluating a
    # redundant set of directional kernels.
    if result.mu.size == 1:
        powder = compute_powder_intensity(
            r,
            result.C_powder,
            q,
            result.rho0,
            r_taper_start=r_taper_start,
            background=result.background,
            remove_tail_offset=remove_tail_offset,
        )
        intensity = np.broadcast_to(powder.I, (intrinsic_mu.size, q.size)).copy()
        intensity_raw = np.broadcast_to(
            powder.I_raw, (intrinsic_mu.size, q.size)
        ).copy()
        offsets = np.broadcast_to(
            powder.tail_offset, (intrinsic_mu.size, q.size)
        ).copy()
        return DirectionalIntensityResult(
            r,
            q,
            intrinsic_mu,
            intrinsic_weights,
            intensity,
            intensity_raw,
            window,
            offsets,
            float(result.gamma),
            0.0,
            0.0,
            int(result.n_samp),
            1,
            0,
            0.0,
        )

    coherent = np.asarray(result.C_directional, dtype=float) - float(result.background)
    separation_mu = np.asarray(result.mu, dtype=float)
    separation_weights = np.asarray(result.mu_weights, dtype=float)
    directional_tail_offset = np.zeros(separation_mu.size, dtype=float)
    if remove_tail_offset:
        directional_tail_offset = np.trapezoid(
            coherent[tail], x=r[tail], axis=0
        ) / (r[tail][-1] - r[tail][0])
        coherent = coherent - directional_tail_offset[None, :]
    separation_transverse = np.sqrt(np.maximum(0.0, 1.0 - separation_mu**2))
    eta_unique, eta_inverse = np.unique(np.abs(intrinsic_mu), return_inverse=True)
    intensity_unique = np.empty((eta_unique.size, q.size), dtype=float)
    intensity_raw_unique = np.empty_like(intensity_unique)
    q_chunk_size = int(q_chunk_size)
    for eta_index, eta in enumerate(eta_unique):
        eta_transverse = np.sqrt(max(0.0, 1.0 - eta**2))
        for start in range(0, q.size, q_chunk_size):
            stop = min(q.size, start + q_chunk_size)
            local_q = q[start:stop]
            qr = r[:, None, None] * local_q[None, :, None]
            angular_kernel = (
                np.cos(qr * eta * separation_mu[None, None, :])
                * j0(
                    qr
                    * eta_transverse
                    * separation_transverse[None, None, :]
                )
            )
            directional_qr = np.sum(
                coherent[:, None, :]
                * separation_weights[None, None, :]
                * angular_kernel,
                axis=2,
            )
            radial_integrand = 4.0 * np.pi * r[:, None] ** 2 * directional_qr
            intensity_raw_unique[eta_index, start:stop] = simpson(
                radial_integrand, x=r, axis=0
            )
            intensity_unique[eta_index, start:stop] = simpson(
                radial_integrand * window[:, None], x=r, axis=0
            )
    intensity = intensity_unique[eta_inverse]
    intensity_raw = intensity_raw_unique[eta_inverse]
    return DirectionalIntensityResult(
        r,
        q,
        intrinsic_mu,
        intrinsic_weights,
        intensity,
        intensity_raw,
        window,
        directional_tail_offset,
        float(result.gamma),
        0.0,
        0.0,
        int(result.n_samp),
        int(result.mu.size),
        0,
        0.0,
    )


def make_cylindrical_spatial_grid(
    q_max: float,
    rho_max: float,
    z_max: float,
    *,
    samples_per_shortest_wavelength: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return uniform nonnegative ``rho`` and ``z`` grids for a target ``q_max``.

    The requested number of samples is measured against the shortest Fourier
    wavelength ``2*pi/q_max``.  Values greater than two satisfy the Nyquist
    condition; four is a practical starting point for the Hankel quadrature.
    """

    q_max = float(q_max)
    rho_max = float(rho_max)
    z_max = float(z_max)
    samples = float(samples_per_shortest_wavelength)
    if not np.isfinite(q_max) or q_max <= 0.0:
        raise ValueError("q_max must be finite and positive.")
    if not np.isfinite(rho_max) or rho_max <= 0.0:
        raise ValueError("rho_max must be finite and positive.")
    if not np.isfinite(z_max) or z_max <= 0.0:
        raise ValueError("z_max must be finite and positive.")
    if not np.isfinite(samples) or samples <= 2.0:
        raise ValueError("samples_per_shortest_wavelength must exceed two.")
    target_spacing = 2.0 * np.pi / (samples * q_max)
    n_rho = max(3, int(np.ceil(rho_max / target_spacing)) + 1)
    n_z = max(3, int(np.ceil(z_max / target_spacing)) + 1)
    return np.linspace(0.0, rho_max, n_rho), np.linspace(0.0, z_max, n_z)


def _uniform_spacing(values: np.ndarray, name: str) -> float:
    if values.ndim != 1 or values.size < 3:
        raise ValueError(f"{name} must contain at least three values.")
    if np.any(~np.isfinite(values)) or values[0] != 0.0 or np.any(np.diff(values) <= 0.0):
        raise ValueError(f"{name} must be a finite increasing grid starting at zero.")
    differences = np.diff(values)
    spacing = float(differences[0])
    if not np.allclose(differences, spacing, rtol=2.0e-12, atol=2.0e-14 * max(1.0, spacing)):
        raise ValueError(f"{name} must be uniformly spaced.")
    return spacing


def _linear_origin_amplitudes(r: np.ndarray, scaled: np.ndarray) -> np.ndarray:
    """Extrapolate ``r*C(r)`` to the origin along every angular direction."""

    n_fit = min(6, r.size)
    design = np.column_stack((np.ones(n_fit), r[:n_fit]))
    coefficients, *_ = np.linalg.lstsq(design, scaled[:n_fit], rcond=None)
    return np.asarray(coefficients[0], dtype=float)


def cylindrical_correlation_from_surface(
    result: SurfaceCorrelationResult,
    rho: ArrayLike,
    z: ArrayLike,
    *,
    gaussian_window_scale: float | None = None,
    gaussian_window_scale_perpendicular: float | None = None,
    gaussian_window_scale_parallel: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Interpolate a polar conditional-Gaussian correlation onto ``(rho,z)``.

    Interpolation is performed on ``r*(C-background)`` rather than on ``C``.
    This explicitly represents the Kac--Rice ``A(mu)/r`` singularity.  The
    returned scalar is the transverse amplitude ``A(mu=0)`` needed for the
    limiting value of ``rho*C`` at the origin in the Hankel quadrature.
    No Monte Carlo expectation is reevaluated on the cylindrical grid.  The
    optional component scales define the positive-definite elliptical window
    ``exp[-rho**2/(2 R_perp**2)-z**2/(2 R_parallel**2)]``.
    """

    rho_values = np.asarray(rho, dtype=float)
    z_values = np.asarray(z, dtype=float)
    _uniform_spacing(rho_values, "rho")
    _uniform_spacing(z_values, "z")
    r_source = np.asarray(result.r, dtype=float)
    connected_source = np.asarray(result.C_directional, dtype=float) - float(
        result.background
    )
    powder_source = np.asarray(result.C_powder, dtype=float) - float(result.background)
    mu_source = np.asarray(result.mu, dtype=float)

    if mu_source.size == 1:
        scaled_source = r_source[:, None] * connected_source
        scaled_augmented = scaled_source
        origin_amplitudes = _linear_origin_amplitudes(r_source, scaled_augmented)
        radial_interpolator = PchipInterpolator(
            r_source, scaled_augmented[:, 0], extrapolate=False
        )
    else:
        # Densify the smooth physical angular dependence before mapping to a
        # Cartesian cylindrical grid.  The added nodes do not evaluate new
        # Monte Carlo expectations; they retain the PCHIP representation
        # instead of reverting to piecewise-linear interpolation between the
        # relatively sparse conditional-Gaussian directions.
        mu_augmented = np.linspace(
            0.0, 1.0, max(129, 4 * mu_source.size + 1)
        )
        # Interpolate only the anisotropic part and enforce its known zero
        # powder mean.  A direct PCHIP of C(mu) does not preserve the original
        # Gauss--Legendre average and produced a large, artificial l=0 error.
        directional_delta = connected_source - powder_source[:, None]
        angular_delta = PchipInterpolator(
            mu_source, directional_delta, axis=1, extrapolate=True
        )
        check_mu, check_weights = make_powder_mu_quadrature(
            max(128, 4 * mu_source.size)
        )
        interpolated_mean = np.asarray(
            angular_delta(check_mu) @ check_weights, dtype=float
        )
        delta_augmented = (
            np.asarray(angular_delta(mu_augmented), dtype=float)
            - interpolated_mean[:, None]
        )
        connected_augmented = powder_source[:, None] + delta_augmented
        scaled_augmented = r_source[:, None] * connected_augmented
        origin_amplitudes = _linear_origin_amplitudes(r_source, scaled_augmented)
        polar_interpolator = RegularGridInterpolator(
            (r_source, mu_augmented),
            scaled_augmented,
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )

    rho_mesh, z_mesh = np.meshgrid(rho_values, z_values, indexing="ij")
    radius = np.hypot(rho_mesh, z_mesh)
    separation_mu = np.divide(
        z_mesh,
        radius,
        out=np.zeros_like(radius),
        where=radius > 0.0,
    )
    inside = radius <= r_source[-1]
    scaled_values = np.zeros_like(radius)
    regular = inside & (radius >= r_source[0])
    if mu_source.size == 1:
        scaled_values[regular] = radial_interpolator(radius[regular])
        small_amplitude = np.full(np.count_nonzero(inside & ~regular), origin_amplitudes[0])
    else:
        points = np.column_stack((radius[regular], separation_mu[regular]))
        scaled_values[regular] = polar_interpolator(points)
        small_amplitude = np.interp(
            separation_mu[inside & ~regular], mu_augmented, origin_amplitudes
        )
    scaled_values[inside & ~regular] = small_amplitude
    scaled_values[~np.isfinite(scaled_values)] = 0.0
    connected = np.divide(
        scaled_values,
        radius,
        out=np.zeros_like(scaled_values),
        where=radius > 0.0,
    )

    perpendicular_scale = (
        gaussian_window_scale
        if gaussian_window_scale_perpendicular is None
        else gaussian_window_scale_perpendicular
    )
    parallel_scale = (
        gaussian_window_scale
        if gaussian_window_scale_parallel is None
        else gaussian_window_scale_parallel
    )
    if perpendicular_scale is None and parallel_scale is None:
        window = np.ones_like(connected)
    else:
        if perpendicular_scale is None or parallel_scale is None:
            raise ValueError(
                "Both perpendicular and parallel Gaussian window scales are required."
            )
        perpendicular_scale = float(perpendicular_scale)
        parallel_scale = float(parallel_scale)
        if (
            not np.isfinite(perpendicular_scale)
            or perpendicular_scale <= 0.0
            or not np.isfinite(parallel_scale)
            or parallel_scale <= 0.0
        ):
            raise ValueError("Gaussian window scales must be finite and positive.")
        window = np.exp(
            -0.5
            * (
                (rho_mesh / perpendicular_scale) ** 2
                + (z_mesh / parallel_scale) ** 2
            )
        )
    transform_correlation = connected * window
    transverse_amplitude = float(origin_amplitudes[0])
    return connected, window, transform_correlation, transverse_amplitude


def cylindrical_fourier_bessel_transform(
    rho: ArrayLike,
    z: ArrayLike,
    connected_correlation: ArrayLike,
    transform_correlation: ArrayLike,
    q_max: float,
    *,
    transverse_singularity_amplitude: float = 0.0,
    q_interpolation_oversampling: float = 2.0,
) -> CylindricalSpectrumGrid:
    """Transform an axisymmetric correlation on a uniform cylindrical grid.

    The transverse integral is a matrix Hankel quadrature.  Its result is
    transformed along ``z`` with a DCT-I.  Zero padding refines only the
    reciprocal-space interpolation grid; it does not claim extra physical
    resolution.  The ``rho*C`` endpoint at ``rho=z=0`` is replaced by its
    analytical ``A(mu=0)`` limit instead of dropping the surface-correlation
    singularity.
    """

    rho_values = np.asarray(rho, dtype=float)
    z_values = np.asarray(z, dtype=float)
    delta_rho = _uniform_spacing(rho_values, "rho")
    delta_z = _uniform_spacing(z_values, "z")
    connected = np.asarray(connected_correlation, dtype=float)
    transformed = np.asarray(transform_correlation, dtype=float)
    expected_shape = (rho_values.size, z_values.size)
    if connected.shape != expected_shape or transformed.shape != expected_shape:
        raise ValueError("Correlation arrays must have shape (n_rho, n_z).")
    if np.any(~np.isfinite(connected)) or np.any(~np.isfinite(transformed)):
        raise ValueError("Correlation arrays must be finite.")
    q_max = float(q_max)
    if not np.isfinite(q_max) or q_max <= 0.0:
        raise ValueError("q_max must be finite and positive.")
    oversampling = float(q_interpolation_oversampling)
    if not np.isfinite(oversampling) or oversampling < 1.0:
        raise ValueError("q_interpolation_oversampling must be at least one.")
    radial_ratio = q_max * delta_rho / np.pi
    longitudinal_ratio = q_max * delta_z / np.pi
    if radial_ratio >= 1.0 or longitudinal_ratio >= 1.0:
        raise ValueError(
            "The cylindrical grid violates the Nyquist condition for q_max; "
            "reduce delta_rho and delta_z."
        )

    n_q_perp = max(
        3,
        int(np.ceil(oversampling * q_max * rho_values[-1] / np.pi)) + 1,
    )
    q_perp = np.linspace(0.0, q_max, n_q_perp)
    hankel_kernel = j0(q_perp[:, None] * rho_values[None, :])
    # Express composite Simpson integration as reusable linear weights in
    # both spatial coordinates.  A DCT-I normally represents a trapezoidal
    # cosine integral, but preweighting its samples by the Simpson weights
    # retains the fast transform while avoiding the slow O(dz**2)
    # longitudinal convergence seen for oscillatory GRF correlations.
    rho_weights = simpson(
        np.eye(rho_values.size), x=rho_values, axis=0
    )
    z_weights = simpson(
        np.eye(z_values.size), x=z_values, axis=0
    )

    n_z_transform = max(
        z_values.size,
        int(np.ceil(oversampling * (z_values.size - 1))) + 1,
    )
    q_parallel_full = np.pi * np.arange(n_z_transform) / (
        (n_z_transform - 1) * delta_z
    )
    # Retain the first node above q_max so interpolation at the requested
    # boundary remains inside the reciprocal grid.
    parallel_count = min(
        q_parallel_full.size,
        int(np.searchsorted(q_parallel_full, q_max, side="left")) + 1,
    )
    parallel_support = slice(0, parallel_count)
    q_parallel = q_parallel_full[parallel_support]

    def transform_one(values: np.ndarray) -> np.ndarray:
        weighted = rho_weights[:, None] * rho_values[:, None] * values
        weighted[0, 0] = (
            rho_weights[0] * float(transverse_singularity_amplitude)
        )
        hankel = hankel_kernel @ weighted
        padded = np.zeros((hankel.shape[0], n_z_transform), dtype=float)
        # DCT-I has coefficient one at its two endpoints and coefficient two
        # at every interior node.  Halving interior preweighted samples makes
        # its output exactly sum_j w_j f_j cos(q_k z_j).  When zero padding is
        # used, the physical z_max node is interior to the padded DCT grid.
        padded[:, : z_values.size] = 0.5 * z_weights[None, :] * hankel
        padded[:, 0] *= 2.0
        if n_z_transform == z_values.size:
            padded[:, -1] *= 2.0
        return 4.0 * np.pi * dct(padded, type=1, axis=1)[:, parallel_support]

    intensity_raw = transform_one(connected)
    intensity = transform_one(transformed)
    radius = np.hypot(rho_values[:, None], z_values[None, :])
    window = np.divide(
        transformed,
        connected,
        out=np.ones_like(transformed),
        where=np.abs(connected) > np.finfo(float).tiny,
    )
    return CylindricalSpectrumGrid(
        rho_values,
        z_values,
        q_perp,
        q_parallel,
        connected,
        window,
        transformed,
        intensity_raw,
        intensity,
        float(transverse_singularity_amplitude),
        q_max,
        float(radial_ratio),
        float(longitudinal_ratio),
    )


def _powder_intensity_with_gaussian_window(
    result: SurfaceCorrelationResult,
    q: np.ndarray,
    gaussian_window_scale_perpendicular: float | None,
    gaussian_window_scale_parallel: float | None,
) -> np.ndarray:
    """Independent spherical powder transform using the cylindrical window."""

    r = np.asarray(result.r, dtype=float)
    powder_connected = np.asarray(result.C_powder, dtype=float) - float(
        result.background
    )
    if (
        gaussian_window_scale_perpendicular is None
        and gaussian_window_scale_parallel is None
    ):
        transform_connected = powder_connected
    elif np.isclose(
        float(gaussian_window_scale_perpendicular),
        float(gaussian_window_scale_parallel),
    ):
        scale = float(gaussian_window_scale_parallel)
        transform_connected = powder_connected * np.exp(-0.5 * (r / scale) ** 2)
    else:
        separation_mu = np.asarray(result.mu, dtype=float)
        separation_weights = np.asarray(result.mu_weights, dtype=float)
        if separation_mu.size == 1:
            raise ValueError(
                "An anisotropic Gaussian window requires directional correlation samples."
            )
        connected_directional = np.asarray(result.C_directional, dtype=float) - float(
            result.background
        )
        inverse_scale_squared = (
            (1.0 - separation_mu**2)
            / float(gaussian_window_scale_perpendicular) ** 2
            + separation_mu**2 / float(gaussian_window_scale_parallel) ** 2
        )
        directional_window = np.exp(
            -0.5 * r[:, None] ** 2 * inverse_scale_squared[None, :]
        )
        transform_connected = (
            connected_directional * directional_window
        ) @ separation_weights
    amplitude = float(
        _linear_origin_amplitudes(r, (r * powder_connected)[:, None])[0]
    )
    qr = r[:, None] * q[None, :]
    integrand = 4.0 * np.pi * r[:, None] ** 2 * transform_connected[:, None]
    intensity = simpson(integrand * spherical_jn(0, qr), x=r, axis=0)

    # Analytical singular form A/r on the omitted interval [0, r_min].
    nodes, weights = np.polynomial.legendre.leggauss(12)
    local_r = 0.5 * r[0] * (nodes + 1.0)
    local_weights = 0.5 * r[0] * weights
    if gaussian_window_scale_parallel is None:
        local_window = np.ones_like(local_r)
    else:
        # Every smooth Gaussian window tends to one at the origin.  The
        # leading A(mu)/r correction is therefore independent of anisotropy.
        local_window = np.ones_like(local_r)
    origin_integrand = (
        4.0
        * np.pi
        * amplitude
        * local_r[:, None]
        * local_window[:, None]
        * spherical_jn(0, local_r[:, None] * q[None, :])
    )
    return intensity + np.sum(local_weights[:, None] * origin_integrand, axis=0)


def _localized_polar_directional_transform(
    result: SurfaceCorrelationResult,
    q: np.ndarray,
    intrinsic_mu: np.ndarray,
    radial_factor: np.ndarray,
    *,
    q_chunk_size: int = 16,
) -> np.ndarray:
    """Transform a short-range polar partition where ``Q*r`` is resolved.

    This is used only for the singular inner partition.  The large-``Qr``
    region responsible for the old angular aliasing remains in the
    cylindrical transform.
    """

    r = np.asarray(result.r, dtype=float)
    factor = np.asarray(radial_factor, dtype=float)
    coherent = np.asarray(result.C_directional, dtype=float) - float(
        result.background
    )
    if factor.shape == r.shape:
        coherent = coherent * factor[:, None]
    elif factor.shape == coherent.shape:
        coherent = coherent * factor
    else:
        raise ValueError(
            "radial_factor must match r or the directional correlation shape."
        )
    separation_mu = np.asarray(result.mu, dtype=float)
    separation_weights = np.asarray(result.mu_weights, dtype=float)
    separation_transverse = np.sqrt(np.maximum(0.0, 1.0 - separation_mu**2))
    eta_unique, eta_inverse = np.unique(np.abs(intrinsic_mu), return_inverse=True)
    intensity_unique = np.empty((eta_unique.size, q.size), dtype=float)
    for eta_index, eta in enumerate(eta_unique):
        eta_transverse = np.sqrt(max(0.0, 1.0 - eta**2))
        for start in range(0, q.size, int(q_chunk_size)):
            stop = min(q.size, start + int(q_chunk_size))
            local_q = q[start:stop]
            qr = r[:, None, None] * local_q[None, :, None]
            kernel = (
                np.cos(qr * eta * separation_mu[None, None, :])
                * j0(
                    qr
                    * eta_transverse
                    * separation_transverse[None, None, :]
                )
            )
            angular = np.sum(
                coherent[:, None, :]
                * separation_weights[None, None, :]
                * kernel,
                axis=2,
            )
            intensity_unique[eta_index, start:stop] = simpson(
                4.0 * np.pi * r[:, None] ** 2 * angular,
                x=r,
                axis=0,
            )

    # The omitted [0,r_min] contribution follows from C~A(mu)/r.  To leading
    # order its phase is unity, so only the independently sampled powder
    # amplitude enters and the correction is isotropic.
    powder_connected = np.asarray(result.C_powder, dtype=float) - float(
        result.background
    )
    powder_amplitude = float(
        _linear_origin_amplitudes(r, (r * powder_connected)[:, None])[0]
    )
    origin_correction = 2.0 * np.pi * powder_amplitude * r[0] ** 2
    return intensity_unique[eta_inverse] + origin_correction


def cylindrical_directional_intensity_from_surface_correlation(
    result: SurfaceCorrelationResult,
    q_grid: ArrayLike,
    *,
    n_intrinsic_mu: int = 65,
    rho_max: float | None = None,
    z_max: float | None = None,
    samples_per_shortest_wavelength: float = 4.0,
    gaussian_window_scale: float | None = None,
    gaussian_window_scale_perpendicular: float | None = None,
    gaussian_window_scale_parallel: float | None = None,
    q_interpolation_oversampling: float = 2.0,
    singularity_split_scale: float | None = None,
) -> CylindricalDirectionalIntensityResult:
    """Preferred zero-thickness intrinsic transform on a cylindrical grid.

    The conditional-Gaussian correlation already stored in ``result`` is
    reused.  Only its coordinate representation changes.  A scalar Gaussian
    window remains backward compatible; separate perpendicular and parallel
    scales provide an axisymmetric elliptical resolution window.  The
    independent powder reference includes the identical window.  Finite-
    thickness correlations are excluded because their local factors depend
    explicitly on the output scattering vector.
    """

    q = np.asarray(q_grid, dtype=float)
    if q.ndim != 1 or q.size == 0 or np.any(~np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    q_max = float(np.max(q))
    if q_max <= 0.0:
        raise ValueError("q_grid must contain at least one positive value.")
    maximum_radius = float(result.r[-1])
    rho_limit = maximum_radius if rho_max is None else float(rho_max)
    z_limit = maximum_radius if z_max is None else float(z_max)
    if rho_limit > maximum_radius or z_limit > maximum_radius:
        raise ValueError("rho_max and z_max cannot exceed the sampled correlation range.")
    rho, z = make_cylindrical_spatial_grid(
        q_max,
        rho_limit,
        z_limit,
        samples_per_shortest_wavelength=samples_per_shortest_wavelength,
    )
    connected, window, transform_correlation, amplitude = (
        cylindrical_correlation_from_surface(
            result,
            rho,
            z,
            gaussian_window_scale=gaussian_window_scale,
            gaussian_window_scale_perpendicular=(
                gaussian_window_scale_perpendicular
            ),
            gaussian_window_scale_parallel=gaussian_window_scale_parallel,
        )
    )
    perpendicular_scale = (
        gaussian_window_scale
        if gaussian_window_scale_perpendicular is None
        else gaussian_window_scale_perpendicular
    )
    parallel_scale = (
        gaussian_window_scale
        if gaussian_window_scale_parallel is None
        else gaussian_window_scale_parallel
    )
    delta_rho = float(rho[1] - rho[0])
    delta_z = float(z[1] - z[0])
    if singularity_split_scale is None:
        split_scale = max(2.0 * delta_rho, 2.0 * delta_z, 4.0 * result.r[0])
    else:
        split_scale = float(singularity_split_scale)
        if not np.isfinite(split_scale) or split_scale <= 0.0:
            raise ValueError("singularity_split_scale must be finite and positive.")
    cylindrical_radius = np.hypot(rho[:, None], z[None, :])
    inner_partition = np.exp(-0.5 * (cylindrical_radius / split_scale) ** 2)
    outer_connected = connected * (1.0 - inner_partition)
    outer_transform_correlation = transform_correlation * (1.0 - inner_partition)
    spectrum_grid = cylindrical_fourier_bessel_transform(
        rho,
        z,
        outer_connected,
        outer_transform_correlation,
        q_max,
        transverse_singularity_amplitude=0.0,
        q_interpolation_oversampling=q_interpolation_oversampling,
    )
    intrinsic_mu, intrinsic_weights = make_intrinsic_mu_quadrature(n_intrinsic_mu)
    absolute_mu = np.abs(intrinsic_mu)
    q_perp_samples = np.sqrt(np.maximum(0.0, 1.0 - absolute_mu[:, None] ** 2)) * q[None, :]
    q_parallel_samples = absolute_mu[:, None] * q[None, :]
    sample_points = np.column_stack(
        (q_perp_samples.ravel(), q_parallel_samples.ravel())
    )
    intensity_interpolator = RegularGridInterpolator(
        (spectrum_grid.q_perp, spectrum_grid.q_parallel),
        spectrum_grid.I,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    raw_interpolator = RegularGridInterpolator(
        (spectrum_grid.q_perp, spectrum_grid.q_parallel),
        spectrum_grid.I_raw,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    intensity_outer = intensity_interpolator(sample_points).reshape(
        intrinsic_mu.size, q.size
    )
    intensity_raw_outer = raw_interpolator(sample_points).reshape(
        intrinsic_mu.size, q.size
    )
    polar_inner = np.exp(-0.5 * (result.r / split_scale) ** 2)
    intensity_raw_inner = _localized_polar_directional_transform(
        result, q, intrinsic_mu, polar_inner
    )
    if perpendicular_scale is None and parallel_scale is None:
        polar_window = np.ones_like(result.r)
    elif np.isclose(float(perpendicular_scale), float(parallel_scale)):
        polar_window = np.exp(
            -0.5 * (result.r / float(parallel_scale)) ** 2
        )
    else:
        separation_mu = np.asarray(result.mu, dtype=float)
        inverse_scale_squared = (
            (1.0 - separation_mu**2) / float(perpendicular_scale) ** 2
            + separation_mu**2 / float(parallel_scale) ** 2
        )
        polar_window = np.exp(
            -0.5 * result.r[:, None] ** 2 * inverse_scale_squared[None, :]
        )
    intensity_inner = _localized_polar_directional_transform(
        result,
        q,
        intrinsic_mu,
        (
            polar_inner * polar_window
            if polar_window.ndim == 1
            else polar_inner[:, None] * polar_window
        ),
    )
    intensity = intensity_outer + intensity_inner
    intensity_raw = intensity_raw_outer + intensity_raw_inner
    if np.any(~np.isfinite(intensity)) or np.any(~np.isfinite(intensity_raw)):
        raise RuntimeError("Cylindrical reciprocal grid does not cover all requested samples.")
    radial_window = polar_window
    directional = DirectionalIntensityResult(
        np.asarray(result.r, dtype=float),
        q,
        intrinsic_mu,
        intrinsic_weights,
        intensity,
        intensity_raw,
        radial_window,
        np.zeros(intrinsic_mu.size),
        float(result.gamma),
        0.0,
        0.0,
        int(result.n_samp),
        int(result.mu.size),
        0,
        0.0,
    )
    powder_reference = _powder_intensity_with_gaussian_window(
        result, q, perpendicular_scale, parallel_scale
    )
    powder_directional = 0.5 * intrinsic_weights @ intensity
    denominator = float(np.linalg.norm(powder_reference))
    powder_error = float(
        np.linalg.norm(powder_directional - powder_reference)
        / max(denominator, np.finfo(float).tiny)
    )
    return CylindricalDirectionalIntensityResult(
        directional,
        spectrum_grid,
        powder_reference,
        powder_directional,
        powder_error,
        float(np.min(intensity)),
        float(np.mean(intensity < 0.0)),
        None if gaussian_window_scale is None else float(gaussian_window_scale),
        float(split_scale),
        None if perpendicular_scale is None else float(perpendicular_scale),
        None if parallel_scale is None else float(parallel_scale),
    )


def validate_cylindrical_gaussian_transform(
    a: float,
    b: float,
    q_max: float,
    *,
    samples_per_shortest_wavelength: float = 5.0,
    extent_in_standard_deviations: float = 7.0,
    q_interpolation_oversampling: float = 2.0,
    relative_floor: float = 1.0e-4,
) -> dict[str, float]:
    """Benchmark the cylindrical transform against an anisotropic Gaussian."""

    a = float(a)
    b = float(b)
    if a <= 0.0 or b <= 0.0:
        raise ValueError("a and b must be positive.")
    rho_max = float(extent_in_standard_deviations) * a
    z_max = float(extent_in_standard_deviations) * b
    fourier_spacing = 2.0 * np.pi / (
        float(samples_per_shortest_wavelength) * float(q_max)
    )
    # The target reciprocal range is not the only spatial constraint: narrow
    # Gaussian axes must themselves be sampled.  This benchmark deliberately
    # enforces both requirements.
    delta_rho = min(fourier_spacing, a / 16.0)
    delta_z = min(fourier_spacing, b / 16.0)
    rho = np.linspace(0.0, rho_max, int(np.ceil(rho_max / delta_rho)) + 1)
    z = np.linspace(0.0, z_max, int(np.ceil(z_max / delta_z)) + 1)
    correlation = np.exp(
        -0.5 * (rho[:, None] / a) ** 2 - 0.5 * (z[None, :] / b) ** 2
    )
    transformed = cylindrical_fourier_bessel_transform(
        rho,
        z,
        correlation,
        correlation,
        q_max,
        q_interpolation_oversampling=q_interpolation_oversampling,
    )
    exact = (
        (2.0 * np.pi) ** 1.5
        * a**2
        * b
        * np.exp(
            -0.5
            * (
                (a * transformed.q_perp[:, None]) ** 2
                + (b * transformed.q_parallel[None, :]) ** 2
            )
        )
    )
    peak = float(np.max(exact))
    active = exact >= float(relative_floor) * peak
    relative = np.abs(transformed.I[active] - exact[active]) / exact[active]
    absolute = np.abs(transformed.I - exact) / peak
    return {
        "maximum_relative_error": float(np.max(relative)),
        "rms_relative_error": float(np.sqrt(np.mean(relative**2))),
        "maximum_peak_normalized_absolute_error": float(np.max(absolute)),
        "minimum_intensity": float(np.min(transformed.I)),
        "radial_nyquist_ratio": transformed.radial_nyquist_ratio,
        "longitudinal_nyquist_ratio": transformed.longitudinal_nyquist_ratio,
    }


def make_domain_angular_kernel(
    domain_alignment: float,
    phi: ArrayLike,
    *,
    n_mu: int = 64,
    n_alpha: int = 128,
) -> DomainAngularKernel:
    """Construct a normalized positive ``Lambda`` detector kernel.

    The returned rows already include the positive Gauss--Legendre ``dmu``
    weights.  Consequently each row sums to one and can be applied with a
    matrix product to intrinsic intensities sampled at ``kernel.mu``.
    """

    alignment = float(domain_alignment)
    phi_values = np.asarray(phi, dtype=float)
    if phi_values.ndim != 1 or phi_values.size == 0 or np.any(~np.isfinite(phi_values)):
        raise ValueError("phi must be a finite nonempty one-dimensional array.")
    if alignment < 0.0 or not np.isfinite(alignment):
        raise ValueError("domain_alignment must be finite and nonnegative.")
    if int(n_alpha) < 8:
        raise ValueError("n_alpha must be at least eight.")
    mu, mu_weights = make_intrinsic_mu_quadrature(n_mu)
    alpha = 2.0 * np.pi * np.arange(int(n_alpha), dtype=float) / int(n_alpha)
    cosine_alpha = np.cos(alpha)
    transverse = np.sqrt(np.maximum(0.0, 1.0 - mu**2))
    kernel_weights = np.empty((phi_values.size, mu.size), dtype=float)
    for phi_index, angle in enumerate(phi_values):
        v = (
            mu[:, None] * np.cos(angle)
            + transverse[:, None] * np.sin(angle) * cosine_alpha[None, :]
        )
        exponent = alignment * p2(v)
        shift = float(np.max(exponent))
        alpha_average = np.mean(np.exp(exponent - shift), axis=1)
        masses = mu_weights * alpha_average
        kernel_weights[phi_index] = masses / np.sum(masses)
    row_sums = np.sum(kernel_weights, axis=1)
    return DomainAngularKernel(
        alignment,
        phi_values.copy(),
        mu,
        mu_weights,
        kernel_weights,
        int(n_alpha),
        float(np.max(np.abs(row_sums - 1.0))),
        float(np.min(kernel_weights)),
    )


def _intrinsic_on_mu_grid(
    result: DirectionalIntensityResult,
    target_mu: np.ndarray,
    *,
    require_nonnegative: bool,
) -> np.ndarray:
    source = np.asarray(result.I, dtype=float)
    if require_nonnegative and np.any(source < 0.0):
        minimum = float(np.min(source))
        raise ValueError(
            "Intrinsic GRF intensity contains negative values "
            f"(minimum={minimum:.6g}); resolve its radial/angular transform "
            "before applying the positive domain average."
        )
    interpolated = PchipInterpolator(result.mu, source, axis=0)(target_mu)
    if require_nonnegative and np.any(interpolated < 0.0):
        raise RuntimeError(
            "PCHIP produced a negative value from nonnegative intrinsic data."
        )
    return np.asarray(interpolated, dtype=float)


def domain_average_directional_intensity(
    result: DirectionalIntensityResult,
    kernel: DomainAngularKernel,
    *,
    require_nonnegative: bool = True,
) -> np.ndarray:
    """Apply a precomputed positive kernel; return shape ``(n_q,n_phi)``."""

    intrinsic = _intrinsic_on_mu_grid(
        result, kernel.mu, require_nonnegative=require_nonnegative
    )
    averaged = intrinsic.T @ kernel.weights.T
    if require_nonnegative and np.any(averaged < 0.0):  # positive sum guard
        raise RuntimeError("Positive domain-kernel averaging produced a negative value.")
    return averaged


def positive_domain_detector_intensity(
    result: DirectionalIntensityResult,
    domain_alignment: float,
    phi: ArrayLike,
    *,
    n_kernel_mu: int = 64,
    n_alpha: int = 128,
    require_nonnegative: bool = True,
) -> tuple[np.ndarray, DomainAngularKernel]:
    """Return positive-kernel detector intensity and the reusable kernel."""

    kernel = make_domain_angular_kernel(
        domain_alignment, phi, n_mu=n_kernel_mu, n_alpha=n_alpha
    )
    if float(domain_alignment) == 0.0:
        if require_nonnegative and np.any(result.I < 0.0):
            raise ValueError("Intrinsic GRF intensity is negative before domain averaging.")
        powder = 0.5 * result.mu_weights @ result.I
        values = np.broadcast_to(powder[:, None], (result.q.size, kernel.phi.size)).copy()
        return values, kernel
    return (
        domain_average_directional_intensity(
            result, kernel, require_nonnegative=require_nonnegative
        ),
        kernel,
    )


def positive_detector_ring_average(
    result: DirectionalIntensityResult,
    domain_alignment: float,
    *,
    n_kernel_mu: int = 64,
    n_alpha: int = 128,
    n_phi: int = 256,
    require_nonnegative: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ring spectrum and its positive pre-averaged ``mu`` kernel."""

    if int(n_phi) < 16:
        raise ValueError("n_phi must be at least 16.")
    phi = 2.0 * np.pi * np.arange(int(n_phi), dtype=float) / int(n_phi)
    kernel = make_domain_angular_kernel(
        domain_alignment, phi, n_mu=n_kernel_mu, n_alpha=n_alpha
    )
    ring_weights = np.mean(kernel.weights, axis=0)
    if float(domain_alignment) == 0.0:
        if require_nonnegative and np.any(result.I < 0.0):
            raise ValueError("Intrinsic GRF intensity is negative before domain averaging.")
        return 0.5 * result.mu_weights @ result.I, ring_weights
    intrinsic = _intrinsic_on_mu_grid(
        result, kernel.mu, require_nonnegative=require_nonnegative
    )
    ring = intrinsic.T @ ring_weights
    if require_nonnegative and np.any(ring < 0.0):
        raise RuntimeError("Positive ring-kernel averaging produced a negative value.")
    return ring, ring_weights


def perfectly_aligned_detector_intensity(
    result: DirectionalIntensityResult,
    phi: ArrayLike,
    *,
    require_nonnegative: bool = True,
) -> np.ndarray:
    """Return the ``Lambda -> infinity`` detector limit."""

    angles = np.asarray(phi, dtype=float)
    target_mu = np.cos(angles)
    intrinsic = _intrinsic_on_mu_grid(
        result, target_mu.ravel(), require_nonnegative=require_nonnegative
    )
    return intrinsic.T.reshape((result.q.size,) + angles.shape)


def perfectly_aligned_ring_average(
    result: DirectionalIntensityResult,
    *,
    n_phi: int = 256,
    require_nonnegative: bool = True,
) -> np.ndarray:
    """Positive Gauss--Chebyshev evaluation of the aligned ring limit."""

    if int(n_phi) < 16:
        raise ValueError("n_phi must be at least 16.")
    index = np.arange(1, int(n_phi) + 1, dtype=float)
    chebyshev_mu = np.cos((2.0 * index - 1.0) * np.pi / (2.0 * int(n_phi)))
    intrinsic = _intrinsic_on_mu_grid(
        result, chebyshev_mu, require_nonnegative=require_nonnegative
    )
    return np.mean(intrinsic, axis=0)


def positive_domain_angular_convergence(
    result: DirectionalIntensityResult,
    domain_alignment: float,
    phi: ArrayLike,
    resolutions: Sequence[tuple[int, int]] = ((32, 64), (48, 96), (64, 128)),
    *,
    require_nonnegative: bool = True,
) -> list[dict[str, float]]:
    """Compare successive positive-kernel ``(n_mu,n_alpha)`` resolutions."""

    diagnostics: list[dict[str, float]] = []
    previous: np.ndarray | None = None
    for n_mu, n_alpha in resolutions:
        values, kernel = positive_domain_detector_intensity(
            result,
            domain_alignment,
            phi,
            n_kernel_mu=int(n_mu),
            n_alpha=int(n_alpha),
            require_nonnegative=require_nonnegative,
        )
        if previous is None:
            relative_change = float("nan")
        else:
            scale = max(float(np.linalg.norm(values)), np.finfo(float).tiny)
            relative_change = float(np.linalg.norm(values - previous) / scale)
        diagnostics.append(
            {
                "n_mu": float(n_mu),
                "n_alpha": float(n_alpha),
                "relative_change": relative_change,
                "normalization_error": kernel.normalization_error,
                "minimum_weight": kernel.minimum_weight,
            }
        )
        previous = values
    return diagnostics


def interpolate_detector_grid(
    q_grid: ArrayLike,
    phi_grid: ArrayLike,
    detector_intensity: ArrayLike,
    q_values: ArrayLike,
    phi_values: ArrayLike,
) -> np.ndarray:
    """Linearly interpolate a periodic detector grid."""

    q = np.asarray(q_grid, dtype=float)
    phi = np.asarray(phi_grid, dtype=float)
    values = np.asarray(detector_intensity, dtype=float)
    if values.shape != (q.size, phi.size):
        raise ValueError("detector_intensity must have shape (n_q,n_phi).")
    order = np.argsort(np.mod(phi, 2.0 * np.pi))
    phi_sorted = np.mod(phi[order], 2.0 * np.pi)
    values_sorted = values[:, order]
    phi_extended = np.concatenate((phi_sorted, [phi_sorted[0] + 2.0 * np.pi]))
    values_extended = np.concatenate((values_sorted, values_sorted[:, :1]), axis=1)
    interpolator = RegularGridInterpolator(
        (q, phi_extended),
        values_extended,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    target_q, target_phi = np.broadcast_arrays(
        np.asarray(q_values, dtype=float), np.asarray(phi_values, dtype=float)
    )
    points = np.column_stack(
        (target_q.ravel(), np.mod(target_phi.ravel(), 2.0 * np.pi))
    )
    return interpolator(points).reshape(target_q.shape)


def interpolate_positive_detector_grid(
    q_grid: ArrayLike,
    phi_grid: ArrayLike,
    detector_intensity: ArrayLike,
    q_values: ArrayLike,
    phi_values: ArrayLike,
) -> np.ndarray:
    """Positivity-preserving linear interpolation of a periodic detector grid."""

    values = np.asarray(detector_intensity, dtype=float)
    if np.any(values < 0.0):
        raise ValueError("detector_intensity must be nonnegative before interpolation.")
    return interpolate_detector_grid(
        q_grid, phi_grid, values, q_values, phi_values
    )


def compute_single_domain_legendre_intensity(
    r_grid: ArrayLike,
    q_grid: ArrayLike,
    spectrum: RadialSpectrum,
    thickness: float = 0.0,
    *,
    gamma: float = DEFAULT_GAMMA,
    l_max: int = 12,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_mu: int = DEFAULT_N_MU,
    n_thickness_quadrature: int = 3,
    n_samp: int = DEFAULT_N_SAMP,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    point_chunk_size: int = 16,
    jitter_scale: float = 1.0e-12,
    r_taper_start: float | None = None,
    angular_refinement: Sequence[tuple[float, int, int]] | None = None,
    decorrelation_cutoff: float | None = None,
    surface_result: SurfaceCorrelationResult | None = None,
    progress: bool = True,
) -> LegendreIntensityResult:
    """Compute a single-domain ``I_Gamma(Q,mu)`` Legendre expansion.

    ``Gamma`` is applied only to the microscopic random-wave spectrum.  No
    macroscopic domain ODF is used here, so the returned coefficients can be
    reused for any number of ``Lambda`` values.

    At zero thickness the function transforms the directional six-dimensional
    Kac--Rice surface correlation.  At positive thickness it samples the same
    conditioned 18-dimensional gradient--Hessian law as the existing powder
    estimator.  Both curvature Jacobians stay inside the pair expectation;
    their detector-direction projection is analytical, leaving only the
    normal-coordinate quadrature and the existing ``(r,mu_r)`` integration.
    The zero-thickness result is an exact control variate.
    """

    start_time = time.perf_counter()
    r = np.asarray(r_grid, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    thickness = float(thickness)
    l_max = int(l_max)
    if r.ndim != 1 or r.size < 4 or np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_grid must contain at least four finite positive values.")
    if np.any(np.diff(r) <= 0.0):
        raise ValueError("r_grid must increase strictly.")
    if q.ndim != 1 or q.size == 0 or np.any(~np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    if thickness < 0.0 or l_max < 0:
        raise ValueError("thickness and l_max must be nonnegative.")
    if r_taper_start is None:
        r_taper_start = 0.8 * float(r[-1])
    r_taper_start = float(r_taper_start)
    if not (float(r[0]) <= r_taper_start < float(r[-1])):
        raise ValueError("r_taper_start must lie inside the r grid.")
    n_thickness_quadrature = int(n_thickness_quadrature)
    if n_thickness_quadrature < 2:
        raise ValueError("n_thickness_quadrature must be at least two.")

    ell = np.arange(0, l_max + 1, 2, dtype=int)
    physical_thickness = thickness * np.pi / np.sqrt(spectrum.mean_k2)
    # An isotropic microscopic field has no domain axis.  Reuse the established
    # curvature-aware powder path and set all higher modes identically to zero.
    # This branch also avoids computing the six-dimensional control twice.
    if thickness > 0.0 and np.isclose(float(gamma), 0.0):
        powder = compute_thickness_scattering(
            r,
            q,
            spectrum,
            thickness,
            gamma=gamma,
            n_u=n_u,
            n_phi=n_phi,
            n_mu=n_mu,
            n_thickness_quadrature=n_thickness_quadrature,
            n_samp=n_samp,
            use_qmc=use_qmc,
            random_seed=random_seed,
            point_chunk_size=point_chunk_size,
            jitter_scale=jitter_scale,
            r_taper_start=r_taper_start,
            angular_refinement=angular_refinement,
            decorrelation_cutoff=decorrelation_cutoff,
            progress=progress,
        )
        coefficients = np.zeros((ell.size, q.size), dtype=float)
        coefficients_raw = np.zeros_like(coefficients)
        coefficients[0] = powder.I
        coefficients_raw[0] = powder.I_raw
        tail_offset = np.zeros_like(coefficients)
        tail_offset[0] = powder.tail_offset
        return LegendreIntensityResult(
            r,
            q,
            ell,
            coefficients,
            coefficients_raw,
            powder.window,
            tail_offset,
            float(gamma),
            thickness,
            physical_thickness,
            int(n_samp),
            1,
            n_thickness_quadrature,
            float(time.perf_counter() - start_time),
        )

    if surface_result is None:
        base_surface = compute_surface_correlation(
            r,
            spectrum,
            gamma=gamma,
            n_u=n_u,
            n_phi=n_phi,
            n_mu=n_mu,
            n_samp=n_samp,
            use_qmc=use_qmc,
            random_seed=random_seed,
            point_chunk_size=point_chunk_size,
            jitter_scale=jitter_scale,
            progress=False,
            angular_refinement=angular_refinement,
            decorrelation_cutoff=decorrelation_cutoff,
        )
    else:
        base_surface = surface_result
        if base_surface.r.shape != r.shape or not np.allclose(base_surface.r, r):
            raise ValueError("surface_result must use the supplied r_grid.")
        if not np.isclose(base_surface.gamma, gamma):
            raise ValueError("surface_result must use the supplied gamma.")
    base = legendre_intensity_from_surface_correlation(
        base_surface, q, l_max=l_max, r_taper_start=r_taper_start
    )
    if thickness == 0.0:
        return LegendreIntensityResult(
            base.r,
            base.q,
            base.ell,
            base.coefficients,
            base.coefficients_raw,
            base.window,
            base.tail_offset,
            base.gamma,
            0.0,
            0.0,
            base.n_samp,
            base.n_mu,
            0,
            float(time.perf_counter() - start_time),
        )

    mu, mu_weights = make_powder_mu_quadrature(n_mu)
    r_directions = np.column_stack(
        (np.sqrt(np.maximum(0.0, 1.0 - mu**2)), np.zeros_like(mu), mu)
    )
    vectors = r[:, None, None] * r_directions[None, :, :]
    cutoff = float(r[-1]) if decorrelation_cutoff is None else float(decorrelation_cutoff)
    if not (0.0 < cutoff <= float(r[-1])):
        raise ValueError("decorrelation_cutoff must be positive and no larger than max(r_grid).")
    if angular_refinement is None:
        refinement = [(cutoff, int(n_u), int(n_phi))]
    else:
        refinement = [
            (float(limit), int(order_u), int(order_phi))
            for limit, order_u, order_phi in angular_refinement
        ]
        if not refinement or np.any(np.diff([item[0] for item in refinement]) <= 0.0):
            raise ValueError("angular_refinement upper-r limits must increase strictly.")
        if refinement[-1][0] < cutoff:
            raise ValueError("angular_refinement must cover the decorrelation cutoff.")
    finest_u = max(item[1] for item in refinement)
    finest_phi = max(item[2] for item in refinement)
    origin = evaluate_covariance(
        np.zeros((1, 3)),
        spectrum,
        gamma=gamma,
        n_u=finest_u,
        n_phi=finest_phi,
        point_chunk_size=point_chunk_size,
        derivative_order=4,
    )
    origin_hessian_covariance = np.asarray(origin.hessian_covariance, dtype=float)
    covariance_g = np.zeros((r.size, mu.size), dtype=float)
    covariance_gradient = np.zeros((r.size, mu.size, 3), dtype=float)
    covariance_hessian = np.zeros((r.size, mu.size, 3, 3), dtype=float)
    covariance_third = np.zeros((r.size, mu.size, 3, 3, 3), dtype=float)
    covariance_fourth = np.zeros((r.size, mu.size, 3, 3, 3, 3), dtype=float)
    lower_limit = -np.inf
    for upper_limit, order_u, order_phi in refinement:
        band = (r > lower_limit) & (r <= min(upper_limit, cutoff))
        if np.any(band):
            evaluated = evaluate_covariance(
                vectors[band],
                spectrum,
                gamma=gamma,
                n_u=order_u,
                n_phi=order_phi,
                point_chunk_size=point_chunk_size,
                derivative_order=4,
            )
            covariance_g[band] = evaluated.g
            covariance_gradient[band] = evaluated.gradient
            covariance_hessian[band] = evaluated.hessian
            covariance_third[band] = evaluated.third_derivative
            covariance_fourth[band] = evaluated.fourth_derivative
        lower_limit = upper_limit
        if upper_limit >= cutoff:
            break

    z = standard_normal_samples(
        n_samp, dimension=18, use_qmc=use_qmc, random_seed=random_seed
    )
    one_covariance = one_point_gradient_hessian_covariance(
        origin.gradient_covariance, origin_hessian_covariance
    )
    one_factor, _ = _covariance_factor(one_covariance, jitter_scale)
    independent0 = z[:, :9] @ one_factor.T
    independent1 = z[:, 9:] @ one_factor.T
    independent_grad0 = independent0[:, :3]
    independent_grad1 = independent1[:, :3]
    independent_norm0 = np.linalg.norm(independent_grad0, axis=1)
    independent_norm1 = np.linalg.norm(independent_grad1, axis=1)
    independent_normal0, independent_mean0, independent_gaussian0, _ = implicit_surface_geometry(
        independent_grad0, _expand_hessian(independent0[:, 3:])
    )
    independent_normal1, independent_mean1, independent_gaussian1, _ = implicit_surface_geometry(
        independent_grad1, _expand_hessian(independent1[:, 3:])
    )
    p_zero_squared = 1.0 / (2.0 * np.pi)
    correction_qr = np.zeros((ell.size, q.size, r.size), dtype=float)
    report_every = max(1, r.size // 20)
    for radius_index, radius in enumerate(r):
        if radius > cutoff:
            continue
        for direction_index, direction_weight in enumerate(mu_weights):
            sigma = conditional_gradient_hessian_covariance(
                covariance_g[radius_index, direction_index],
                covariance_gradient[radius_index, direction_index],
                covariance_hessian[radius_index, direction_index],
                covariance_third[radius_index, direction_index],
                covariance_fourth[radius_index, direction_index],
                origin.gradient_covariance,
                origin_hessian_covariance,
            )
            factor, _ = _covariance_factor(sigma, jitter_scale)
            samples = z @ factor.T
            gradient0 = samples[:, :3]
            gradient1 = samples[:, 9:12]
            norm0 = np.linalg.norm(gradient0, axis=1)
            norm1 = np.linalg.norm(gradient1, axis=1)
            normal0, mean0, gaussian0, _ = implicit_surface_geometry(
                gradient0, _expand_hessian(samples[:, 3:9])
            )
            normal1, mean1, gaussian1, _ = implicit_surface_geometry(
                gradient1, _expand_hessian(samples[:, 12:18])
            )
            separation = vectors[radius_index, direction_index]
            pair_kernel = thickness_legendre_kernel(
                q,
                separation,
                normal0,
                mean0,
                gaussian0,
                normal1,
                mean1,
                gaussian1,
                physical_thickness,
                ell,
                n_s=n_thickness_quadrature,
            )
            independent_kernel = thickness_legendre_kernel(
                q,
                separation,
                independent_normal0,
                independent_mean0,
                independent_gaussian0,
                independent_normal1,
                independent_mean1,
                independent_gaussian1,
                physical_thickness,
                ell,
                n_s=n_thickness_quadrature,
            )
            base_kernel = np.empty((ell.size, q.size), dtype=float)
            for order_index, order in enumerate(ell):
                base_kernel[order_index] = (
                    (2 * order + 1)
                    * (-1.0) ** (order // 2)
                    * eval_legendre(int(order), mu[direction_index])
                    * spherical_jn(int(order), q * radius)
                )
            denominator = max(
                1.0 - covariance_g[radius_index, direction_index] ** 2,
                np.finfo(float).tiny,
            )
            p_pair = 1.0 / (2.0 * np.pi * np.sqrt(denominator))
            pair_correction = p_pair * np.mean(
                norm0[:, None, None]
                * norm1[:, None, None]
                * (pair_kernel - base_kernel[None, :, :]),
                axis=0,
            )
            independent_correction = p_zero_squared * np.mean(
                independent_norm0[:, None, None]
                * independent_norm1[:, None, None]
                * (independent_kernel - base_kernel[None, :, :]),
                axis=0,
            )
            correction_qr[:, :, radius_index] += float(direction_weight) * (
                pair_correction - independent_correction
            )
        if progress and ((radius_index + 1) % report_every == 0 or radius_index + 1 == r.size):
            print(
                f"single-domain thickness modes: {radius_index + 1}/{r.size} r values "
                f"({time.perf_counter() - start_time:.1f}s)"
            )

    tail = r >= r_taper_start
    correction_tail_offset = np.trapezoid(
        correction_qr[:, :, tail], x=r[tail], axis=2
    ) / (r[tail][-1] - r[tail][0])
    correction_qr = correction_qr - correction_tail_offset[:, :, None]
    window = _line.tail_window(r, r_taper_start, float(r[-1]))
    radial_weight = 4.0 * np.pi * r[None, None, :] ** 2
    correction_raw = simpson(radial_weight * correction_qr, x=r, axis=2)
    correction = simpson(
        radial_weight * correction_qr * window[None, None, :], x=r, axis=2
    )
    return LegendreIntensityResult(
        r,
        q,
        ell,
        base.coefficients + correction,
        base.coefficients_raw + correction_raw,
        window,
        correction_tail_offset,
        float(gamma),
        thickness,
        physical_thickness,
        int(n_samp),
        int(n_mu),
        n_thickness_quadrature,
        float(time.perf_counter() - start_time),
    )


def compute_single_domain_directional_intensity(
    r_grid: ArrayLike,
    q_grid: ArrayLike,
    spectrum: RadialSpectrum,
    thickness: float = 0.0,
    *,
    gamma: float = DEFAULT_GAMMA,
    n_intrinsic_mu: int = 65,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_mu: int = DEFAULT_N_MU,
    n_thickness_quadrature: int = 3,
    n_samp: int = DEFAULT_N_SAMP,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    point_chunk_size: int = 16,
    q_chunk_size: int = 8,
    jitter_scale: float = 1.0e-12,
    r_taper_start: float | None = None,
    angular_refinement: Sequence[tuple[float, int, int]] | None = None,
    decorrelation_cutoff: float | None = None,
    surface_result: SurfaceCorrelationResult | None = None,
    progress: bool = True,
) -> DirectionalIntensityResult:
    """Compute intrinsic ``I_Gamma(Q,mu)`` without a Legendre reconstruction.

    At positive thickness, gradients and Hessians are drawn from the same
    conditioned 18-D Gaussian law as :func:`compute_thickness_scattering`.
    Both tubular Jacobians remain inside the expectation.  The endpoint-pair
    common azimuth is integrated analytically by
    :func:`directional_thickness_kernel`.
    """

    start_time = time.perf_counter()
    r = np.asarray(r_grid, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    thickness = float(thickness)
    if r.ndim != 1 or r.size < 4 or np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
        raise ValueError("r_grid must contain at least four increasing positive values.")
    if q.ndim != 1 or q.size == 0 or np.any(q < 0.0) or np.any(~np.isfinite(q)):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    if thickness < 0.0 or int(q_chunk_size) < 1:
        raise ValueError("thickness must be nonnegative and q_chunk_size positive.")
    if r_taper_start is None:
        r_taper_start = 0.8 * float(r[-1])
    r_taper_start = float(r_taper_start)
    intrinsic_mu, intrinsic_mu_weights = make_intrinsic_mu_quadrature(n_intrinsic_mu)
    physical_thickness = thickness * np.pi / np.sqrt(spectrum.mean_k2)

    if thickness > 0.0 and np.isclose(float(gamma), 0.0):
        powder = compute_thickness_scattering(
            r,
            q,
            spectrum,
            thickness,
            gamma=gamma,
            n_u=n_u,
            n_phi=n_phi,
            n_mu=n_mu,
            n_thickness_quadrature=n_thickness_quadrature,
            n_samp=n_samp,
            use_qmc=use_qmc,
            random_seed=random_seed,
            point_chunk_size=point_chunk_size,
            jitter_scale=jitter_scale,
            r_taper_start=r_taper_start,
            angular_refinement=angular_refinement,
            decorrelation_cutoff=decorrelation_cutoff,
            progress=progress,
        )
        values = np.broadcast_to(powder.I, (intrinsic_mu.size, q.size)).copy()
        raw = np.broadcast_to(powder.I_raw, values.shape).copy()
        offsets = np.broadcast_to(powder.tail_offset, values.shape).copy()
        return DirectionalIntensityResult(
            r,
            q,
            intrinsic_mu,
            intrinsic_mu_weights,
            values,
            raw,
            powder.window,
            offsets,
            float(gamma),
            thickness,
            physical_thickness,
            int(n_samp),
            1,
            int(n_thickness_quadrature),
            float(time.perf_counter() - start_time),
        )

    if surface_result is None:
        base_surface = compute_surface_correlation(
            r,
            spectrum,
            gamma=gamma,
            n_u=n_u,
            n_phi=n_phi,
            n_mu=n_mu,
            n_samp=n_samp,
            use_qmc=use_qmc,
            random_seed=random_seed,
            point_chunk_size=point_chunk_size,
            jitter_scale=jitter_scale,
            progress=False,
            angular_refinement=angular_refinement,
            decorrelation_cutoff=decorrelation_cutoff,
        )
    else:
        base_surface = surface_result
        if base_surface.r.shape != r.shape or not np.allclose(base_surface.r, r):
            raise ValueError("surface_result must use the supplied r_grid.")
        if not np.isclose(base_surface.gamma, gamma):
            raise ValueError("surface_result must use the supplied gamma.")
    base = directional_intensity_from_surface_correlation(
        base_surface,
        q,
        n_intrinsic_mu=n_intrinsic_mu,
        r_taper_start=r_taper_start,
        q_chunk_size=max(1, int(q_chunk_size)),
    )
    if thickness == 0.0:
        return DirectionalIntensityResult(
            base.r,
            base.q,
            base.mu,
            base.mu_weights,
            base.I,
            base.I_raw,
            base.window,
            base.tail_offset,
            base.gamma,
            0.0,
            0.0,
            base.n_samp,
            base.n_separation_mu,
            0,
            float(time.perf_counter() - start_time),
        )

    separation_mu, separation_weights = make_powder_mu_quadrature(n_mu)
    separation_directions = np.column_stack(
        (
            np.sqrt(np.maximum(0.0, 1.0 - separation_mu**2)),
            np.zeros_like(separation_mu),
            separation_mu,
        )
    )
    vectors = r[:, None, None] * separation_directions[None, :, :]
    cutoff = float(r[-1]) if decorrelation_cutoff is None else float(decorrelation_cutoff)
    if not (0.0 < cutoff <= float(r[-1])):
        raise ValueError("decorrelation_cutoff must lie in (0,max(r_grid)].")
    if angular_refinement is None:
        refinement = [(cutoff, int(n_u), int(n_phi))]
    else:
        refinement = [
            (float(limit), int(order_u), int(order_phi))
            for limit, order_u, order_phi in angular_refinement
        ]
        if not refinement or np.any(np.diff([item[0] for item in refinement]) <= 0.0):
            raise ValueError("angular_refinement limits must increase strictly.")
        if refinement[-1][0] < cutoff:
            raise ValueError("angular_refinement must cover decorrelation_cutoff.")
    finest_u = max(item[1] for item in refinement)
    finest_phi = max(item[2] for item in refinement)
    origin = evaluate_covariance(
        np.zeros((1, 3)),
        spectrum,
        gamma=gamma,
        n_u=finest_u,
        n_phi=finest_phi,
        point_chunk_size=point_chunk_size,
        derivative_order=4,
    )
    origin_hessian_covariance = np.asarray(origin.hessian_covariance, dtype=float)
    covariance_g = np.zeros((r.size, separation_mu.size), dtype=float)
    covariance_gradient = np.zeros((r.size, separation_mu.size, 3), dtype=float)
    covariance_hessian = np.zeros((r.size, separation_mu.size, 3, 3), dtype=float)
    covariance_third = np.zeros((r.size, separation_mu.size, 3, 3, 3), dtype=float)
    covariance_fourth = np.zeros((r.size, separation_mu.size, 3, 3, 3, 3), dtype=float)
    lower_limit = -np.inf
    for upper_limit, order_u, order_phi in refinement:
        band = (r > lower_limit) & (r <= min(upper_limit, cutoff))
        if np.any(band):
            evaluated = evaluate_covariance(
                vectors[band],
                spectrum,
                gamma=gamma,
                n_u=order_u,
                n_phi=order_phi,
                point_chunk_size=point_chunk_size,
                derivative_order=4,
            )
            covariance_g[band] = evaluated.g
            covariance_gradient[band] = evaluated.gradient
            covariance_hessian[band] = evaluated.hessian
            covariance_third[band] = evaluated.third_derivative
            covariance_fourth[band] = evaluated.fourth_derivative
        lower_limit = upper_limit
        if upper_limit >= cutoff:
            break

    z = standard_normal_samples(
        n_samp, dimension=18, use_qmc=use_qmc, random_seed=random_seed
    )
    one_covariance = one_point_gradient_hessian_covariance(
        origin.gradient_covariance, origin_hessian_covariance
    )
    one_factor, _ = _covariance_factor(one_covariance, jitter_scale)
    independent0 = z[:, :9] @ one_factor.T
    independent1 = z[:, 9:] @ one_factor.T
    independent_gradient0 = independent0[:, :3]
    independent_gradient1 = independent1[:, :3]
    independent_norm0 = np.linalg.norm(independent_gradient0, axis=1)
    independent_norm1 = np.linalg.norm(independent_gradient1, axis=1)
    independent_normal0, independent_mean0, independent_gaussian0, _ = implicit_surface_geometry(
        independent_gradient0, _expand_hessian(independent0[:, 3:])
    )
    independent_normal1, independent_mean1, independent_gaussian1, _ = implicit_surface_geometry(
        independent_gradient1, _expand_hessian(independent1[:, 3:])
    )
    p_zero_squared = 1.0 / (2.0 * np.pi)
    eta_unique, eta_inverse = np.unique(np.abs(intrinsic_mu), return_inverse=True)
    correction_qr = np.zeros((eta_unique.size, q.size, r.size), dtype=float)
    report_every = max(1, r.size // 20)
    for radius_index, radius in enumerate(r):
        if radius > cutoff:
            continue
        for direction_index, direction_weight in enumerate(separation_weights):
            sigma = conditional_gradient_hessian_covariance(
                covariance_g[radius_index, direction_index],
                covariance_gradient[radius_index, direction_index],
                covariance_hessian[radius_index, direction_index],
                covariance_third[radius_index, direction_index],
                covariance_fourth[radius_index, direction_index],
                origin.gradient_covariance,
                origin_hessian_covariance,
            )
            factor, _ = _covariance_factor(sigma, jitter_scale)
            samples = z @ factor.T
            gradient0 = samples[:, :3]
            gradient1 = samples[:, 9:12]
            norm0 = np.linalg.norm(gradient0, axis=1)
            norm1 = np.linalg.norm(gradient1, axis=1)
            normal0, mean0, gaussian0, _ = implicit_surface_geometry(
                gradient0, _expand_hessian(samples[:, 3:9])
            )
            normal1, mean1, gaussian1, _ = implicit_surface_geometry(
                gradient1, _expand_hessian(samples[:, 12:18])
            )
            denominator = max(
                1.0 - covariance_g[radius_index, direction_index] ** 2,
                np.finfo(float).tiny,
            )
            p_pair = 1.0 / (2.0 * np.pi * np.sqrt(denominator))
            separation = vectors[radius_index, direction_index]
            for q_start in range(0, q.size, int(q_chunk_size)):
                q_stop = min(q.size, q_start + int(q_chunk_size))
                local_q = q[q_start:q_stop]
                pair_kernel = directional_thickness_kernel(
                    local_q,
                    eta_unique,
                    separation,
                    normal0,
                    mean0,
                    gaussian0,
                    normal1,
                    mean1,
                    gaussian1,
                    physical_thickness,
                    n_s=n_thickness_quadrature,
                )
                independent_kernel = directional_thickness_kernel(
                    local_q,
                    eta_unique,
                    separation,
                    independent_normal0,
                    independent_mean0,
                    independent_gaussian0,
                    independent_normal1,
                    independent_mean1,
                    independent_gaussian1,
                    physical_thickness,
                    n_s=n_thickness_quadrature,
                )
                base_kernel = directional_thickness_kernel(
                    local_q,
                    eta_unique,
                    separation,
                    normal0[:1],
                    mean0[:1],
                    gaussian0[:1],
                    normal1[:1],
                    mean1[:1],
                    gaussian1[:1],
                    0.0,
                    n_s=2,
                )[0]
                pair_correction = p_pair * np.mean(
                    norm0[:, None, None]
                    * norm1[:, None, None]
                    * (pair_kernel - base_kernel[None, :, :]),
                    axis=0,
                )
                independent_correction = p_zero_squared * np.mean(
                    independent_norm0[:, None, None]
                    * independent_norm1[:, None, None]
                    * (independent_kernel - base_kernel[None, :, :]),
                    axis=0,
                )
                correction_qr[:, q_start:q_stop, radius_index] += float(
                    direction_weight
                ) * (pair_correction - independent_correction)
        if progress and ((radius_index + 1) % report_every == 0 or radius_index + 1 == r.size):
            print(
                f"single-domain direct thickness: {radius_index + 1}/{r.size} "
                f"r values ({time.perf_counter() - start_time:.1f}s)"
            )

    tail = r >= r_taper_start
    correction_offset = np.trapezoid(
        correction_qr[:, :, tail], x=r[tail], axis=2
    ) / (r[tail][-1] - r[tail][0])
    correction_qr = correction_qr - correction_offset[:, :, None]
    window = _line.tail_window(r, r_taper_start, float(r[-1]))
    radial_weight = 4.0 * np.pi * r[None, None, :] ** 2
    correction_raw_unique = simpson(
        radial_weight * correction_qr, x=r, axis=2
    )
    correction_unique = simpson(
        radial_weight * correction_qr * window[None, None, :], x=r, axis=2
    )
    correction = correction_unique[eta_inverse]
    correction_raw = correction_raw_unique[eta_inverse]
    return DirectionalIntensityResult(
        r,
        q,
        intrinsic_mu,
        intrinsic_mu_weights,
        base.I + correction,
        base.I_raw + correction_raw,
        window,
        correction_offset[eta_inverse],
        float(gamma),
        thickness,
        physical_thickness,
        int(n_samp),
        int(n_mu),
        int(n_thickness_quadrature),
        float(time.perf_counter() - start_time),
    )


def compute_thickness_scattering(
    r_grid: ArrayLike,
    q_grid: ArrayLike,
    spectrum: RadialSpectrum,
    thickness: float = 0.0,
    *,
    gamma: float = DEFAULT_GAMMA,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_mu: int = DEFAULT_N_MU,
    n_thickness_quadrature: int = 4,
    n_samp: int = DEFAULT_N_SAMP,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    thickness_sampling: str = "gaussian",
    importance_scale: float = 0.35,
    point_chunk_size: int = 16,
    jitter_scale: float = 1.0e-12,
    r_taper_start: float | None = None,
    angular_refinement: Sequence[tuple[float, int, int]] | None = None,
    decorrelation_cutoff: float | None = None,
    directional_decorrelation_tolerance: float | None = None,
    directional_taper_factor: float = 10.0,
    progress: bool = True,
) -> ThicknessScatteringResult:
    """Compute curvature-corrected finite-thickness powder scattering.

    ``thickness`` is ``d_z / (pi/k_rms)``.  For positive thickness the local
    factors at both endpoints remain inside the conditioned 18-D Gaussian
    expectation, and the wavevector-direction average is performed before
    radial integration.  The returned intensity is normalized by
    ``(Delta rho*d_z)**2``.  At exactly zero thickness this function delegates
    to the original six-dimensional surface calculation.

    ``thickness_sampling='gradient_importance'`` uses a four-component
    defensive Gaussian mixture for the endpoint gradients.  Three narrowed
    components oversample configurations in which one or both gradient norms
    are small, while exact likelihood-ratio weights preserve the conditional
    Gaussian expectation.  ``importance_scale`` is the standard-deviation
    ratio of a narrowed endpoint; values around 0.3--0.5 are useful for the
    curvature-dominated thick-layer correction.

    If ``directional_decorrelation_tolerance`` is supplied, the normalized
    two-endpoint gradient--Hessian dependence is monitored separately for
    every powder direction.  Once its monotone tail envelope falls below the
    requested tolerance, that direction is replaced by its exactly
    independent control and no further 18-D samples are drawn.  A cosine
    taper begins at ``directional_taper_factor`` times the tolerance to avoid
    a hard radial cutoff.  This is especially effective for aligned spectra,
    whose longitudinal and transverse correlation lengths differ strongly.

    The construction is a local tubular-neighborhood model.  It neither clips
    overlapping layers nor applies an empirical self-avoidance correction;
    inspect ``curvature_diagnostics.invalid_tube_fraction`` before treating a
    thick-layer result as geometrically reliable.
    """

    thickness = float(thickness)
    if thickness < 0.0:
        raise ValueError("thickness must be nonnegative.")
    thickness_sampling = str(thickness_sampling).lower()
    if thickness_sampling not in {"gaussian", "gradient_importance"}:
        raise ValueError(
            "thickness_sampling must be 'gaussian' or 'gradient_importance'."
        )
    if not (0.0 < float(importance_scale) <= 1.0):
        raise ValueError("importance_scale must lie in (0, 1].")
    if directional_decorrelation_tolerance is not None:
        directional_decorrelation_tolerance = float(
            directional_decorrelation_tolerance
        )
        if not (0.0 < directional_decorrelation_tolerance < 1.0):
            raise ValueError(
                "directional_decorrelation_tolerance must lie in (0, 1)."
            )
        if float(directional_taper_factor) <= 1.0:
            raise ValueError("directional_taper_factor must exceed one.")
    r = np.asarray(r_grid, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    if r.ndim != 1 or r.size < 2 or np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_grid must be a finite positive one-dimensional array.")
    if q.ndim != 1 or q.size == 0 or np.any(~np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    if r_taper_start is None:
        r_taper_start = 0.8 * float(r[-1])
    r_taper_start = float(r_taper_start)
    if not (float(r[0]) <= r_taper_start < float(r[-1])):
        raise ValueError("r_taper_start must lie inside the r grid.")

    if thickness == 0.0:
        surface = compute_surface_correlation(
            r,
            spectrum,
            gamma=gamma,
            n_u=n_u,
            n_phi=n_phi,
            n_mu=n_mu,
            n_samp=n_samp,
            use_qmc=use_qmc,
            random_seed=random_seed,
            point_chunk_size=point_chunk_size,
            jitter_scale=jitter_scale,
            progress=progress,
            angular_refinement=angular_refinement,
            decorrelation_cutoff=decorrelation_cutoff,
        )
        intensity = intensity_from_correlation(
            surface, q, r_taper_start=r_taper_start, r_max=float(r[-1])
        )
        unavailable = CurvatureDiagnostics(
            float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0.0
        )
        return ThicknessScatteringResult(
            r,
            q,
            0.0,
            0.0,
            float(gamma),
            surface.C_powder,
            surface.C_powder_standard_error,
            surface.background,
            surface.rho0,
            surface.rho0_standard_error,
            0.0,
            0.0,
            intensity.I,
            intensity.I_raw,
            np.full(q.shape, intensity.tail_offset, dtype=float),
            intensity.window,
            unavailable,
            int(n_samp),
            0,
            surface.min_conditional_eigenvalue,
            surface.elapsed_seconds,
        )

    start_time = time.perf_counter()
    physical_thickness = thickness * np.pi / np.sqrt(spectrum.mean_k2)
    # Use the original six-dimensional estimator as an exact control variate.
    # The 18-D path then estimates only F0*conj(F1)-1, which vanishes smoothly
    # with thickness and greatly improves the small-thickness limit.
    base_surface = compute_surface_correlation(
        r,
        spectrum,
        gamma=gamma,
        n_u=n_u,
        n_phi=n_phi,
        n_mu=n_mu,
        n_samp=n_samp,
        use_qmc=use_qmc,
        random_seed=random_seed,
        point_chunk_size=point_chunk_size,
        jitter_scale=jitter_scale,
        progress=False,
        angular_refinement=angular_refinement,
        decorrelation_cutoff=decorrelation_cutoff,
    )
    base_intensity = compute_powder_intensity(
        r,
        base_surface.C_powder,
        q,
        base_surface.rho0,
        r_taper_start=r_taper_start,
        background=base_surface.background,
    )
    isotropic = np.isclose(float(gamma), 0.0)
    if isotropic:
        mu = np.array([0.0], dtype=float)
        mu_weights = np.array([1.0], dtype=float)
    else:
        mu, mu_weights = make_powder_mu_quadrature(n_mu)
    transverse = np.sqrt(np.maximum(0.0, 1.0 - mu**2))
    r_directions = np.column_stack((transverse, np.zeros_like(mu), mu))
    vectors = r[:, None, None] * r_directions[None, :, :]
    n_thickness_quadrature = int(n_thickness_quadrature)
    if n_thickness_quadrature < 2:
        raise ValueError("n_thickness_quadrature must be at least two.")

    cutoff = float(r[-1]) if decorrelation_cutoff is None else float(decorrelation_cutoff)
    if not (0.0 < cutoff <= float(r[-1])):
        raise ValueError("decorrelation_cutoff must be positive and no larger than max(r_grid).")
    if angular_refinement is None:
        refinement = [(cutoff, int(n_u), int(n_phi))]
    else:
        refinement = [
            (float(limit), int(order_u), int(order_phi))
            for limit, order_u, order_phi in angular_refinement
        ]
        if not refinement or any(limit <= 0.0 for limit, _, _ in refinement):
            raise ValueError("angular_refinement must contain positive upper-r limits.")
        if np.any(np.diff([item[0] for item in refinement]) <= 0.0):
            raise ValueError("angular_refinement upper-r limits must increase strictly.")
        if refinement[-1][0] < cutoff:
            raise ValueError("angular_refinement must cover the decorrelation cutoff.")
    finest_u = max(item[1] for item in refinement)
    finest_phi = max(item[2] for item in refinement)
    origin = evaluate_covariance(
        np.zeros((1, 3)),
        spectrum,
        gamma=gamma,
        n_u=finest_u,
        n_phi=finest_phi,
        point_chunk_size=point_chunk_size,
        derivative_order=4,
    )
    origin_hessian_covariance = np.asarray(origin.hessian_covariance, dtype=float)

    covariance_g = np.zeros((r.size, mu.size), dtype=float)
    covariance_gradient = np.zeros((r.size, mu.size, 3), dtype=float)
    covariance_hessian = np.zeros((r.size, mu.size, 3, 3), dtype=float)
    covariance_third = np.zeros((r.size, mu.size, 3, 3, 3), dtype=float)
    covariance_fourth = np.zeros((r.size, mu.size, 3, 3, 3, 3), dtype=float)
    lower_limit = -np.inf
    for upper_limit, order_u, order_phi in refinement:
        band = (r > lower_limit) & (r <= min(upper_limit, cutoff))
        if np.any(band):
            evaluated = evaluate_covariance(
                vectors[band],
                spectrum,
                gamma=gamma,
                n_u=order_u,
                n_phi=order_phi,
                point_chunk_size=point_chunk_size,
                derivative_order=4,
            )
            covariance_g[band] = evaluated.g
            covariance_gradient[band] = evaluated.gradient
            covariance_hessian[band] = evaluated.hessian
            covariance_third[band] = evaluated.third_derivative
            covariance_fourth[band] = evaluated.fourth_derivative
        lower_limit = upper_limit
        if upper_limit >= cutoff:
            break

    one_covariance = one_point_gradient_hessian_covariance(
        origin.gradient_covariance, origin_hessian_covariance
    )
    one_factor, one_minimum = _covariance_factor(one_covariance, jitter_scale)
    independent_covariance = np.block(
        [
            [one_covariance, np.zeros_like(one_covariance)],
            [np.zeros_like(one_covariance), one_covariance],
        ]
    )
    importance_components: np.ndarray | None = None
    if thickness_sampling == "gradient_importance":
        z, importance_components = _importance_normal_blocks(
            n_samp,
            use_qmc=use_qmc,
            random_seed=random_seed,
        )
        (
            independent_samples,
            independent_weights,
            minimum_importance_ess,
            maximum_importance_weight,
            independent_minimum,
        ) = _gradient_importance_samples(
            independent_covariance,
            z,
            importance_components,
            importance_scale=importance_scale,
            jitter_scale=jitter_scale,
        )
        one_minimum = min(one_minimum, independent_minimum)
        independent0 = independent_samples[:, :9]
        independent1 = independent_samples[:, 9:]
    else:
        z = standard_normal_samples(
            n_samp,
            dimension=18,
            use_qmc=use_qmc,
            random_seed=random_seed,
        )
        independent0 = z[:, :9] @ one_factor.T
        independent1 = z[:, 9:] @ one_factor.T
        independent_weights = np.ones(int(n_samp), dtype=float)
        minimum_importance_ess = float(n_samp)
        maximum_importance_weight = 1.0
    independent_grad0 = independent0[:, :3]
    independent_grad1 = independent1[:, :3]
    independent_hess0 = _expand_hessian(independent0[:, 3:])
    independent_hess1 = _expand_hessian(independent1[:, 3:])
    independent_norm0 = np.linalg.norm(independent_grad0, axis=1)
    independent_norm1 = np.linalg.norm(independent_grad1, axis=1)
    independent_geometry0 = implicit_surface_geometry(independent_grad0, independent_hess0)
    independent_geometry1 = implicit_surface_geometry(independent_grad1, independent_hess1)
    independent_normal0, independent_mean0, independent_gaussian0, independent_kmax0 = independent_geometry0
    independent_normal1, independent_mean1, independent_gaussian1, _ = independent_geometry1
    zero_factor0 = 1.0 + independent_gaussian0 * physical_thickness**2 / 12.0
    zero_factor1 = 1.0 + independent_gaussian1 * physical_thickness**2 / 12.0
    p_zero = 1.0 / np.sqrt(2.0 * np.pi)
    one_correction = (
        independent_weights * p_zero * independent_norm0 * (zero_factor0 - 1.0)
    )
    normalized_volume_density = base_surface.rho0 + float(np.mean(one_correction))
    normalized_volume_density_se = float(
        np.hypot(
            base_surface.rho0_standard_error,
            np.std(one_correction, ddof=1) / np.sqrt(one_correction.size),
        )
    )
    background_zero_correction_samples = (
        independent_weights
        * p_zero**2
        * independent_norm0
        * independent_norm1
        * (zero_factor0 * zero_factor1 - 1.0)
    )
    background_zero = base_surface.background + float(
        np.mean(background_zero_correction_samples)
    )
    diagnostics = _curvature_diagnostics(
        independent_weights * independent_norm0,
        independent_mean0,
        independent_gaussian0,
        independent_kmax0,
        physical_thickness,
    )

    c_powder = np.empty(r.size, dtype=float)
    c_powder_se = np.empty(r.size, dtype=float)
    slab_form_factor = planar_slab_form_factor(q, physical_thickness)
    base_coherent_qr = (
        base_intensity.C_coherent[None, :]
        * np.sinc(q[:, None] * r[None, :] / np.pi)
    )
    correction_qr = np.zeros((q.size, r.size), dtype=float)
    minimum_eigenvalue = float(one_minimum)
    direction_indices = [0] if isotropic else list(range(mu.size))
    direction_weights = [1.0] if isotropic else list(mu_weights)
    directional_windows = np.ones((r.size, mu.size), dtype=float)
    directional_cutoff_r = np.full(mu.size, cutoff, dtype=float)
    sigma_cache: list[list[np.ndarray | None]] | None = None
    if directional_decorrelation_tolerance is not None:
        sigma_cache = [[None for _ in range(mu.size)] for _ in range(r.size)]
        dependence = np.full((r.size, mu.size), np.inf, dtype=float)
        independent_diagonal = np.maximum(
            np.diag(independent_covariance), np.finfo(float).tiny
        )
        covariance_scale = np.sqrt(
            independent_diagonal[:, None] * independent_diagonal[None, :]
        )
        valid_r = r <= cutoff
        for index in np.flatnonzero(valid_r):
            for direction_index in direction_indices:
                sigma = conditional_gradient_hessian_covariance(
                    covariance_g[index, direction_index],
                    covariance_gradient[index, direction_index],
                    covariance_hessian[index, direction_index],
                    covariance_third[index, direction_index],
                    covariance_fourth[index, direction_index],
                    origin.gradient_covariance,
                    origin_hessian_covariance,
                )
                sigma_cache[index][direction_index] = sigma
                normalized_change = np.abs(
                    sigma - independent_covariance
                ) / covariance_scale
                dependence[index, direction_index] = max(
                    float(np.max(normalized_change)),
                    abs(float(covariance_g[index, direction_index])),
                )
        tolerance = float(directional_decorrelation_tolerance)
        start_tolerance = min(1.0, float(directional_taper_factor) * tolerance)
        valid_indices = np.flatnonzero(valid_r)
        for direction_index in direction_indices:
            local = dependence[valid_r, direction_index]
            envelope = np.maximum.accumulate(local[::-1])[::-1]
            end_candidates = np.flatnonzero(envelope <= tolerance)
            if end_candidates.size == 0:
                continue
            end_local = int(end_candidates[0])
            start_candidates = np.flatnonzero(envelope <= start_tolerance)
            start_local = int(start_candidates[0]) if start_candidates.size else end_local
            start_local = min(start_local, max(0, end_local - 1))
            start_index = int(valid_indices[start_local])
            end_index = int(valid_indices[end_local])
            if end_index == start_index:
                start_index = max(0, end_index - 1)
            directional_windows[:, direction_index] = _line.tail_window(
                r, float(r[start_index]), float(r[end_index])
            )
            directional_cutoff_r[direction_index] = float(r[end_index])
    active_domain = r <= cutoff
    directional_active_fraction = float(
        np.mean(directional_windows[active_domain][:, direction_indices] > 0.0)
    )

    for index, radius in enumerate(r):
        if radius > cutoff:
            c_powder[index] = background_zero
            c_powder_se[index] = 0.0
            continue
        powder_zero_correction_samples = background_zero_correction_samples.copy()
        for direction_index, direction_weight in zip(direction_indices, direction_weights):
            directional_weight = float(directional_windows[index, direction_index])
            if directional_weight == 0.0:
                continue
            sigma = (
                sigma_cache[index][direction_index]
                if sigma_cache is not None
                else conditional_gradient_hessian_covariance(
                    covariance_g[index, direction_index],
                    covariance_gradient[index, direction_index],
                    covariance_hessian[index, direction_index],
                    covariance_third[index, direction_index],
                    covariance_fourth[index, direction_index],
                    origin.gradient_covariance,
                    origin_hessian_covariance,
                )
            )
            if sigma is None:  # pragma: no cover - cache consistency guard
                raise RuntimeError("Missing directional conditional covariance.")
            factor, local_minimum = _covariance_factor(sigma, jitter_scale)
            minimum_eigenvalue = min(minimum_eigenvalue, local_minimum)
            if thickness_sampling == "gradient_importance":
                if importance_components is None:  # pragma: no cover - defensive
                    raise RuntimeError("Missing importance-mixture component indices.")
                (
                    samples,
                    pair_weights,
                    local_ess,
                    local_maximum_weight,
                    local_importance_minimum,
                ) = _gradient_importance_samples(
                    sigma,
                    z,
                    importance_components,
                    importance_scale=importance_scale,
                    jitter_scale=jitter_scale,
                )
                minimum_importance_ess = min(minimum_importance_ess, local_ess)
                maximum_importance_weight = max(
                    maximum_importance_weight, local_maximum_weight
                )
                minimum_eigenvalue = min(
                    minimum_eigenvalue, local_importance_minimum
                )
            else:
                samples = z @ factor.T
                pair_weights = np.ones(int(n_samp), dtype=float)
            gradient0 = samples[:, :3]
            hessian0 = _expand_hessian(samples[:, 3:9])
            gradient1 = samples[:, 9:12]
            hessian1 = _expand_hessian(samples[:, 12:18])
            norm0 = np.linalg.norm(gradient0, axis=1)
            norm1 = np.linalg.norm(gradient1, axis=1)
            normal0, mean0, gaussian0, _ = implicit_surface_geometry(gradient0, hessian0)
            normal1, mean1, gaussian1, _ = implicit_surface_geometry(gradient1, hessian1)
            denominator = max(1.0 - covariance_g[index, direction_index] ** 2, np.finfo(float).tiny)
            p_pair = 1.0 / (2.0 * np.pi * np.sqrt(denominator))
            f0_zero = 1.0 + gaussian0 * physical_thickness**2 / 12.0
            f1_zero = 1.0 + gaussian1 * physical_thickness**2 / 12.0
            pair_zero_correction_samples = (
                p_pair
                * pair_weights
                * norm0
                * norm1
                * (f0_zero * f1_zero - 1.0)
            )
            powder_zero_correction_samples += (
                float(direction_weight)
                * directional_weight
                * (pair_zero_correction_samples - background_zero_correction_samples)
            )

            separation_vector = vectors[index, direction_index]
            base_kernel = np.sinc(q * float(radius) / np.pi)
            control_kernel = slab_form_factor * base_kernel
            pair_kernel = powder_thickness_kernel(
                q,
                separation_vector,
                normal0,
                mean0,
                gaussian0,
                normal1,
                mean1,
                gaussian1,
                physical_thickness,
                n_s=n_thickness_quadrature,
            )
            independent_kernel = powder_thickness_kernel(
                q,
                separation_vector,
                independent_normal0,
                independent_mean0,
                independent_gaussian0,
                independent_normal1,
                independent_mean1,
                independent_gaussian1,
                physical_thickness,
                n_s=n_thickness_quadrature,
            )
            pair_correction = p_pair * np.mean(
                pair_weights[:, None]
                * norm0[:, None]
                * norm1[:, None]
                * (pair_kernel - control_kernel[None, :]),
                axis=0,
            )
            independent_correction = p_zero**2 * np.mean(
                independent_weights[:, None]
                * independent_norm0[:, None]
                * independent_norm1[:, None]
                * (independent_kernel - control_kernel[None, :]),
                axis=0,
            )
            correction_qr[:, index] += (
                float(direction_weight)
                * directional_weight
                * (pair_correction - independent_correction)
            )

        c_powder[index] = base_surface.C_powder[index] + float(
            np.mean(powder_zero_correction_samples)
        )
        c_powder_se[index] = float(
            np.hypot(
                base_surface.C_powder_standard_error[index],
                np.std(powder_zero_correction_samples, ddof=1)
                / np.sqrt(powder_zero_correction_samples.size),
            )
        )
        if progress and (index + 1 == r.size or (index + 1) % max(1, r.size // 10) == 0):
            print(f"thickness correlation: {index + 1}/{r.size}")

    tail = r >= r_taper_start
    if np.count_nonzero(tail) < 2:
        raise ValueError("r_taper_start must retain at least two radial samples.")
    tail_offsets = np.trapezoid(correction_qr[:, tail], x=r[tail], axis=1) / (
        r[tail][-1] - r[tail][0]
    )
    correction_qr = correction_qr - tail_offsets[:, None]
    coherent_qr = slab_form_factor[:, None] * base_coherent_qr + correction_qr
    window = _line.tail_window(r, r_taper_start, float(r[-1]))
    weighted = r[None, :] ** 2 * coherent_qr
    intensity_raw = 4.0 * np.pi * simpson(weighted, x=r, axis=1)
    intensity = 4.0 * np.pi * simpson(weighted * window[None, :], x=r, axis=1)
    return ThicknessScatteringResult(
        r,
        q,
        thickness,
        physical_thickness,
        float(gamma),
        c_powder,
        c_powder_se,
        background_zero,
        normalized_volume_density,
        normalized_volume_density_se,
        physical_thickness * normalized_volume_density,
        physical_thickness * normalized_volume_density_se,
        intensity,
        intensity_raw,
        tail_offsets,
        window,
        diagnostics,
        int(n_samp),
        n_thickness_quadrature,
        minimum_eigenvalue,
        float(time.perf_counter() - start_time),
        thickness_sampling,
        minimum_importance_ess,
        maximum_importance_weight,
        base_surface.C_powder,
        base_surface.background,
        base_intensity.I,
        directional_active_fraction,
        directional_cutoff_r,
        directional_decorrelation_tolerance,
    )


def compute_thickness_scattering_series(
    r_grid: ArrayLike,
    q_grid: ArrayLike,
    spectrum: RadialSpectrum,
    thickness_values: Sequence[float],
    *,
    gamma: float = DEFAULT_GAMMA,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
    n_mu: int = DEFAULT_N_MU,
    n_thickness_quadrature: int = 4,
    n_samp: int = DEFAULT_N_SAMP,
    min_n_samp: int = 2**9,
    adaptive_sampling: bool = True,
    dependence_full_scale: float = 0.1,
    thickness_sample_power: float = 2.0,
    thickness_full_sample_at: float = 0.3,
    thickness_sample_counts: Sequence[int] | None = None,
    phase_adaptive_quadrature: bool = False,
    thickness_phase_switch: float = 2.0,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    thickness_sampling: str = "gaussian",
    importance_scale: float = 0.35,
    point_chunk_size: int = 16,
    jitter_scale: float = 1.0e-12,
    r_taper_start: float | None = None,
    angular_refinement: Sequence[tuple[float, int, int]] | None = None,
    decorrelation_cutoff: float | None = None,
    directional_decorrelation_tolerance: float | None = 1.0e-3,
    directional_taper_factor: float = 10.0,
    radial_check_tolerance: float = 0.08,
    progress: bool = True,
) -> list[ThicknessScatteringResult]:
    """Evaluate several thicknesses in one shared conditional-geometry pass.

    This is numerically identical in meaning to :func:`compute_thickness_scattering`:
    endpoint gradients and Hessians are drawn from the same conditional Kac--Rice
    law and both curvature-corrected thickness factors remain inside the pair
    expectation.  The optimization is purely organizational.  The covariance
    factors, Gaussian samples, normals, and curvatures are formed once for each
    ``(r, mu)`` and then reused for every requested thickness.

    With ordinary Gaussian/QMC sampling, increasingly independent directions use
    nested power-of-two prefixes of one scrambled Sobol set.  ``min_n_samp`` is
    used only in the far, weakly dependent tail; the full sample is retained when
    the normalized conditional-covariance change reaches
    ``dependence_full_scale``.  Importance-mixture sampling always uses the full
    sample because truncating its four component blocks would bias the mixture.

    By default each thickness also receives a power-of-two cap proportional to
    ``(thickness/thickness_full_sample_at)**thickness_sample_power``.  This targets
    absolute error in the control-variate correction, whose leading amplitude
    is quadratic in thickness.  The conservative default uses a quadratic
    sample-count scaling rather than the formal fourth-power variance scaling,
    because the radial transform amplifies small tail errors.  Explicit
    ``thickness_sample_counts`` override
    the automatic caps.  Thicknesses at or above ``thickness_full_sample_at``
    retain ``n_samp``, even when a thin thickness is evaluated by itself.
    The planar-slab ``P(Q) S(Q)`` contribution is evaluated deterministically
    as an exact control variate.  Monte Carlo therefore estimates only the
    remaining normal--curvature--position coupling; adding the control back
    leaves the full finite-thickness expectation unchanged.
    When ``phase_adaptive_quadrature`` is enabled, the exactly sufficient
    two-point normal-coordinate rule is used at small ``Q*d_z`` and the full
    requested rule is reserved for the oscillatory part of the Q grid.

    ``valid_q`` is an internal Fourier-discretization diagnostic.  It compares
    the reported transform with the same integrand on every other radial node;
    it never modifies, clips, or smooths ``I``.
    """

    requested = np.asarray(thickness_values, dtype=float)
    if requested.ndim != 1 or requested.size == 0 or np.any(requested < 0.0):
        raise ValueError("thickness_values must be a nonempty nonnegative sequence.")
    if np.unique(requested).size != requested.size:
        raise ValueError("thickness_values must not contain duplicates.")
    r = np.asarray(r_grid, dtype=float)
    q = np.asarray(q_grid, dtype=float)
    if r.ndim != 1 or r.size < 4 or np.any(~np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("r_grid must contain at least four finite positive values.")
    if np.any(np.diff(r) <= 0.0):
        raise ValueError("r_grid must increase strictly.")
    if q.ndim != 1 or q.size == 0 or np.any(~np.isfinite(q)) or np.any(q < 0.0):
        raise ValueError("q_grid must be a finite nonnegative one-dimensional array.")
    n_samp = int(n_samp)
    min_n_samp = int(min_n_samp)
    if min_n_samp < 8 or min_n_samp > n_samp:
        raise ValueError("min_n_samp must lie between 8 and n_samp.")
    if use_qmc:
        _line.qmc_power_from_n_samp(n_samp)
        _line.qmc_power_from_n_samp(min_n_samp)
    if dependence_full_scale <= 0.0:
        raise ValueError("dependence_full_scale must be positive.")
    if thickness_sample_power < 0.0:
        raise ValueError("thickness_sample_power must be nonnegative.")
    if thickness_full_sample_at <= 0.0:
        raise ValueError("thickness_full_sample_at must be positive.")
    if thickness_phase_switch <= 0.0:
        raise ValueError("thickness_phase_switch must be positive.")
    thickness_sampling = str(thickness_sampling).lower()
    if thickness_sampling not in {"gaussian", "gradient_importance"}:
        raise ValueError("Unknown thickness_sampling method.")
    if thickness_sampling == "gradient_importance":
        adaptive_sampling = False
    if not (0.0 < float(importance_scale) <= 1.0):
        raise ValueError("importance_scale must lie in (0,1].")
    if r_taper_start is None:
        r_taper_start = 0.7 * float(r[-1])
    r_taper_start = float(r_taper_start)
    if not (r[0] <= r_taper_start < r[-1]):
        raise ValueError("r_taper_start must lie inside r_grid.")
    n_thickness_quadrature = int(n_thickness_quadrature)
    if n_thickness_quadrature < 2:
        raise ValueError("n_thickness_quadrature must be at least two.")
    if directional_decorrelation_tolerance is not None:
        directional_decorrelation_tolerance = float(directional_decorrelation_tolerance)
        if not (0.0 < directional_decorrelation_tolerance < 1.0):
            raise ValueError("directional_decorrelation_tolerance must lie in (0,1).")
        if directional_taper_factor <= 1.0:
            raise ValueError("directional_taper_factor must exceed one.")

    start_time = time.perf_counter()
    cutoff = float(r[-1]) if decorrelation_cutoff is None else float(decorrelation_cutoff)
    if not (0.0 < cutoff <= r[-1]):
        raise ValueError("decorrelation_cutoff must be positive and no larger than max(r_grid).")
    if angular_refinement is None:
        refinement = [(cutoff, int(n_u), int(n_phi))]
    else:
        refinement = [(float(a), int(b), int(c)) for a, b, c in angular_refinement]
        if not refinement or np.any(np.diff([item[0] for item in refinement]) <= 0.0):
            raise ValueError("angular_refinement limits must increase strictly.")
        if refinement[-1][0] < cutoff:
            raise ValueError("angular_refinement must cover decorrelation_cutoff.")

    # One zero-thickness control is shared by every thickness.
    base_surface = compute_surface_correlation(
        r, spectrum, gamma=gamma, n_u=n_u, n_phi=n_phi, n_mu=n_mu,
        n_samp=n_samp, use_qmc=use_qmc, random_seed=random_seed,
        point_chunk_size=point_chunk_size, jitter_scale=jitter_scale,
        progress=False, angular_refinement=angular_refinement,
        decorrelation_cutoff=decorrelation_cutoff,
    )
    base_intensity = compute_powder_intensity(
        r, base_surface.C_powder, q, base_surface.rho0,
        r_taper_start=r_taper_start, background=base_surface.background,
    )

    isotropic = np.isclose(float(gamma), 0.0)
    if isotropic:
        mu = np.array([0.0])
        mu_weights = np.array([1.0])
    else:
        mu, mu_weights = make_powder_mu_quadrature(n_mu)
    r_directions = np.column_stack(
        (np.sqrt(np.maximum(0.0, 1.0 - mu**2)), np.zeros_like(mu), mu)
    )
    vectors = r[:, None, None] * r_directions[None, :, :]
    finest_u = max(item[1] for item in refinement)
    finest_phi = max(item[2] for item in refinement)
    origin = evaluate_covariance(
        np.zeros((1, 3)), spectrum, gamma=gamma, n_u=finest_u,
        n_phi=finest_phi, point_chunk_size=point_chunk_size, derivative_order=4,
    )
    origin_hessian = np.asarray(origin.hessian_covariance, dtype=float)
    shapes = (r.size, mu.size)
    covariance_g = np.zeros(shapes)
    covariance_gradient = np.zeros(shapes + (3,))
    covariance_hessian = np.zeros(shapes + (3, 3))
    covariance_third = np.zeros(shapes + (3, 3, 3))
    covariance_fourth = np.zeros(shapes + (3, 3, 3, 3))
    lower = -np.inf
    for upper, order_u, order_phi in refinement:
        band = (r > lower) & (r <= min(upper, cutoff))
        if np.any(band):
            evaluated = evaluate_covariance(
                vectors[band], spectrum, gamma=gamma, n_u=order_u,
                n_phi=order_phi, point_chunk_size=point_chunk_size,
                derivative_order=4,
            )
            covariance_g[band] = evaluated.g
            covariance_gradient[band] = evaluated.gradient
            covariance_hessian[band] = evaluated.hessian
            covariance_third[band] = evaluated.third_derivative
            covariance_fourth[band] = evaluated.fourth_derivative
        lower = upper
        if upper >= cutoff:
            break

    one_covariance = one_point_gradient_hessian_covariance(
        origin.gradient_covariance, origin_hessian
    )
    one_factor, one_minimum = _covariance_factor(one_covariance, jitter_scale)
    independent_covariance = np.block([
        [one_covariance, np.zeros_like(one_covariance)],
        [np.zeros_like(one_covariance), one_covariance],
    ])
    if thickness_sampling == "gradient_importance":
        z, components = _importance_normal_blocks(
            n_samp, use_qmc=use_qmc, random_seed=random_seed
        )
        independent_samples, independent_weights, importance_ess, maximum_weight, imp_min = (
            _gradient_importance_samples(
                independent_covariance, z, components,
                importance_scale=importance_scale, jitter_scale=jitter_scale,
            )
        )
        one_minimum = min(one_minimum, imp_min)
    else:
        z = standard_normal_samples(
            n_samp, dimension=18, use_qmc=use_qmc, random_seed=random_seed
        )
        components = None
        independent_samples = z @ np.block([
            [one_factor, np.zeros_like(one_factor)],
            [np.zeros_like(one_factor), one_factor],
        ]).T
        independent_weights = np.ones(n_samp)
        importance_ess = float(n_samp)
        maximum_weight = 1.0
    independent0 = independent_samples[:, :9]
    independent1 = independent_samples[:, 9:]
    independent_grad0, independent_grad1 = independent0[:, :3], independent1[:, :3]
    independent_hess0 = _expand_hessian(independent0[:, 3:])
    independent_hess1 = _expand_hessian(independent1[:, 3:])
    independent_norm0 = np.linalg.norm(independent_grad0, axis=1)
    independent_norm1 = np.linalg.norm(independent_grad1, axis=1)
    independent_normal0, independent_mean0, independent_gaussian0, independent_kmax0 = (
        implicit_surface_geometry(independent_grad0, independent_hess0)
    )
    independent_normal1, independent_mean1, independent_gaussian1, _ = (
        implicit_surface_geometry(independent_grad1, independent_hess1)
    )
    p_zero = 1.0 / np.sqrt(2.0 * np.pi)

    positive = requested > 0.0
    positive_values = requested[positive]
    physical = positive_values * np.pi / np.sqrt(spectrum.mean_k2)
    slab_form_factors = np.stack(
        [planar_slab_form_factor(q, dz) for dz in physical], axis=0
    ) if physical.size else np.empty((0, q.size), dtype=float)
    n_positive = positive_values.size
    if thickness_sample_counts is None:
        if n_positive:
            requested_counts = n_samp * np.minimum(
                1.0,
                (positive_values / float(thickness_full_sample_at))
                ** float(thickness_sample_power),
            )
            thickness_caps = np.array([
                min(
                    n_samp,
                    max(
                        min_n_samp,
                        2 ** int(np.ceil(np.log2(max(1.0, count)))),
                    ),
                )
                for count in requested_counts
            ], dtype=int)
        else:
            thickness_caps = np.empty(0, dtype=int)
    else:
        thickness_caps = np.asarray(thickness_sample_counts, dtype=int)
        if thickness_caps.shape != (n_positive,):
            raise ValueError(
                "thickness_sample_counts must contain one entry per positive thickness."
            )
        if np.any((thickness_caps < min_n_samp) | (thickness_caps > n_samp)):
            raise ValueError(
                "thickness_sample_counts entries must lie between min_n_samp and n_samp."
            )
        if use_qmc:
            for count in thickness_caps:
                _line.qmc_power_from_n_samp(int(count))
    if thickness_sampling == "gradient_importance":
        thickness_caps[:] = n_samp
    normalized_density = np.empty(n_positive)
    normalized_density_se = np.empty(n_positive)
    background = np.empty(n_positive)
    diagnostics: list[CurvatureDiagnostics] = []
    background_samples: list[np.ndarray] = []
    for dz in physical:
        f0 = 1.0 + independent_gaussian0 * dz**2 / 12.0
        f1 = 1.0 + independent_gaussian1 * dz**2 / 12.0
        one_correction = independent_weights * p_zero * independent_norm0 * (f0 - 1.0)
        normalized_density[len(diagnostics)] = base_surface.rho0 + np.mean(one_correction)
        normalized_density_se[len(diagnostics)] = np.hypot(
            base_surface.rho0_standard_error,
            np.std(one_correction, ddof=1) / np.sqrt(n_samp),
        )
        bg = independent_weights * p_zero**2 * independent_norm0 * independent_norm1 * (
            f0 * f1 - 1.0
        )
        background_samples.append(bg)
        background[len(diagnostics)] = base_surface.background + np.mean(bg)
        diagnostics.append(_curvature_diagnostics(
            independent_weights * independent_norm0, independent_mean0,
            independent_gaussian0, independent_kmax0, float(dz),
        ))

    # Cache the conditional laws and quantify directional dependence once.
    sigma_cache: list[list[np.ndarray | None]] = [
        [None for _ in range(mu.size)] for _ in range(r.size)
    ]
    dependence = np.zeros(shapes)
    scale_diag = np.maximum(np.diag(independent_covariance), np.finfo(float).tiny)
    covariance_scale = np.sqrt(scale_diag[:, None] * scale_diag[None, :])
    minimum_eigenvalue = float(one_minimum)
    for index in np.flatnonzero(r <= cutoff):
        for direction_index in range(mu.size):
            sigma = conditional_gradient_hessian_covariance(
                covariance_g[index, direction_index],
                covariance_gradient[index, direction_index],
                covariance_hessian[index, direction_index],
                covariance_third[index, direction_index],
                covariance_fourth[index, direction_index],
                origin.gradient_covariance, origin_hessian,
            )
            sigma_cache[index][direction_index] = sigma
            dependence[index, direction_index] = max(
                float(np.max(np.abs(sigma - independent_covariance) / covariance_scale)),
                abs(float(covariance_g[index, direction_index])),
            )

    directional_windows = np.ones(shapes)
    directional_cutoff_r = np.full(mu.size, cutoff)
    if directional_decorrelation_tolerance is not None:
        valid_indices = np.flatnonzero(r <= cutoff)
        start_tolerance = min(
            1.0, directional_taper_factor * directional_decorrelation_tolerance
        )
        for direction_index in range(mu.size):
            envelope = np.maximum.accumulate(
                dependence[valid_indices, direction_index][::-1]
            )[::-1]
            ends = np.flatnonzero(envelope <= directional_decorrelation_tolerance)
            if not ends.size:
                continue
            starts = np.flatnonzero(envelope <= start_tolerance)
            end_local = int(ends[0])
            start_local = int(starts[0]) if starts.size else end_local
            start_local = min(start_local, max(0, end_local - 1))
            i0, i1 = int(valid_indices[start_local]), int(valid_indices[end_local])
            if i0 == i1:
                i0 = max(0, i1 - 1)
            directional_windows[:, direction_index] = _line.tail_window(
                r, float(r[i0]), float(r[i1])
            )
            directional_cutoff_r[direction_index] = float(r[i1])

    c_powder = np.tile(background[:, None], (1, r.size))
    c_powder_se = np.tile(base_surface.C_powder_standard_error, (n_positive, 1))
    correction_qr = np.zeros((n_positive, q.size, r.size))
    sample_counts: list[list[int]] = [[] for _ in range(n_positive)]
    base_kernel_all = np.sinc(q[:, None] * r[None, :] / np.pi)
    for index, radius in enumerate(r):
        if radius > cutoff:
            continue
        c_means = np.array([np.mean(values) for values in background_samples])
        c_variances = np.zeros(n_positive)
        for direction_index, direction_weight in enumerate(mu_weights):
            directional_weight = float(directional_windows[index, direction_index])
            if directional_weight == 0.0:
                continue
            score = dependence[index, direction_index]
            if adaptive_sampling:
                fraction = min(1.0, np.sqrt(score / dependence_full_scale))
                available_levels = max(
                    0, int(np.floor(np.log2(n_samp / min_n_samp)))
                )
                level = int(np.ceil(fraction * available_levels))
                local_n = min(n_samp, min_n_samp * 2**level)
            else:
                local_n = n_samp
            if n_positive:
                local_n = min(local_n, int(np.max(thickness_caps)))
            sigma = sigma_cache[index][direction_index]
            if sigma is None:  # pragma: no cover
                continue
            if thickness_sampling == "gradient_importance":
                if components is None:  # pragma: no cover
                    raise RuntimeError("Missing importance components.")
                samples, pair_weights, local_ess, local_max_weight, local_minimum = (
                    _gradient_importance_samples(
                        sigma, z, components, importance_scale=importance_scale,
                        jitter_scale=jitter_scale,
                    )
                )
                importance_ess = min(importance_ess, local_ess)
                maximum_weight = max(maximum_weight, local_max_weight)
            else:
                factor, local_minimum = _covariance_factor(sigma, jitter_scale)
                samples = z[:local_n] @ factor.T
                pair_weights = np.ones(local_n)
            minimum_eigenvalue = min(minimum_eigenvalue, local_minimum)
            samples = samples[:local_n]
            pair_weights = pair_weights[:local_n]
            gradient0, gradient1 = samples[:, :3], samples[:, 9:12]
            hessian0 = _expand_hessian(samples[:, 3:9])
            hessian1 = _expand_hessian(samples[:, 12:18])
            norm0, norm1 = np.linalg.norm(gradient0, axis=1), np.linalg.norm(gradient1, axis=1)
            normal0, mean0, gaussian0, _ = implicit_surface_geometry(gradient0, hessian0)
            normal1, mean1, gaussian1, _ = implicit_surface_geometry(gradient1, hessian1)
            denominator = max(
                1.0 - covariance_g[index, direction_index] ** 2,
                np.finfo(float).tiny,
            )
            p_pair = 1.0 / (2.0 * np.pi * np.sqrt(denominator))
            separation = vectors[index, direction_index]
            base_kernel = base_kernel_all[:, index]
            for thickness_index, dz in enumerate(physical):
                thickness_n = min(local_n, int(thickness_caps[thickness_index]))
                sample_counts[thickness_index].append(thickness_n)
                local_pair_weights = pair_weights[:thickness_n]
                local_norm0 = norm0[:thickness_n]
                local_norm1 = norm1[:thickness_n]
                f0 = 1.0 + gaussian0[:thickness_n] * dz**2 / 12.0
                f1 = 1.0 + gaussian1[:thickness_n] * dz**2 / 12.0
                pair_zero = (
                    p_pair * local_pair_weights * local_norm0 * local_norm1
                    * (f0 * f1 - 1.0)
                )
                local_background = background_samples[thickness_index][:thickness_n]
                delta_zero = pair_zero - local_background
                weight = float(direction_weight) * directional_weight
                c_means[thickness_index] += weight * np.mean(delta_zero)
                c_variances[thickness_index] += (
                    weight**2 * np.var(delta_zero, ddof=1) / thickness_n
                )
                kernel_function = (
                    _phase_adaptive_powder_thickness_kernel
                    if phase_adaptive_quadrature else None
                )
                combined_normal0 = np.concatenate((
                    normal0[:thickness_n], independent_normal0[:thickness_n]
                ))
                combined_mean0 = np.concatenate((
                    mean0[:thickness_n], independent_mean0[:thickness_n]
                ))
                combined_gaussian0 = np.concatenate((
                    gaussian0[:thickness_n], independent_gaussian0[:thickness_n]
                ))
                combined_normal1 = np.concatenate((
                    normal1[:thickness_n], independent_normal1[:thickness_n]
                ))
                combined_mean1 = np.concatenate((
                    mean1[:thickness_n], independent_mean1[:thickness_n]
                ))
                combined_gaussian1 = np.concatenate((
                    gaussian1[:thickness_n], independent_gaussian1[:thickness_n]
                ))
                if kernel_function is None:
                    combined_kernel = powder_thickness_kernel(
                        q, separation, combined_normal0, combined_mean0,
                        combined_gaussian0, combined_normal1,
                        combined_mean1, combined_gaussian1, float(dz),
                        n_s=n_thickness_quadrature,
                    )
                else:
                    combined_kernel = kernel_function(
                        q, separation, combined_normal0, combined_mean0,
                        combined_gaussian0, combined_normal1,
                        combined_mean1, combined_gaussian1, float(dz),
                        maximum_n_s=n_thickness_quadrature,
                        phase_switch=thickness_phase_switch,
                    )
                pair_kernel = combined_kernel[:thickness_n]
                independent_kernel = combined_kernel[thickness_n:]
                control_kernel = slab_form_factors[thickness_index] * base_kernel
                pair_correction = p_pair * np.mean(
                    local_pair_weights[:, None]
                    * local_norm0[:, None] * local_norm1[:, None]
                    * (pair_kernel - control_kernel[None, :]), axis=0,
                )
                independent_correction = p_zero**2 * np.mean(
                    independent_weights[:thickness_n, None]
                    * independent_norm0[:thickness_n, None]
                    * independent_norm1[:thickness_n, None]
                    * (independent_kernel - control_kernel[None, :]), axis=0,
                )
                correction_qr[thickness_index, :, index] += weight * (
                    pair_correction - independent_correction
                )
        c_powder[:, index] = base_surface.C_powder[index] + c_means
        c_powder_se[:, index] = np.sqrt(
            base_surface.C_powder_standard_error[index] ** 2 + c_variances
        )
        if progress and (index + 1 == r.size or (index + 1) % max(1, r.size // 10) == 0):
            print(f"shared thickness correlation: {index + 1}/{r.size}")

    tail = r >= r_taper_start
    if np.count_nonzero(tail) < 2:
        raise ValueError("r_taper_start must retain at least two radial samples.")
    window = _line.tail_window(r, r_taper_start, float(r[-1]))
    base_coherent_qr = base_intensity.C_coherent[None, :] * base_kernel_all
    elapsed = float(time.perf_counter() - start_time)
    active_fraction = float(np.mean(directional_windows[r <= cutoff] > 0.0))
    coarse_indices = np.arange(0, r.size, 2)
    if coarse_indices[-1] != r.size - 1:
        coarse_indices = np.append(coarse_indices, r.size - 1)
    positive_results: list[ThicknessScatteringResult] = []
    for thickness_index, (thickness, dz) in enumerate(zip(positive_values, physical)):
        local_counts = sample_counts[thickness_index]
        minimum_count = min(local_counts) if local_counts else int(thickness_caps[thickness_index])
        mean_count = (
            float(np.mean(local_counts))
            if local_counts else float(thickness_caps[thickness_index])
        )
        offsets = np.trapezoid(
            correction_qr[thickness_index][:, tail], x=r[tail], axis=1
        ) / (r[tail][-1] - r[tail][0])
        correction_coherent = correction_qr[thickness_index] - offsets[:, None]
        coherent = (
            slab_form_factors[thickness_index, :, None] * base_coherent_qr
            + correction_coherent
        )
        weighted = r[None, :] ** 2 * coherent
        raw = 4.0 * np.pi * simpson(weighted, x=r, axis=1)
        intensity = 4.0 * np.pi * simpson(weighted * window[None, :], x=r, axis=1)
        correction_weighted = r[None, :] ** 2 * correction_coherent * window[None, :]
        correction_full = 4.0 * np.pi * simpson(
            correction_weighted, x=r, axis=1
        )
        correction_coarse = 4.0 * np.pi * simpson(
            correction_weighted[:, coarse_indices],
            x=r[coarse_indices], axis=1,
        )
        radial_error = np.abs(correction_full - correction_coarse)
        absolute_floor = 1.0e-4 * max(float(np.max(np.abs(intensity))), np.finfo(float).tiny)
        valid_q = radial_error <= radial_check_tolerance * np.maximum(
            np.abs(intensity), absolute_floor
        )
        positive_results.append(ThicknessScatteringResult(
            r=r, q=q, thickness=float(thickness), physical_thickness=float(dz),
            gamma=float(gamma), C_powder=c_powder[thickness_index],
            C_powder_standard_error=c_powder_se[thickness_index],
            background_zero=float(background[thickness_index]),
            normalized_volume_density=float(normalized_density[thickness_index]),
            normalized_volume_density_standard_error=float(normalized_density_se[thickness_index]),
            volume_fraction=float(dz * normalized_density[thickness_index]),
            volume_fraction_standard_error=float(dz * normalized_density_se[thickness_index]),
            I=intensity, I_raw=raw, tail_offset=offsets, window=window,
            curvature_diagnostics=diagnostics[thickness_index],
            n_samp=int(thickness_caps[thickness_index]),
            n_thickness_quadrature=n_thickness_quadrature,
            min_conditional_eigenvalue=minimum_eigenvalue, elapsed_seconds=elapsed,
            sampling_method=thickness_sampling,
            importance_effective_sample_size=importance_ess,
            importance_max_weight=maximum_weight,
            zero_control_C_powder=base_surface.C_powder,
            zero_control_background=base_surface.background,
            zero_control_I=base_intensity.I,
            directional_active_fraction=active_fraction,
            directional_cutoff_r=directional_cutoff_r,
            directional_decorrelation_tolerance=directional_decorrelation_tolerance,
            sample_count_min=minimum_count, sample_count_mean=mean_count,
            radial_discretization_error=radial_error, valid_q=valid_q,
        ))

    positive_iterator = iter(positive_results)
    output: list[ThicknessScatteringResult] = []
    for thickness in requested:
        if thickness > 0.0:
            output.append(next(positive_iterator))
            continue
        unavailable = CurvatureDiagnostics(
            float("nan"), float("nan"), float("nan"), 0.0, 0.0, 0.0
        )
        output.append(ThicknessScatteringResult(
            r=r, q=q, thickness=0.0, physical_thickness=0.0,
            gamma=float(gamma), C_powder=base_surface.C_powder,
            C_powder_standard_error=base_surface.C_powder_standard_error,
            background_zero=base_surface.background,
            normalized_volume_density=base_surface.rho0,
            normalized_volume_density_standard_error=base_surface.rho0_standard_error,
            volume_fraction=0.0, volume_fraction_standard_error=0.0,
            I=base_intensity.I, I_raw=base_intensity.I_raw,
            tail_offset=np.full(q.shape, base_intensity.tail_offset), window=window,
            curvature_diagnostics=unavailable, n_samp=n_samp,
            n_thickness_quadrature=0,
            min_conditional_eigenvalue=base_surface.min_conditional_eigenvalue,
            elapsed_seconds=elapsed, sampling_method="zero-thickness",
            zero_control_C_powder=base_surface.C_powder,
            zero_control_background=base_surface.background,
            zero_control_I=base_intensity.I,
            directional_active_fraction=1.0,
            directional_cutoff_r=np.full(mu.size, cutoff),
            sample_count_min=n_samp, sample_count_mean=float(n_samp),
            radial_discretization_error=np.zeros(q.size, dtype=float),
            valid_q=np.ones(q.size, dtype=bool),
        ))
    return output


def isotropic_covariance_reference(
    r_vectors: ArrayLike,
    spectrum: RadialSpectrum,
) -> CovarianceResult:
    """Evaluate the isotropic radial-covariance formulas used by the legacy tool."""

    vectors = np.asarray(r_vectors, dtype=float)
    if vectors.shape == (3,):
        vectors = vectors[None, :]
    if vectors.ndim < 2 or vectors.shape[-1] != 3:
        raise ValueError("r_vectors must have final dimension three.")
    shape = vectors.shape[:-1]
    flat = vectors.reshape(-1, 3)
    radii = np.linalg.norm(flat, axis=1)
    g, gp, gpp = _line.radial_covariance_numeric(
        radii, spectrum.k, k_weights=spectrum.weights
    )
    a = spectrum.mean_k2 / 3.0
    gradient = np.zeros_like(flat)
    hessian = np.empty((flat.shape[0], 3, 3), dtype=float)
    identity = np.eye(3)
    for index, radius in enumerate(radii):
        if radius == 0.0:
            hessian[index] = -a * identity
        else:
            unit = flat[index] / radius
            outer = np.outer(unit, unit)
            gradient[index] = gp[index] * unit
            hessian[index] = gpp[index] * outer + (gp[index] / radius) * (identity - outer)
    return CovarianceResult(
        vectors.copy(),
        np.asarray(g).reshape(shape),
        gradient.reshape(shape + (3,)),
        hessian.reshape(shape + (3, 3)),
        a * identity,
        0.0,
        0,
        0,
    )


def validate_isotropic_covariance(
    r_vectors: ArrayLike,
    spectrum: RadialSpectrum,
    *,
    n_u: int = DEFAULT_N_U,
    n_phi: int = DEFAULT_N_PHI,
) -> dict[str, float]:
    """Return maximum absolute errors against the isotropic radial formulation."""

    numerical = evaluate_covariance(
        r_vectors, spectrum, gamma=0.0, n_u=n_u, n_phi=n_phi
    )
    reference = isotropic_covariance_reference(r_vectors, spectrum)
    return {
        "g_max_abs": float(np.max(np.abs(numerical.g - reference.g))),
        "gradient_max_abs": float(np.max(np.abs(numerical.gradient - reference.gradient))),
        "hessian_max_abs": float(np.max(np.abs(numerical.hessian - reference.hessian))),
        "gradient_covariance_max_abs": float(
            np.max(np.abs(numerical.gradient_covariance - reference.gradient_covariance))
        ),
    }


def relative_l2_error(values: ArrayLike, reference: ArrayLike) -> float:
    """Return a scale-safe relative L2 error used by convergence diagnostics."""

    values_array = np.asarray(values, dtype=float)
    reference_array = np.asarray(reference, dtype=float)
    if values_array.shape != reference_array.shape:
        raise ValueError("values and reference must have matching shapes.")
    denominator = max(float(np.linalg.norm(reference_array)), np.finfo(float).tiny)
    return float(np.linalg.norm(values_array - reference_array) / denominator)


def covariance_angular_convergence(
    r_vectors: ArrayLike,
    spectrum: RadialSpectrum,
    gamma: float,
    orders: Sequence[tuple[int, int]],
) -> list[dict[str, float]]:
    """Compare covariance quadratures with the final angular order as reference."""

    if len(orders) < 2:
        raise ValueError("At least two (n_u, n_phi) orders are required.")
    results = [
        evaluate_covariance(r_vectors, spectrum, gamma=gamma, n_u=n_u, n_phi=n_phi)
        for n_u, n_phi in orders
    ]
    reference = results[-1]
    diagnostics: list[dict[str, float]] = []
    for (n_u, n_phi), result in zip(orders, results):
        diagnostics.append(
            {
                "n_u": float(n_u),
                "n_phi": float(n_phi),
                "g_relative_l2": relative_l2_error(result.g, reference.g),
                "gradient_relative_l2": relative_l2_error(result.gradient, reference.gradient),
                "hessian_relative_l2": relative_l2_error(result.hessian, reference.hessian),
            }
        )
    return diagnostics


def fourier_truncation_convergence(
    result: SurfaceCorrelationResult,
    q_grid: ArrayLike,
    r_max_values: Sequence[float],
    *,
    taper_fraction: float = 0.8,
) -> dict[float, PowderIntensityResult]:
    """Transform successively truncated correlations for Fourier-tail diagnostics."""

    if not (0.0 < float(taper_fraction) < 1.0):
        raise ValueError("taper_fraction must lie between zero and one.")
    output: dict[float, PowderIntensityResult] = {}
    for requested in r_max_values:
        mask = result.r <= float(requested)
        if np.count_nonzero(mask) < 4:
            raise ValueError("Each r_max must retain at least four grid points.")
        r = result.r[mask]
        output[float(r[-1])] = compute_powder_intensity(
            r,
            result.C_powder[mask],
            q_grid,
            result.rho0,
            r_taper_start=float(taper_fraction) * float(r[-1]),
            background=result.background,
        )
    return output


def sample_wavevectors(
    spectrum: RadialSpectrum,
    gamma: float,
    num_modes: int,
    *,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Sample wave vectors from ``P(k) W_Gamma(u)`` for visualization.

    This sampler is used only to render representative fields.  The covariance
    and scattering calculations remain quadrature/Kac--Rice calculations and
    do not construct explicit three-dimensional fields.
    """

    count = int(num_modes)
    if count < 1:
        raise ValueError("num_modes must be positive.")
    rng = np.random.default_rng(int(random_seed))
    if spectrum.gamma_shape is not None and spectrum.gamma_scale is not None:
        radii = rng.gamma(spectrum.gamma_shape, spectrum.gamma_scale, size=count)
    else:
        radii = rng.choice(spectrum.k, size=count, p=spectrum.weights)

    # Invert a dense numerical CDF.  Subtracting the maximum exponent keeps
    # this stable even for Gamma >> 1, where the density is concentrated in
    # thin caps around u = +/-1.
    u_grid = np.linspace(-1.0, 1.0, 131073)
    log_density = float(gamma) * p2(u_grid)
    density = np.exp(log_density - np.max(log_density))
    cdf = np.empty_like(u_grid)
    cdf[0] = 0.0
    du = u_grid[1] - u_grid[0]
    cdf[1:] = np.cumsum(0.5 * (density[:-1] + density[1:]) * du)
    cdf /= cdf[-1]
    u = np.interp(rng.random(count), cdf, u_grid)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=count)
    transverse = np.sqrt(np.maximum(0.0, 1.0 - u**2))
    directions = np.column_stack((transverse * np.cos(phi), transverse * np.sin(phi), u))
    return radii[:, None] * directions


def sample_random_wave_field(
    spectrum: RadialSpectrum,
    gamma: float,
    *,
    grid_size: int = 72,
    box_length: float | None = None,
    num_modes: int = 192,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> np.ndarray:
    """Construct one coefficient-normalized field for a static 3-D rendering.

    The implementation follows ``rw_line_network.py``: Gaussian mode
    amplitudes and uniform phases are sampled once, the field is evaluated on
    a regular Cartesian grid, and its scale is set by the coefficient-based
    variance rather than fitted to the finite box.
    """

    n = int(grid_size)
    if n < 16:
        raise ValueError("grid_size must be at least 16.")
    if box_length is None:
        box_length = 8.0 * np.pi / spectrum.mean_k
    box_length = float(box_length)
    if box_length <= 0.0:
        raise ValueError("box_length must be positive.")

    rng = np.random.default_rng(int(random_seed))
    k_vectors = sample_wavevectors(
        spectrum,
        gamma,
        num_modes,
        random_seed=int(random_seed) + 104729,
    )
    amplitudes = rng.normal(size=int(num_modes))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=int(num_modes))
    axis = np.linspace(-0.5 * box_length, 0.5 * box_length, n)
    x = axis[:, None, None]
    y = axis[None, :, None]
    z = axis[None, None, :]
    field = np.zeros((n, n, n), dtype=np.float64)
    for (kx, ky, kz), amplitude, phase in zip(k_vectors, amplitudes, phases):
        field += amplitude * np.cos(kx * x + ky * y + kz * z + phase)
    scale = np.sqrt(0.5 * np.sum(amplitudes**2))
    if scale <= 0.0:
        raise RuntimeError("Random-wave coefficients have zero variance.")
    field /= scale
    return field.astype(np.float32, copy=False)


def render_zero_surface_views(
    field: ArrayLike,
    box_length: float,
    *,
    output_path: str | Path | None = None,
    front_color: str = "#F2F2F2",
    back_color: str = "#303030",
    ambient: float = 0.2,
    window_size: tuple[int, int] = (1400, 650),
) -> np.ndarray:
    """Render perspective and side views of a zero surface with PyVista.

    The ImageData layout, Fortran-order scalar attachment, contour extraction,
    smooth shading, box outline, camera placement, and scene lighting mirror
    the rendering approach used by ``rw_line_network.py``.  The light front
    face and dark back face follow ``vortex_lines/Vortex.py`` so the two sides
    of each lamella remain visually distinct.
    """

    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - depends on optional renderer.
        raise ImportError("PyVista is required for 3-D zero-surface rendering.") from exc

    values = np.asarray(field, dtype=float)
    if values.ndim != 3 or len(set(values.shape)) != 1:
        raise ValueError("field must be a cubic three-dimensional array.")
    n = int(values.shape[0])
    length = float(box_length)
    if length <= 0.0:
        raise ValueError("box_length must be positive.")
    spacing = length / (n - 1)
    origin = (-0.5 * length,) * 3
    grid = pv.ImageData(dimensions=(n, n, n), spacing=(spacing,) * 3, origin=origin)
    grid.point_data["psi"] = values.ravel(order="F")
    surface = grid.contour(isosurfaces=[0.0], scalars="psi")
    bounds = (-0.5 * length, 0.5 * length) * 3
    outline = pv.Box(bounds=bounds).outline()

    plotter = pv.Plotter(shape=(1, 2), off_screen=True, window_size=window_size)
    plotter.set_background("white", all_renderers=True)
    # SSAA can corrupt secondary viewports with some off-screen VTK backends.
    # FXAA preserves the two-renderer layout without producing a black panel.
    plotter.enable_anti_aliasing("fxaa", all_renderers=True)
    center = np.zeros(3)
    camera_positions = (
        1.45 * length * np.array([1.15, 1.0, 0.75]),
        1.8 * length * np.array([1.0, 0.0, 0.0]),
    )
    backface_params = {
        "color": str(back_color),
        "ambient": float(ambient),
        "diffuse": 0.8,
        "specular": 0.1,
        "specular_power": 10.0,
        "opacity": 1.0,
    }
    for column, camera_position in enumerate(camera_positions):
        plotter.subplot(0, column)
        plotter.add_mesh(
            surface,
            color=str(front_color),
            opacity=1.0,
            ambient=float(ambient),
            diffuse=0.8,
            specular=0.1,
            specular_power=10.0,
            backface_params=backface_params,
            smooth_shading=True,
            name=f"zero_surface_{column}",
        )
        plotter.add_mesh(outline, color="black", line_width=1.0, name=f"box_{column}")
        plotter.camera.position = tuple(camera_position)
        plotter.camera.focal_point = tuple(center)
        plotter.camera.up = (0.0, 0.0, 1.0)
        plotter.camera.view_angle = 28.0
        plotter.reset_camera(bounds=grid.bounds)
        if column == 1:
            plotter.enable_parallel_projection()
            plotter.camera.parallel_scale = 0.58 * length
        plotter.remove_all_lights()
        camera_direction = camera_position - center
        camera_direction /= np.linalg.norm(camera_direction)
        light_direction = camera_direction + np.array([0.0, 0.0, 0.35])
        light_direction /= np.linalg.norm(light_direction)
        key_light = pv.Light(
            position=tuple(center + 2.5 * length * light_direction),
            focal_point=tuple(center),
            color="white",
            light_type="scene light",
            intensity=1.0,
        )
        plotter.add_light(key_light)
        if column == 0:
            plotter.camera.zoom(0.82)

    plotter.render()
    image = plotter.screenshot(
        filename=None if output_path is None else str(Path(output_path)),
        return_img=True,
        transparent_background=False,
    )
    plotter.close()
    return np.asarray(image)


@dataclass(frozen=True)
class PolydomainSurfaceCorrelationResult:
    """Zero-thickness polydomain surface-density correlation driven by the 3D Guiding Field.

    Exposes ``r``, ``C_powder``, ``rho0``, and ``background`` so it passes directly
    into :func:`intensity_from_correlation` alongside :class:`SurfaceCorrelationResult`.
    """

    r: np.ndarray
    C_powder: np.ndarray
    C_coherent: np.ndarray
    rho0: float
    background: float
    g_chi: np.ndarray
    S2_chi: np.ndarray
    gamma: float
    domain_ratio: float
    lambda_psi: float
    lambda_chi: float
    n_dir: int
    n_grad: int
    n_mu: int
    n_phi: int
    elapsed_seconds: float



def guiding_covariance_gchi(
    r_grid: ArrayLike,
    lambda_chi: float,
    *,
    sigma_q_rel: float = 0.15,
    num_q_nodes: int = 256,
) -> np.ndarray:
    """Evaluate the isotropic guiding-field component covariance ``g_chi(r)``."""


    return _isotropic_guiding_covariance_gchi(
        np.asarray(r_grid, dtype=float),
        lambda_chi,
        sigma_q_rel=sigma_q_rel,
        num_q_nodes=num_q_nodes,
    )


def guiding_nematic_correlation(
    r_grid: ArrayLike,
    lambda_chi: float,
    *,
    sigma_q_rel: float = 0.15,
    n_dir: int = 2048,
    random_seed: int = DEFAULT_RANDOM_SEED,
    use_qmc: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``g_chi(r)`` and nematic director persistence ``S_{2,chi}(r)``."""


    return _isotropic_guiding_nematic_correlation(
        np.asarray(r_grid, dtype=float),
        lambda_chi,
        sigma_q_rel=sigma_q_rel,
        n_dir=n_dir,
        random_seed=random_seed,
        use_qmc=use_qmc,
    )


def compute_polydomain_surface_correlation(
    r_grid: ArrayLike,
    spectrum: RadialSpectrum,
    *,
    gamma: float = DEFAULT_GAMMA,
    domain_ratio: float = np.inf,
    sigma_q_rel: float = 0.15,
    n_dir: int = 512,
    n_grad: int = 1024,
    n_mu: int | None = None,
    n_phi: int = 24,
    use_qmc: bool = True,
    random_seed: int = DEFAULT_RANDOM_SEED,
    progress: bool = True,
) -> PolydomainSurfaceCorrelationResult:
    """Compute zero-thickness polydomain surface correlation using ``RadialSpectrum``.

    Uses the 3D symmetric traceless Gaussian tensorial guiding field of Sec. 2 with
    characteristic wavelength ``lambda_chi = domain_ratio * lambda_psi`` (where
    ``lambda_psi = 2*pi / sqrt(<k^2>)``).  In the flat limit ``domain_ratio = np.inf``,
    this reproduces the orientation-averaged single-domain correlation
    :func:`compute_surface_correlation` at the exact same ``gamma``.
    """


    t0 = time.perf_counter()
    raw = _isotropic_compute_CS_polydomain(
        np.asarray(r_grid, dtype=float),
        spectrum.k,
        gamma=float(gamma),
        domain_ratio=float(domain_ratio),
        k_weights=spectrum.weights,
        gamma_shape=spectrum.gamma_shape,
        gamma_scale=spectrum.gamma_scale,
        sigma_q_rel=float(sigma_q_rel),
        n_dir=int(n_dir),
        n_grad=int(n_grad),
        n_mu=n_mu,
        n_phi=int(n_phi),
        use_qmc=bool(use_qmc),
        random_seed=int(random_seed),
        progress=bool(progress),
    )
    elapsed = time.perf_counter() - t0
    rho0 = float(raw["rho0"])
    return PolydomainSurfaceCorrelationResult(
        r=np.asarray(raw["r_grid"], dtype=float),
        C_powder=np.asarray(raw["C_S"], dtype=float),
        C_coherent=np.asarray(raw["C_S_coherent"], dtype=float),
        rho0=rho0,
        background=rho0 * rho0,
        g_chi=np.asarray(raw["g_chi"], dtype=float),
        S2_chi=np.asarray(raw["S2_chi"], dtype=float),
        gamma=float(gamma),
        domain_ratio=float(domain_ratio),
        lambda_psi=float(raw["lambda_psi"]),
        lambda_chi=float(raw["lambda_chi"]),
        n_dir=int(n_dir),
        n_grad=int(n_grad),
        n_mu=int(raw["n_mu"]),
        n_phi=int(n_phi),
        elapsed_seconds=float(elapsed),
    )


__all__ = [
    "AngularQuadrature",
    "CovarianceResult",
    "CurvatureDiagnostics",
    "InterphaseStatistics",
    "PolydomainSurfaceCorrelationResult",
    "PowderIntensityResult",
    "RadialSpectrum",
    "SurfaceCorrelationResult",
    "ThicknessScatteringResult",
    "angular_spectrum_u",
    "conditional_gradient_covariance",
    "conditional_gradient_hessian_covariance",
    "compute_polydomain_surface_correlation",
    "compute_powder_intensity",
    "compute_surface_correlation",
    "compute_thickness_scattering",
    "compute_thickness_scattering_series",
    "covariance_angular_convergence",
    "evaluate_covariance",
    "finite_thickness_factor",
    "fourier_truncation_convergence",
    "gamma_radial_spectrum",
    "guiding_covariance_gchi",
    "guiding_nematic_correlation",
    "implicit_surface_geometry",
    "intensity_from_correlation",
    "isotropic_interphase_volume_fraction",
    "isotropic_covariance_reference",
    "make_angular_quadrature",
    "make_powder_mu_quadrature",
    "make_r_grid",
    "make_radial_spectrum",
    "mean_surface_density",
    "mean_surface_density_quadrature",
    "mean_interphase_statistics",
    "mean_interphase_statistics_series",
    "one_point_gradient_hessian_covariance",
    "p2",
    "planar_slab_form_factor",
    "powder_thickness_kernel",
    "radial_spectrum",
    "radial_spectrum_from_pdf",
    "render_zero_surface_views",
    "relative_l2_error",
    "sample_random_wave_field",
    "sample_wavevectors",
    "standard_normal_samples",
    "validate_isotropic_covariance",
]

DEFAULT_K0 = _ISOTROPIC_DEFAULT_K0
__all__ = sorted(set(__all__) | set(_ISOTROPIC_PUBLIC_NAMES) | {"DEFAULT_K0"})