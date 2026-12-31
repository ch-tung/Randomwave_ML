"""Pure numerical toolkit for the Caillé + dislocation-envelope lamellar model.

Implements the dimensionless single-domain equations (d_0 = 1) from
caille_hierarchical_lamellar_scattering.tex without any plotting dependencies:
  - Exact Caillé displacement structure function D_u(rho, z) and its 1st/2nd
    derivatives via analytical q_parallel integration (erfcx) and log-spaced
    q_perp quadrature
  - Decoupled magnitude/anisotropy constructors locking q_c = sqrt(pi / ell)
  - Exact harmonic dislocation damping amplitudes A_n(g_Psi) via hyp2f1
  - Dislocation-damped Caillé harmonic series C(rho, z) and linearized C_beta(rho, z)
  - Separable 2D cylindrical Fourier transform I(Q_perp, Q_parallel)
  - 3D powder-averaged scattering intensity I_0(Q)
  - Section 1.3 uniform-slab form-factor factorization (eq:caille_PQ_SQ)
    in both 2D aligned and 3D orientation-averaged forms
  - Parameter-driven real-space and reciprocal-space grid builder
  - Section 1.4 two-stage conditional Gaussian Monte Carlo (QMC + exact
    narrowband control variate) for the low-Q (Q < pi) regime
  - Section 1.5/1.6 finite-thickness curved-interface Monte Carlo with
    beta-weighting and 1-point curvature diagnostics
"""

from concurrent.futures import ProcessPoolExecutor
from math import comb, factorial, lgamma
import time
import numpy as np
from scipy.fft import fftfreq, irfftn, rfftfreq, rfftn
from scipy.interpolate import CubicSpline
from scipy.special import erfcx, hyp2f1, j0, j1, jv, ndtri
from scipy.stats import qmc


# ---------------------------------------------------------------------------
# 1. Exact Caillé displacement structure function D_u(rho, z)
# ---------------------------------------------------------------------------

def _I_qpar_0(a, z, qc):
    """I_0(a, z) = int_{-inf}^{inf} exp(-q^2/(2 qc^2)) cos(q z) / (q^2 + a^2) dq."""
    a = np.asarray(a, dtype=np.float64)
    z = np.abs(np.asarray(z, dtype=np.float64))
    x = a / (np.sqrt(2.0) * qc)
    y = qc * z / np.sqrt(2.0)
    d = x - y
    t1 = np.empty_like(d)
    pos = d >= 0.0
    t1[pos] = np.exp(-y[pos] ** 2) * erfcx(d[pos])
    neg = ~pos
    t1[neg] = 2.0 * np.exp(x[neg] ** 2 - 2.0 * x[neg] * y[neg]) - np.exp(-y[neg] ** 2) * erfcx(-d[neg])
    t2 = np.exp(-y ** 2) * erfcx(x + y)
    return (np.pi / (2.0 * a)) * (t1 + t2)


def _I_qpar_1(a, z, qc):
    """I_1(a, z) = d/dz I_0(a, z)."""
    a = np.asarray(a, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    sgn = np.sign(z_arr)
    z_abs = np.abs(z_arr)
    x = a / (np.sqrt(2.0) * qc)
    y = qc * z_abs / np.sqrt(2.0)
    d = x - y
    t1 = np.empty_like(d)
    pos = d >= 0.0
    t1[pos] = np.exp(-y[pos] ** 2) * erfcx(d[pos])
    neg = ~pos
    t1[neg] = 2.0 * np.exp(x[neg] ** 2 - 2.0 * x[neg] * y[neg]) - np.exp(-y[neg] ** 2) * erfcx(-d[neg])
    t2 = np.exp(-y ** 2) * erfcx(x + y)
    return -sgn * (np.pi / 2.0) * (t1 - t2)


def _I_qpar_2(a, z, qc):
    """I_2(a, z) = d^2/dz^2 I_0(a, z)."""
    a = np.asarray(a, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    gauss = np.sqrt(2.0 * np.pi) * qc * np.exp(-0.5 * (qc * z) ** 2)
    return a ** 2 * _I_qpar_0(a, z, qc) - gauss


class CailleDisplacementModel:
    """Exact evaluation of D_u(rho, z) and its 1st/2nd derivatives in d_0 = 1 units.

    Supports both:
      - isotropic Gaussian cutoff: f(q) = exp(-q^2 / (2 qc^2))  (default when q_par_c is None)
      - smooth Brillouin-zone cutoff (Eq. 3): f(q) = exp(-q_perp^2 / (2 q_perp_c^2) - (|q_par| / q_par_c)^p_par)
    """

    def __init__(self, eta, ell, qc=None, n_qp=600, q_perp_c=None, q_par_c=None, p_par=4):
        self.eta = float(eta)
        self.ell = float(ell)
        self.pref = self.eta * self.ell / (np.pi ** 3)
        self.p_par = int(p_par)

        if q_par_c is None:
            if qc is None and q_perp_c is None:
                raise ValueError("Provide qc (isotropic) or q_par_c (smooth_bz).")
            qc_val = float(qc if qc is not None else q_perp_c)
            self.cutoff_mode = "isotropic"
            self.qc = qc_val
            self.q_perp_c = qc_val
            self.q_par_c = qc_val
            t = np.linspace(np.log(1e-5), np.log(8.0 * qc_val), int(n_qp))
            dt = t[1] - t[0]
            self.qp = np.exp(t)
            self.w = self.qp * dt
            self.a = self.ell * self.qp ** 2
            self.env = np.exp(-0.5 * (self.qp / self.q_perp_c) ** 2)
            self._qz = None
            self._qz_w = None
            self._env_qz = None
            self._inv_qz = None
            self.I0_0 = _I_qpar_0(self.a, np.zeros_like(self.a), self.qc)
            self.I2_0 = _I_qpar_2(self.a, np.zeros_like(self.a), self.qc)
        else:
            if q_perp_c is None and qc is None:
                raise ValueError("Provide q_perp_c (or qc) together with q_par_c for smooth_bz mode.")
            self.cutoff_mode = "smooth_bz"
            self.q_perp_c = float(q_perp_c if q_perp_c is not None else qc)
            self.q_par_c = float(q_par_c)
            # Unified asymptotic cutoff q_c = min(q_perp_c, sqrt(q_par_c / ell)) (Eqs. 5-6)
            self.qc = float(min(self.q_perp_c, np.sqrt(self.q_par_c / self.ell)))
            t = np.linspace(np.log(1e-5), np.log(8.0 * self.q_perp_c), int(n_qp))
            dt = t[1] - t[0]
            self.qp = np.exp(t)
            self.w = self.qp * dt
            self.a = self.ell * self.qp ** 2
            self.env = np.exp(-0.5 * (self.qp / self.q_perp_c) ** 2)

            qz_upper = 2.5 * self.q_par_c
            qz_edges = np.concatenate([
                [0.0],
                np.geomspace(1e-10, 0.5, 10, endpoint=False),
                np.linspace(0.5, qz_upper, 16),
            ])
            x12, w12 = np.polynomial.legendre.leggauss(12)
            self._qz = np.concatenate([
                0.5 * (e1 - e0) * x12 + 0.5 * (e1 + e0)
                for e0, e1 in zip(qz_edges[:-1], qz_edges[1:])
            ])
            self._qz_w = np.concatenate([
                0.5 * (e1 - e0) * w12
                for e0, e1 in zip(qz_edges[:-1], qz_edges[1:])
            ])
            self._env_qz = np.exp(-(self._qz / self.q_par_c) ** self.p_par)
            self._inv_qz = (
                2.0 * (self._qz_w * self._env_qz)[None, :]
                / (self._qz[None, :] ** 2 + self.a[:, None] ** 2)
            )
            self.I0_0 = np.sum(self._inv_qz, axis=1)
            self.I2_0 = -np.sum(self._inv_qz * (self._qz[None, :] ** 2), axis=1)

        self.var_wx = 0.5 * self.pref * np.sum(self.w * (0.5 * self.qp ** 3) * self.env * self.I0_0)
        self.var_wz = 0.5 * self.pref * np.sum(self.w * self.qp * self.env * (-self.I2_0))
        self.grad_rms = np.sqrt(2.0 * self.var_wx + self.var_wz)

    @classmethod
    def from_eta_anisotropy(cls, eta, ell, n_qp=600):
        """Construct from (eta, ell) using the isotropic cutoff q_c = sqrt(pi / ell)."""
        ell_f = float(ell)
        qc = float(np.sqrt(np.pi / ell_f))
        return cls(eta=float(eta), ell=ell_f, qc=qc, n_qp=n_qp)

    @classmethod
    def from_magnitude_anisotropy(cls, sigma_u, ell, n_qp=600):
        """Construct from nearest-layer undulation std sigma_u = sqrt(D_u(0,1)/2) and anisotropy ell.

        Locks the isotropic UV cutoff to q_c = sqrt(pi / ell) and solves eta linearly from D_u(0, 1) = 2 sigma_u^2.
        """
        ell_f = float(ell)
        qc = float(np.sqrt(np.pi / ell_f))
        unit_model = cls(eta=1.0, ell=ell_f, qc=qc, n_qp=n_qp)
        du1_unit = float(unit_model.eval_Du(np.array([0.0]), np.array([1.0]))[0, 0])
        eta = 2.0 * (float(sigma_u) ** 2) / du1_unit
        return cls(eta=eta, ell=ell_f, qc=qc, n_qp=n_qp)

    @classmethod
    def from_smooth_bz(cls, eta, ell, q_perp_c=8.0, q_par_c=1.25 * np.pi, p_par=4, n_qp=240):
        """Construct from (eta, ell) using the smooth Brillouin-zone cutoff of note_sub_rev.tex Eq. (3)."""
        return cls(
            eta=float(eta),
            ell=float(ell),
            n_qp=n_qp,
            q_perp_c=float(q_perp_c),
            q_par_c=float(q_par_c),
            p_par=int(p_par),
        )

    @classmethod
    def from_smooth_bz_magnitude(cls, sigma_u, ell, q_perp_c=8.0, q_par_c=1.25 * np.pi, p_par=4, n_qp=240):
        """Construct smooth-BZ model from nearest-layer std sigma_u = sqrt(D_u(0,1)/2) and ell."""
        unit_model = cls.from_smooth_bz(
            eta=1.0, ell=float(ell), q_perp_c=q_perp_c, q_par_c=q_par_c, p_par=p_par, n_qp=n_qp
        )
        du1_unit = float(unit_model.eval_Du(np.array([0.0]), np.array([1.0]))[0, 0])
        eta = 2.0 * (float(sigma_u) ** 2) / du1_unit
        return cls.from_smooth_bz(
            eta=eta, ell=float(ell), q_perp_c=q_perp_c, q_par_c=q_par_c, p_par=p_par, n_qp=n_qp
        )

    def _eval_I_qpar(self, z_1d, need_derivs=True):
        """Evaluate longitudinal integrals I_0, I_1, I_2 at z_1d (shape (nz,)) for all self.qp."""
        z = np.asarray(z_1d, dtype=np.float64)
        if self.cutoff_mode == "isotropic":
            nq, nz = len(self.qp), len(z)
            a_2d = np.broadcast_to(self.a[:, None], (nq, nz))
            z_2d = np.broadcast_to(z[None, :], (nq, nz))
            I0 = _I_qpar_0(a_2d, z_2d, self.qc)
            if not need_derivs:
                return I0, None, None
            I1 = _I_qpar_1(a_2d, z_2d, self.qc)
            I2 = _I_qpar_2(a_2d, z_2d, self.qc)
            return I0, I1, I2
        qz_z = self._qz[:, None] * z[None, :]
        I0 = self._inv_qz @ np.cos(qz_z)
        if not need_derivs:
            return I0, None, None
        I1 = -(self._inv_qz * self._qz[None, :]) @ np.sin(qz_z)
        I2 = -(self._inv_qz * (self._qz[None, :] ** 2)) @ np.cos(qz_z)
        return I0, I1, I2

    def eval_cutoff(self, q_perp, q_par):
        """Evaluate ultraviolet cutoff envelope f(q_perp, q_par)."""
        qp = np.asarray(q_perp, dtype=np.float64)
        qz = np.asarray(q_par, dtype=np.float64)
        if self.cutoff_mode == "isotropic":
            return np.exp(-0.5 * (qp ** 2 + qz ** 2) / (self.qc ** 2))
        return np.exp(-0.5 * (qp / self.q_perp_c) ** 2 - (np.abs(qz) / self.q_par_c) ** self.p_par)

    def eval_Su(self, q_perp, q_par):
        """Evaluate displacement power spectrum S_u(q) from note_sub_rev.tex Eq. (3)."""
        qp = np.asarray(q_perp, dtype=np.float64)
        qz = np.asarray(q_par, dtype=np.float64)
        f_q = self.eval_cutoff(qp, qz)
        denom = np.maximum(qz ** 2 + (self.ell * qp ** 2) ** 2, 1e-30)
        return (2.0 * self.eta * self.ell / np.pi) * f_q / denom

    def eval_n0_compressibility_powder(
        self, Q_arr, beta=1.0, d=0.0, profile="gaussian", n_mu_panels=12, mu_order=8
    ):
        """Exact powder average of beta^2 * P(Q_par) * Q_par^2 * S_u(Q) (Eqs. 27 & 33)."""
        Q_1d = np.asarray(Q_arr, dtype=np.float64)
        mu_gl, w_mu = composite_gl_grid(0.0, 1.0, n_panels=int(n_mu_panels), order=int(mu_order))
        qz = Q_1d[:, None] * mu_gl[None, :]
        qp = Q_1d[:, None] * np.sqrt(np.maximum(1.0 - mu_gl[None, :] ** 2, 0.0))
        d_val = float(d)
        if d_val <= 0.0:
            P_mu = 1.0
        elif profile == "gaussian":
            P_mu = gaussian_bilayer_form_factor_P(qz, d_val)
        elif profile == "slab":
            P_mu = uniform_slab_form_factor_P(qz, d_val)
        else:
            raise ValueError(f"Unknown bilayer profile: {profile!r}")
        Su = self.eval_Su(qp, qz)
        return (float(beta) ** 2) * ((P_mu * (qz ** 2) * Su) @ w_mu)

    def eval_Du(self, rho_1d, z_1d):
        """Evaluate D_u(rho, z) on mesh (len(rho_1d), len(z_1d))."""
        rho = np.asarray(rho_1d, dtype=np.float64)
        I0, _, _ = self._eval_I_qpar(z_1d, need_derivs=False)
        J0 = j0(rho[:, None] * self.qp[None, :])
        w_env = self.pref * self.w * self.qp * self.env
        Du = np.sum(w_env * self.I0_0) - (J0 * w_env[None, :]) @ I0
        return np.maximum(Du, 0.0)

    def eval_derivatives(self, rho_1d, z_1d):
        """Evaluate D_u and its 1st/2nd derivatives on mesh (len(rho_1d), len(z_1d))."""
        rho = np.asarray(rho_1d, dtype=np.float64)
        I0, I1, I2 = self._eval_I_qpar(z_1d, need_derivs=True)

        qr = rho[:, None] * self.qp[None, :]
        J0 = j0(qr)
        J1 = j1(qr)
        with np.errstate(divide="ignore", invalid="ignore"):
            J1_over_r = np.where(rho[:, None] > 1e-12, J1 / rho[:, None], 0.5 * self.qp[None, :])
        d2J0 = self.qp[None, :] * J1_over_r - (self.qp[None, :] ** 2) * J0
        w_env = self.pref * self.w * self.qp * self.env

        return {
            "Du": np.maximum(np.sum(w_env * self.I0_0) - (J0 * w_env[None, :]) @ I0, 0.0),
            "d_rho": ((self.qp[None, :] * J1) * w_env[None, :]) @ I0,
            "d_rho_over_r": ((self.qp[None, :] * J1_over_r) * w_env[None, :]) @ I0,
            "d_z": -(J0 * w_env[None, :]) @ I1,
            "d_rho2": -(d2J0 * w_env[None, :]) @ I0,
            "d_z2": -(J0 * w_env[None, :]) @ I2,
            "d_rz": ((self.qp[None, :] * J1) * w_env[None, :]) @ I1,
        }

    def eval_derivatives_points(self, rho_pts, z_pts, chunk_size=512):
        """Evaluate D_u and its 1st/2nd derivatives at arbitrary paired points (rho_pts[k], z_pts[k])."""
        rho_pts = np.asarray(rho_pts, dtype=np.float64).ravel()
        z_pts = np.asarray(z_pts, dtype=np.float64).ravel()
        n_pts = len(rho_pts)
        out = {k: np.empty(n_pts, dtype=np.float64) for k in ("Du", "d_rho", "d_rho_over_r", "d_z", "d_rho2", "d_z2", "d_rz")}
        w_env = self.pref * self.w * self.qp * self.env
        du_const = float(np.sum(w_env * self.I0_0))
        qp = self.qp[:, None]
        w_col = w_env[:, None]

        for start in range(0, n_pts, int(chunk_size)):
            end = min(start + int(chunk_size), n_pts)
            r = rho_pts[start:end][None, :]  # (1, c)
            z_chunk = z_pts[start:end]       # (c,)
            I0, I1, I2 = self._eval_I_qpar(z_chunk, need_derivs=True)

            qr = qp * r
            J0 = j0(qr)
            J1 = j1(qr)
            with np.errstate(divide="ignore", invalid="ignore"):
                J1_over_r = np.where(r > 1e-12, J1 / r, 0.5 * qp)
            d2J0 = qp * J1_over_r - (qp ** 2) * J0

            out["Du"][start:end] = np.maximum(du_const - np.sum(w_col * J0 * I0, axis=0), 0.0)
            out["d_rho"][start:end] = np.sum(w_col * (qp * J1) * I0, axis=0)
            out["d_rho_over_r"][start:end] = np.sum(w_col * (qp * J1_over_r) * I0, axis=0)
            out["d_z"][start:end] = -np.sum(w_col * J0 * I1, axis=0)
            out["d_rho2"][start:end] = -np.sum(w_col * d2J0 * I0, axis=0)
            out["d_z2"][start:end] = -np.sum(w_col * J0 * I2, axis=0)
            out["d_rz"][start:end] = np.sum(w_col * (qp * J1) * I1, axis=0)

        return out


# ---------------------------------------------------------------------------
# 2. Harmonic damping A_n(g_Psi) and dislocation-damped Caillé series
# ---------------------------------------------------------------------------

def defect_line_density(L_perp, a_psi):
    """Expected line length per volume for the anisotropic Gaussian envelope.

    L_perp and a_psi*L_perp are the physical correlation lengths. Rescaling
    an isotropic zero-line process stretches each tangent and the volume.
    For an isotropic unit tangent, abs(t_z) is uniform on [0, 1].
    """
    L, a = np.broadcast_arrays(np.asarray(L_perp, float), np.asarray(a_psi, float))
    if np.any(~np.isfinite(L) | ~np.isfinite(a) | (L <= 0) | (a <= 0)):
        raise ValueError("Correlation lengths and anisotropy must be positive and finite.")
    # Integral of sqrt(1 + (a^2 - 1)*t^2) from 0 to 1, divided by a.
    s = np.sqrt(np.abs(a**2 - 1))
    f = np.where(a < 1, np.arccos(np.minimum(a, 1)), np.arcsinh(s))
    ratio = np.divide(f, s, out=np.ones_like(s), where=s > 0)
    return (1 + ratio/a) / (2 * np.pi * L**2)


def phase_harmonic(g, m):
    """E[cos(m * delta theta)] for a circular Gaussian pair of real correlation g."""
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("m must be a positive integer.")
    g = np.asarray(g, dtype=np.float64)
    if not np.all(np.isfinite(g) & (np.abs(g) <= 1)):
        raise ValueError("The envelope correlation must lie in [-1, 1].")
    h = m / 2
    prefactor = np.exp(2 * lgamma(1 + h) - lgamma(1 + m))
    # Euler-transformed form stays finite at unit coherence.
    z = np.minimum(g * g, 1.0 - 1e-12)
    moment = prefactor * g**m * hyp2f1(h, h, 1 + m, z)
    return np.where(np.abs(g) == 1, g**m, moment)


def compute_An(g, n_max=8, *, burgers_layers=2):
    """Layer harmonic n samples phase moment H_(p*n), with p = |b|/d0."""
    if burgers_layers == 1:
        return np.stack([phase_harmonic(g, n) for n in range(1, n_max + 1)])
    if burgers_layers != 2:
        raise ValueError("burgers_layers must be 1 or 2.")
    # Retain the original even-order evaluation for existing fits.
    g2 = np.asarray(g, dtype=np.float64) ** 2
    out = np.zeros((n_max,) + g2.shape, dtype=np.float64)
    safe_g2 = np.minimum(g2, 1.0 - 1e-12)
    for n in range(1, n_max + 1):
        val = (1.0 - safe_g2) * (safe_g2 ** n) / comb(2 * n, n) * hyp2f1(n + 1, n + 1, 2 * n + 1, safe_g2)
        out[n - 1] = np.where(g2 >= 1.0 - 1e-12, 1.0, val)
    return out


def analytical_harmonic_C(rho, z, Du, xi=None, a_psi=1.0, n_max=8, *, burgers_layers=2):
    """Evaluate C(rho, z) from Eq. eq:caille_harmonic_series."""
    rho_2d = np.asarray(rho, dtype=np.float64)[:, None]
    z_2d = np.asarray(z, dtype=np.float64)[None, :]
    if xi is None or np.isinf(xi):
        An = np.ones((n_max, len(rho), len(z)), dtype=np.float64)
    else:
        g_psi = np.exp(-0.5 * (rho_2d ** 2 + (z_2d / a_psi) ** 2) / (xi ** 2))
        An = compute_An(g_psi, n_max=n_max, burgers_layers=burgers_layers)
    C = np.zeros((len(rho), len(z)), dtype=np.float64)
    for n in range(1, n_max + 1):
        C += 2.0 * An[n - 1] * np.cos(2.0 * np.pi * n * z_2d) * np.exp(-2.0 * (np.pi * n) ** 2 * Du)
    return C


def analytical_linearized_caille_C(rho, z, caille_model, xi=None, a_psi=1.0, n_max=8, beta=1.0, *, burgers_layers=2):
    """Evaluate real-space C_beta(rho, z) with the elastic-thinning Jacobian (Eqs. eq:caille_linearized_corr, eq:caille_linearized_corr_beta).

    Retains |n - grad u|^beta = 1 - beta * partial_z u + O(|grad u|^2) for beta in [0, 1],
    including the decoupled n=0 compressibility mode (beta^2 / 2) d_z^2 D_u and the
    reweighted n >= 1 harmonics (damped by A_n(g_Psi) when xi is finite).
    beta=0 reduces identically to analytical_harmonic_C (classical Caillé under full A2);
    beta=1 is the conserved-projected-mass (linearized longitudinal Jacobian) result.
    """
    rho_1d = np.asarray(rho, dtype=np.float64)
    z_1d = np.asarray(z, dtype=np.float64)
    rho_2d = rho_1d[:, None]
    z_2d = z_1d[None, :]
    if xi is None or np.isinf(xi):
        An = np.ones((n_max, len(rho_1d), len(z_1d)), dtype=np.float64)
    else:
        g_psi = np.exp(-0.5 * (rho_2d ** 2 + (z_2d / a_psi) ** 2) / (xi ** 2))
        An = compute_An(g_psi, n_max=n_max, burgers_layers=burgers_layers)

    derivs = caille_model.eval_derivatives(rho_1d, z_1d)
    Du = derivs["Du"]
    dz = derivs["d_z"]
    dz2 = derivs["d_z2"]
    b = float(beta)
    b2 = b * b

    C = 0.5 * b2 * dz2
    for n in range(1, n_max + 1):
        amp = An[n - 1] * np.exp(-2.0 * (np.pi * n) ** 2 * Du)
        C += 2.0 * (
            (1.0 + 0.5 * b2 * dz2 - b2 * (np.pi * n * dz) ** 2) * np.cos(2.0 * np.pi * n * z_2d)
            - (2.0 * b * np.pi * n * dz) * np.sin(2.0 * np.pi * n * z_2d)
        ) * amp
    return C


# ---------------------------------------------------------------------------
# 3. Cylindrical 2D scattering I(Q_perp, Q_parallel) and powder average I_0(Q)
# ---------------------------------------------------------------------------

def _trapz_weights(x):
    w = np.zeros_like(x)
    w[0] = 0.5 * (x[1] - x[0])
    w[-1] = 0.5 * (x[-1] - x[-2])
    w[1:-1] = 0.5 * (x[2:] - x[:-2])
    return w


def composite_gl_grid(a, b, n_panels, order=8):
    """Composite Gauss-Legendre nodes and weights on [a, b]."""
    edges = np.linspace(float(a), float(b), int(n_panels) + 1)
    gl_x, gl_w = np.polynomial.legendre.leggauss(int(order))
    mids = 0.5 * (edges[:-1] + edges[1:])
    halfs = 0.5 * (edges[1:] - edges[:-1])
    nodes = (mids[:, None] + halfs[:, None] * gl_x[None, :]).ravel()
    weights = (halfs[:, None] * gl_w[None, :]).ravel()
    return nodes, weights


def cylindrical_scattering_2d(rho, z, C_2d, Q_perp_1d, Q_par_1d, L_gauss=None, w_r=None):
    """Fast separable 2D cylindrical Fourier transform on (len(Q_perp_1d), len(Q_par_1d)).

    Returns I(Q_perp, Q_par) where rows index Q_perp and columns index Q_par.
    Uses explicit radial quadrature weights w_r (e.g. composite Gauss-Legendre) when provided,
    or Euler-Maclaurin endpoint-corrected trapezoidal weights at rho = 0 otherwise.
    """
    rho = np.asarray(rho, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if w_r is None:
        rw = rho * _trapz_weights(rho)
        if rho[0] == 0.0:
            rw[0] = ((rho[1] - rho[0]) ** 2) / 12.0
    else:
        rw = rho * np.asarray(w_r, dtype=np.float64)
    w_z = _trapz_weights(z)
    C_eff = C_2d.copy()
    if L_gauss is not None:
        rr2 = rho[:, None] ** 2 + z[None, :] ** 2
        C_eff *= np.exp(-0.5 * rr2 / (L_gauss ** 2))

    Cw = C_eff * rw[:, None] * w_z[None, :]
    Qp = np.abs(np.asarray(Q_perp_1d, dtype=np.float64))
    Qz = np.abs(np.asarray(Q_par_1d, dtype=np.float64))
    J_mat = j0(Qp[:, None] * rho[None, :])
    cos_mat = np.cos(z[:, None] * Qz[None, :])
    return 4.0 * np.pi * (J_mat @ Cw @ cos_mat)


def powder_average_I0(rho, z, C_2d, Q_arr, L_gauss=None, w_r=None):
    """Evaluate 3D powder average I_0(Q) = 4 pi int_0^inf dz int_0^inf rho drho C(rho, z) sinc(Q r / pi)."""
    rho = np.asarray(rho, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if w_r is None:
        rw = rho * _trapz_weights(rho)
        if rho[0] == 0.0:
            rw[0] = ((rho[1] - rho[0]) ** 2) / 12.0
    else:
        rw = rho * np.asarray(w_r, dtype=np.float64)
    w_z = _trapz_weights(z)
    C_eff = C_2d.copy()
    rr = np.sqrt(rho[:, None] ** 2 + z[None, :] ** 2)
    if L_gauss is not None:
        C_eff *= np.exp(-0.5 * (rr / L_gauss) ** 2)

    W_flat = (4.0 * np.pi * rw[:, None] * w_z[None, :] * C_eff).ravel()
    r_flat = rr.ravel()
    I0 = np.zeros(len(Q_arr), dtype=np.float64)
    for idx, Q in enumerate(Q_arr):
        I0[idx] = np.sum(W_flat * np.sinc(Q * r_flat / np.pi))
    return I0


def uniform_slab_form_factor_P(Q_par, d):
    """Uniform-slab form factor P(Q_par) = sinc^2(Q_par * d / 2) from Eq. eq:caille_PQ_SQ."""
    d_val = float(d)
    if d_val < 0.0:
        raise ValueError("Slab thickness d must be non-negative.")
    q_arr = np.asarray(Q_par, dtype=np.float64)
    if d_val == 0.0:
        out = np.ones_like(q_arr, dtype=np.float64)
    else:
        out = np.sinc(q_arr * d_val / (2.0 * np.pi)) ** 2
    return float(out) if np.ndim(Q_par) == 0 else out


def gaussian_bilayer_form_factor_P(Q_par, d):
    """Gaussian bilayer planar form factor P(Q_par) = exp(-(Q_par * d)^2) (note_sub_rev.tex Eq. 31)."""
    d_val = float(d)
    if d_val < 0.0:
        raise ValueError("Gaussian bilayer width d must be non-negative.")
    q_arr = np.asarray(Q_par, dtype=np.float64)
    if d_val == 0.0:
        out = np.ones_like(q_arr, dtype=np.float64)
    else:
        out = np.exp(-((q_arr * d_val) ** 2))
    return float(out) if np.ndim(Q_par) == 0 else out


def lorentzian_fluctuation_S(Q, c_fl, L_c):
    """Isotropic 3D Ornstein-Zernike Lorentzian S_fl(Q) = c_fl / (1 + Q^2 L_c^2) (note_sub_rev.tex Eq. 37)."""
    q_arr = np.asarray(Q, dtype=np.float64)
    out = float(c_fl) / (1.0 + (q_arr * float(L_c)) ** 2)
    return float(out) if np.ndim(Q) == 0 else out


def _eval_bilayer_P(Q_par, d, profile="slab"):
    if profile == "slab":
        return uniform_slab_form_factor_P(Q_par, d)
    if profile == "gaussian":
        return gaussian_bilayer_form_factor_P(Q_par, d)
    raise ValueError(f"Unknown bilayer profile: {profile!r}; expected 'slab' or 'gaussian'.")


def analytical_PQ_SQ_C(
    rho, z, Q_par, caille_model, d=0.0, xi=None, a_psi=1.0, n_max=8, beta=0.0, profile="slab",
    *, burgers_layers=2,
):
    """Evaluate C_{d,beta}(r, Q) = P(Q_par) * C_beta(rho, z) from Eq. eq:caille_PQ_SQ."""
    C_beta = analytical_linearized_caille_C(
        rho, z, caille_model, xi=xi, a_psi=a_psi, n_max=n_max, beta=beta, burgers_layers=burgers_layers
    )
    P_val = _eval_bilayer_P(Q_par, d, profile=profile)
    if np.ndim(Q_par) == 0:
        return float(P_val) * C_beta
    return C_beta[:, :, None] * np.asarray(P_val, dtype=np.float64)[None, None, :]


def cylindrical_scattering_2d_PQ_SQ(
    rho, z, C_2d, Q_perp_1d, Q_par_1d, d=0.0, L_gauss=None, w_r=None, profile="slab"
):
    """Evaluate aligned 2D scattering I_beta(Q_perp, Q_par) = P(Q_par) * S_beta(Q_perp, Q_par)."""
    I_s = cylindrical_scattering_2d(
        rho, z, C_2d, Q_perp_1d, Q_par_1d, L_gauss=L_gauss, w_r=w_r
    )
    P_par = np.asarray(_eval_bilayer_P(Q_par_1d, d, profile=profile), dtype=np.float64)
    return I_s * P_par[None, :]


def convolve_uniform_slab_z(z, C_2d, d, gl_order=32):
    """Convolve an even correlation C(rho, |z|) along z with the slab kernel (1 - |s|/d)/d."""
    z_1d = np.asarray(z, dtype=np.float64)
    C_arr = np.asarray(C_2d, dtype=np.float64)
    d_val = float(d)
    if d_val <= 0.0:
        return C_arr.copy()

    cs = CubicSpline(z_1d, C_arr, axis=1, bc_type=((1, np.zeros(C_arr.shape[0])), "not-a-knot"))
    x_gl, w_gl = np.polynomial.legendre.leggauss(int(gl_order))
    s_nodes = 0.5 * d_val * (x_gl + 1.0)
    s_weights = 0.5 * d_val * w_gl * ((1.0 - s_nodes / d_val) / d_val)

    out = np.zeros_like(C_arr)
    z_max = float(z_1d[-1])
    for s_val, w_val in zip(s_nodes, s_weights):
        zm = np.abs(z_1d - s_val)
        zp = np.minimum(z_1d + s_val, z_max)
        out += w_val * (cs(zm) + np.where(z_1d + s_val <= z_max, cs(zp), 0.0))
    return out


def convolve_gaussian_z(z, C_2d, d):
    """Convolve an even correlation C(rho, |z|) along z with the Gaussian self-convolution kernel.

    For bilayer profile sigma_d(s) = N(0, d^2), P(q) = |F_d(q)|^2 = exp(-q^2 d^2), whose inverse
    Fourier transform is N(0, 2 d^2), i.e., std = sqrt(2) * d.
    """
    z_1d = np.asarray(z, dtype=np.float64)
    C_arr = np.asarray(C_2d, dtype=np.float64)
    d_val = float(d)
    if d_val <= 0.0:
        return C_arr.copy()

    std = np.sqrt(2.0) * d_val
    w_z = _trapz_weights(z_1d)
    z_diff = z_1d[:, None] - z_1d[None, :]
    z_sum = z_1d[:, None] + z_1d[None, :]
    G = np.exp(-0.5 * (z_diff / std) ** 2) + np.exp(-0.5 * (z_sum / std) ** 2)
    K_mat = G * (w_z[None, :] / (np.sqrt(2.0 * np.pi) * std))
    return C_arr @ K_mat.T


def powder_average_I0_PQ_SQ(
    rho, z, C_2d, Q_arr, d=0.0, L_gauss=None, w_r=None, gl_order=32, profile="slab"
):
    """Evaluate exact 3D powder average of P(Q_par) * S_beta(Q_perp, Q_par) from Eq. eq:caille_PQ_SQ."""
    d_val = float(d)
    if d_val <= 0.0:
        return powder_average_I0(rho, z, C_2d, Q_arr, L_gauss=L_gauss, w_r=w_r)

    rho_1d = np.asarray(rho, dtype=np.float64)
    z_1d = np.asarray(z, dtype=np.float64)
    C_eff = np.asarray(C_2d, dtype=np.float64).copy()
    if L_gauss is not None:
        rr2 = rho_1d[:, None] ** 2 + z_1d[None, :] ** 2
        C_eff *= np.exp(-0.5 * rr2 / (float(L_gauss) ** 2))

    if profile == "slab":
        C_conv = convolve_uniform_slab_z(z_1d, C_eff, d=d_val, gl_order=gl_order)
    elif profile == "gaussian":
        C_conv = convolve_gaussian_z(z_1d, C_eff, d=d_val)
    else:
        raise ValueError(f"Unknown bilayer profile: {profile!r}; expected 'slab' or 'gaussian'.")
    return powder_average_I0(rho_1d, z_1d, C_conv, Q_arr, L_gauss=None, w_r=w_r)


# ---------------------------------------------------------------------------
# 4. Parameter-driven grid builder
# ---------------------------------------------------------------------------

def build_analysis_grids(
    xi,
    a_psi=1.0,
    q_min_over_2pi=0.1,
    q_max_over_2pi=5.0,
    n_det=241,
):
    """Build real-space and reciprocal-space grids scaled dynamically to (xi, a_psi, Q/(2*pi) range)."""
    xi_eff = float(xi) if (xi is not None and np.isfinite(xi)) else 8.0
    xi_z = float(a_psi) * xi_eff
    xi_max = max(xi_eff, xi_z)
    q_min = 2.0 * np.pi * float(q_min_over_2pi)
    q_max = 2.0 * np.pi * float(q_max_over_2pi)

    z_max_1d = max(12.0, 2.0 * xi_z)
    rho_max_1d = max(12.0, 2.5 * xi_eff)
    z_1d = np.linspace(0.08, z_max_1d, max(350, int(round(z_max_1d / 0.045))))
    rho_1d = np.linspace(0.08, rho_max_1d, max(220, int(round(rho_max_1d / 0.08))))

    # 2D cylindrical grid: composite Gauss-Legendre in rho (eliminates rho=0 endpoint error)
    # Panel width scaled so q_max * panel_w <= 11 radians per 8-point GL panel
    R_max = max(40.0, 6.0 * xi_max)
    L_win_caille = max(12.0, 2.0 * xi_max)
    panel_w = min(0.5, 11.0 / q_max)
    n_panels = max(40, int(np.ceil(R_max / panel_w)))
    rho_2d, w_rho_2d = composite_gl_grid(0.0, R_max, n_panels=n_panels, order=8)

    dz = min(0.08, np.pi / (2.5 * q_max))
    z_2d = np.linspace(0.0, R_max, int(round(R_max / dz)) + 1)

    # Powder Q grid: log-spaced in low-Q region, dense around every Bragg order 2*pi*n <= q_max
    q_low_end = min(0.75 * 2.0 * np.pi, q_max)
    segments = [np.geomspace(q_min, q_low_end, 60)] if q_min < q_low_end else []
    n_harm = int(np.floor(q_max_over_2pi + 1e-9))
    prev = q_low_end if segments else q_min
    half_win = 0.25 * 2.0 * np.pi
    for n in range(1, n_harm + 1):
        qn = 2.0 * np.pi * n
        lo = max(prev, qn - half_win)
        hi = min(q_max, qn + half_win)
        if lo > prev + 1e-6:
            segments.append(np.linspace(prev, lo, 25, endpoint=False))
        segments.append(np.linspace(lo, hi, 90, endpoint=(hi >= q_max - 1e-9)))
        prev = hi
    if prev < q_max - 1e-6:
        segments.append(np.linspace(prev, q_max, 25))
    Q_pow = np.unique(np.concatenate(segments))

    # 2D detector grid for beam parallel to layers covering [-q_max, q_max]
    Q_det = np.linspace(-q_max, q_max, int(n_det))

    return {
        "z_1d": z_1d,
        "rho_1d": rho_1d,
        "rho_2d": rho_2d,
        "w_rho_2d": w_rho_2d,
        "z_2d": z_2d,
        "R_max": R_max,
        "L_win_caille": L_win_caille,
        "Q_pow": Q_pow,
        "Q_det": Q_det,
        "n_harm_min": max(6, n_harm + 2),
    }


# ---------------------------------------------------------------------------
# 5. Two-Stage Conditional Gaussian Monte Carlo (Sec. 1.3 of manuscript)
# ---------------------------------------------------------------------------

def _sobol_standard_normal(n_mc, dim, seed):
    """Draw scrambled Sobol QMC standard normal samples of shape (n_mc_pow2, dim)."""
    m_pow = max(1, int(round(np.log2(max(2, int(n_mc))))))
    sampler = qmc.Sobol(d=int(dim), scramble=True, seed=int(seed))
    u = np.clip(sampler.random_base2(m=m_pow), 1e-12, 1.0 - 1e-12)
    return ndtri(u)


def _orthonormal_frame_from_k(k_arr):
    """Build orthonormal 3x3 frames R (N, 3, 3) whose first row is k_hat = k / |k|."""
    k_norm = np.linalg.norm(k_arr, axis=1, keepdims=True)
    e0 = k_arr / np.maximum(k_norm, 1e-15)
    ref = np.zeros_like(e0)
    ref[:, 0] = 1.0
    near_x = np.abs(e0[:, 0]) > 0.9
    ref[near_x, 0] = 0.0
    ref[near_x, 1] = 1.0
    e1 = ref - np.sum(ref * e0, axis=1, keepdims=True) * e0
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(e0, e1)
    return np.stack([e0, e1, e2], axis=1), k_norm[:, 0]


def compute_mean_sigma_mc(caille_model=None, xi=None, a_psi=1.0, n_samples=16384, seed=101):
    """Evaluate exact mean surface density <sigma> via Eq. eq:caille_mean_area using QMC."""
    has_disloc = xi is not None and np.isfinite(xi)
    M_psi = (
        np.diag([1.0 / xi ** 2, 1.0 / xi ** 2, 1.0 / (a_psi * xi) ** 2])
        if has_disloc
        else np.zeros((3, 3))
    )

    if caille_model is None:
        if not has_disloc:
            return 1.0
        k0 = np.array([0.0, 0.0, np.pi])
        L = np.linalg.cholesky(M_psi + np.outer(k0, k0))
        z_std = _sobol_standard_normal(n_samples, 3, seed)
        y = z_std @ L.T
        return float(np.mean(np.linalg.norm(y, axis=1)) / np.sqrt(2.0 * np.pi))

    z_all = _sobol_standard_normal(n_samples, 6 if has_disloc else 3, seed)
    w0 = np.column_stack([
        np.sqrt(caille_model.var_wx) * z_all[:, 0],
        np.sqrt(caille_model.var_wx) * z_all[:, 1],
        np.sqrt(caille_model.var_wz) * z_all[:, 2],
    ])
    n_minus_w = np.array([0.0, 0.0, 1.0])[None, :] - w0
    if not has_disloc:
        return float(np.mean(np.linalg.norm(n_minus_w, axis=1)))

    k0 = np.pi * n_minus_w
    M00 = M_psi[None, :, :] + k0[:, :, None] * k0[:, None, :]
    L = np.linalg.cholesky(M00)
    y = np.einsum("nij,nj->ni", L, z_all[:, 3:6])
    return float(np.mean(np.linalg.norm(y, axis=1)) / np.sqrt(2.0 * np.pi))


def build_mc_cylindrical_grid(r_max, z_max=None, n_rho_panels=6, rho_order=6, z_order_per_half=4):
    """Build composite Gauss-Legendre cylindrical grid (rho, z) for MC low-Q evaluation.

    Uses composite Gauss-Legendre in rho on [0, r_max] (eliminating the rho=0 endpoint
    error) and composite Gauss-Legendre on each lamellar half-period [m, m+0.5], [m+0.5, m+1]
    in z (clustering nodes near integer z to avoid aliasing).
    """
    if z_max is None:
        z_max = r_max
    rho_1d, w_rho = composite_gl_grid(0.0, float(r_max), n_panels=int(n_rho_panels), order=int(rho_order))
    n_half = max(2, int(round(2.0 * float(z_max))))
    z_1d, w_z = composite_gl_grid(0.0, 0.5 * n_half, n_panels=n_half, order=int(z_order_per_half))
    return rho_1d, w_rho, z_1d, w_z


def powder_average_I0_weighted(
    rho_1d, w_rho, z_1d, w_z, C_rz, Q_arr, L_gauss=None, interp_rho=True
):
    """Exact 3D powder average I_0(Q) on a cylindrical grid with arbitrary quadrature weights.

    I_0(Q) = 4 pi int_0^inf rho drho int_0^inf dz C(rho, z) sinc(Q sqrt(rho^2 + z^2) / pi).
    When ``interp_rho`` is True and ``Q_arr`` exceeds the Nyquist limit of ``rho_1d``,
    ``C_rz`` (which is smooth in rho) is cubic-spline interpolated onto a fine composite
    Gauss-Legendre rho grid so sinc(Q r / pi) never aliases across multi-peak Q ranges.
    """
    rho_1d = np.asarray(rho_1d, dtype=np.float64)
    w_rho = np.asarray(w_rho, dtype=np.float64)
    z_1d = np.asarray(z_1d, dtype=np.float64)
    w_z = np.asarray(w_z, dtype=np.float64)
    C_rz = np.asarray(C_rz, dtype=np.float64)
    Q_arr = np.asarray(Q_arr, dtype=np.float64)

    if interp_rho and len(rho_1d) >= 4:
        r_max = float(rho_1d[-1])
        q_max = float(np.max(Q_arr)) if len(Q_arr) > 0 else 0.0
        # Ensure at least ~10 GL nodes per oscillation of sinc(q_max * r / pi)
        n_rho_need = max(len(rho_1d), int(np.ceil(5.0 * q_max * r_max / np.pi)))
        if n_rho_need > len(rho_1d):
            n_panels = max(16, int(np.ceil(n_rho_need / 8.0)))
            rho_f, w_rho_f = composite_gl_grid(0.0, r_max, n_panels=n_panels, order=8)
            cs = CubicSpline(rho_1d, C_rz, axis=0, bc_type="natural")
            C_rz = cs(rho_f)
            rho_1d, w_rho = rho_f, w_rho_f

    R, Zg = np.meshgrid(rho_1d, z_1d, indexing="ij")
    r_mag = np.sqrt(R ** 2 + Zg ** 2)
    W2 = 4.0 * np.pi * (rho_1d * w_rho)[:, None] * w_z[None, :] * C_rz
    if L_gauss is not None:
        W2 = W2 * np.exp(-0.5 * (r_mag / float(L_gauss)) ** 2)
    out = np.empty(len(Q_arr), dtype=np.float64)
    for k, q_val in enumerate(Q_arr):
        out[k] = np.sum(W2 * np.sinc(q_val * r_mag / np.pi))
    return out


def mc_residual_case1_caille(rho_1d, z_1d, caille_model, n_mc=512, base_seed=1000):
    """Exact Case 1 (pure Caillé, xi -> inf) residual dC(rho, z) = C_exact - C_semianalytic.

    Evaluates Eq. eq:caille_defectfree_exact_sum by conditioning (w_0, w_r) on Delta u = z - m
    and subtracting the small-slope (A2) integrand sample-by-sample so the residual is O(|w|^2)
    and vanishes cleanly as r -> inf.
    """
    rho_1d = np.asarray(rho_1d, dtype=np.float64)
    z_1d = np.asarray(z_1d, dtype=np.float64)
    nr, nz = len(rho_1d), len(z_1d)
    R_grid, Z_grid = np.meshgrid(rho_1d, z_1d, indexing="ij")
    derivs = caille_model.eval_derivatives_points(R_grid.ravel(), Z_grid.ravel())
    Du = derivs["Du"].reshape(nr, nz)
    dr = derivs["d_rho"].reshape(nr, nz)
    dr_r = derivs["d_rho_over_r"].reshape(nr, nz)
    dz = derivs["d_z"].reshape(nr, nz)
    dr2 = derivs["d_rho2"].reshape(nr, nz)
    dz2 = derivs["d_z2"].reshape(nr, nz)
    drz = derivs["d_rz"].reshape(nr, nz)

    v_t0 = caille_model.var_wx
    v_z0 = caille_model.var_wz
    A_block = np.diag([v_t0, v_t0, v_z0])
    L_A = np.diag([np.sqrt(v_t0), np.sqrt(v_t0), np.sqrt(v_z0)])
    n_vec = np.array([0.0, 0.0, 1.0])
    idx_diag6 = np.arange(6)
    dC = np.zeros((nr, nz), dtype=np.float64)

    for i in range(nr):
        Z = _sobol_standard_normal(n_mc, 6, base_seed + i)
        w0_ind = Z[:, :3] @ L_A.T
        wr_ind = Z[:, 3:] @ L_A.T
        # Exact <sigma>^2 - 1 estimated with paired QMC draws
        sig2_m1 = np.mean(
            np.linalg.norm(n_vec[None, :] - w0_ind, axis=1)
            * np.linalg.norm(n_vec[None, :] - wr_ind, axis=1)
            - 1.0
        )

        for j in range(nz):
            du_var = Du[i, j]
            if du_var < 1e-12:
                continue
            c_w = np.array([0.5 * dr[i, j], 0.0, 0.5 * dz[i, j]])
            c_du = np.concatenate([c_w, c_w])
            B = np.array([
                [0.5 * dr2[i, j], 0.0, 0.5 * drz[i, j]],
                [0.0, 0.5 * dr_r[i, j], 0.0],
                [0.5 * drz[i, j], 0.0, 0.5 * dz2[i, j]],
            ])
            S_ww = np.block([[A_block, B], [B.T, A_block]])
            S_cond = S_ww - np.outer(c_du, c_du) / du_var
            S_cond = 0.5 * (S_cond + S_cond.T)
            S_cond[idx_diag6, idx_diag6] += 1e-13
            L_cond = np.linalg.cholesky(S_cond)
            W_fluct = Z @ L_cond.T

            z_val = z_1d[j]
            sig_du = np.sqrt(du_var)
            m_min = int(np.floor(z_val - 6.0 * sig_du))
            m_max = int(np.ceil(z_val + 6.0 * sig_du))
            du_vals = z_val - np.arange(m_min, m_max + 1)
            weights = np.exp(-0.5 * (du_vals ** 2) / du_var) / np.sqrt(2.0 * np.pi * du_var)

            acc = 0.0
            for idx_m, du_v in enumerate(du_vals):
                w_m = weights[idx_m]
                if w_m < 1e-14:
                    continue
                mu_w = (c_du / du_var) * du_v
                W = mu_w[None, :] + W_fluct
                k0_n = np.linalg.norm(n_vec[None, :] - W[:, :3], axis=1)
                kr_n = np.linalg.norm(n_vec[None, :] - W[:, 3:], axis=1)
                acc += w_m * np.mean(k0_n * kr_n - 1.0)
            dC[i, j] = acc - sig2_m1

    return dC


def mc_residual_case2_dislocation(rho_1d, z_1d, xi, a_psi=1.0, n_mc=1024, base_seed=2000):
    """Exact Case 2 (dislocations only, eta = 0) residual dC(rho, z) = C_exact - C_A1.

    Uses 6D conditional Gaussian QMC (Eq. eq:caille_conditional_gradient_cov) with:
      1. Exact 2x2 parallel-block analytical control variate f_{2x2} (from Cov_p[:2, :2]),
         removing 100% of the parallel-gradient and sin(2 pi z) variance analytically;
      2. High-precision uncoupled perpendicular residual (eliminating coupled/uncoupled
         peak-alignment mismatch);
      3. Cranley-Patterson shifted Sobol QMC per (rho, z) point so residual QMC errors are
         independent across grid points and never form coherent Q-space ripples.
    """
    rho_1d = np.asarray(rho_1d, dtype=np.float64)
    z_1d = np.asarray(z_1d, dtype=np.float64)
    nr, nz = len(rho_1d), len(z_1d)
    M_psi = np.diag([1.0 / xi ** 2, 1.0 / xi ** 2, 1.0 / (a_psi * xi) ** 2])
    k_vec = np.array([0.0, 0.0, np.pi])
    M00 = M_psi + np.outer(k_vec, k_vec)
    perm3 = [2, 0, 1]
    perm6 = [2, 5, 0, 1, 3, 4]  # (y0z, yrz, y0x, y0y, yrx, yry)
    M00_p = M00[np.ix_(perm3, perm3)]
    L0_p = np.linalg.cholesky(M00_p)
    f2_unc = M00_p[0, 0] / (np.pi ** 2)
    idx_diag = np.arange(6)

    # CRN paired uncoupled subtraction using the exact same Z_ij draws cancels the
    # large-r (r >> xi) perpendicular variance that would otherwise be amplified by 4*pi*r^2.
    m_pow = max(1, int(round(np.log2(max(2, int(n_mc))))))
    base_u = qmc.Sobol(d=6, scramble=True, seed=int(base_seed)).random_base2(m=m_pow)
    rng = np.random.default_rng(int(base_seed) + 12345)
    dC = np.zeros((nr, nz), dtype=np.float64)

    for i in range(nr):
        r_val = rho_1d[i]
        g = np.exp(-0.5 * (r_val ** 2 + (z_1d / a_psi) ** 2) / xi ** 2)
        mask = (g > 1e-10) & ((r_val > 0.0) | (z_1d > 0.0))
        if not np.any(mask):
            continue
        zm = z_1d[mask]
        gm = g[mask]
        rm = np.full_like(zm, r_val)
        n_m = len(zm)

        phi = np.pi * zm
        cp = np.cos(phi)
        sp = np.sin(phi)
        gb = gm * cp
        denom = np.maximum(1.0 - gb ** 2, 1e-12)
        inv_d = 1.0 / denom
        p0 = 1.0 / (2.0 * np.pi * np.sqrt(denom))
        f_A1 = ((1.0 - gm ** 2) * inv_d) * (
            1.0 + gb * np.arcsin(np.clip(gb, -1.0, 1.0)) / np.sqrt(denom)
        )

        dg = np.stack([-rm / xi ** 2, np.zeros(n_m), -zm / (a_psi * xi) ** 2], axis=1) * gm[:, None]
        ddg = np.zeros((n_m, 3, 3))
        ddg[:, 0, 0] = (rm ** 2 / xi ** 4 - 1.0 / xi ** 2) * gm
        ddg[:, 1, 1] = (-1.0 / xi ** 2) * gm
        ddg[:, 2, 2] = (zm ** 2 / (a_psi * xi) ** 4 - 1.0 / (a_psi * xi) ** 2) * gm
        ddg[:, 0, 2] = (rm * zm / (a_psi ** 2 * xi ** 4)) * gm
        ddg[:, 2, 0] = ddg[:, 0, 2]

        h0 = -dg * cp[:, None] + (gm * sp)[:, None] * k_vec[None, :]
        hr = dg * cp[:, None] - (gm * sp)[:, None] * k_vec[None, :]
        M0r = (
            -ddg * cp[:, None, None]
            + (dg[:, :, None] * k_vec[None, None, :] + k_vec[None, :, None] * dg[:, None, :]) * sp[:, None, None]
            + (gm * cp)[:, None, None] * np.outer(k_vec, k_vec)[None, :, :]
        )

        C00 = M00[None, :, :] - (h0[:, :, None] * h0[:, None, :]) * inv_d[:, None, None]
        Crr = M00[None, :, :] - (hr[:, :, None] * hr[:, None, :]) * inv_d[:, None, None]
        C0r = M0r + (gb * inv_d)[:, None, None] * (h0[:, :, None] * hr[:, None, :])

        Cov = np.empty((n_m, 6, 6))
        Cov[:, :3, :3] = C00
        Cov[:, 3:, 3:] = Crr
        Cov[:, :3, 3:] = C0r
        Cov[:, 3:, :3] = np.swapaxes(C0r, 1, 2)
        Cov = 0.5 * (Cov + np.swapaxes(Cov, 1, 2))
        Cov_p = Cov[:, perm6, :][:, :, perm6]
        Cov_p[:, idx_diag, idx_diag] += 1e-13

        # Exact analytical expectation of p0 * |y0z| * |yrz|
        s0 = np.sqrt(np.maximum(Cov_p[:, 0, 0], 1e-15))
        sr = np.sqrt(np.maximum(Cov_p[:, 1, 1], 1e-15))
        rho0r = np.clip(Cov_p[:, 0, 1] / (s0 * sr), -1.0, 1.0)
        f2_exact = p0 * (2.0 / np.pi) * s0 * sr * (
            np.sqrt(np.maximum(1.0 - rho0r ** 2, 0.0)) + rho0r * np.arcsin(rho0r)
        )

        L6 = np.linalg.cholesky(Cov_p)
        shifts = rng.random((n_m, 1, 6))
        Z_ij = ndtri(np.clip((base_u[None, :, :] + shifts) % 1.0, 1e-12, 1.0 - 1e-12))
        Y_p = np.einsum("nij,nmj->nmi", L6, Z_ij)
        y0 = np.sqrt(Y_p[:, :, 0] ** 2 + Y_p[:, :, 2] ** 2 + Y_p[:, :, 3] ** 2)
        yr = np.sqrt(Y_p[:, :, 1] ** 2 + Y_p[:, :, 4] ** 2 + Y_p[:, :, 5] ** 2)

        Y0_u = np.einsum("ij,nmj->nmi", L0_p, Z_ij[:, :, [0, 2, 3]])
        Yr_u = np.einsum("ij,nmj->nmi", L0_p, Z_ij[:, :, [1, 4, 5]])
        y0_u = np.linalg.norm(Y0_u, axis=2)
        yr_u = np.linalg.norm(Yr_u, axis=2)

        res_diff = np.mean(
            p0[:, None] * (y0 * yr - np.abs(Y_p[:, :, 0]) * np.abs(Y_p[:, :, 1]))
            - (1.0 / (2.0 * np.pi)) * (y0_u * yr_u - np.abs(Y0_u[:, :, 0]) * np.abs(Yr_u[:, :, 0])),
            axis=1,
        )

        dC[i, mask] = (f2_exact - f2_unc) - (f_A1 - 1.0) + res_diff

    return dC


def mc_residual_case3_both(rho_1d, z_1d, caille_model, xi, a_psi=1.0, n_mc=512, base_seed=3000):
    """Exact Case 3 (Caillé + dislocations) residual dC(rho, z) = C_exact - C_semianalytic.

    Implements the two-stage conditional Gaussian MC of Sec. 1.3 (Eqs. eq:caille_outer_covariance,
    eq:caille_conditional_gradient_cov, eq:caille_two_stage_mc) using 13D Cranley-Patterson
    shifted Sobol QMC, U = (w_0, w_r, Delta u) Cholesky ordering, k-aligned 6D inner Cholesky,
    and the exact 2x2 parallel-block analytical control variate so both parallel-gradient
    variance and Q-space ripples are suppressed.
    """
    rho_1d = np.asarray(rho_1d, dtype=np.float64)
    z_1d = np.asarray(z_1d, dtype=np.float64)
    nr, nz = len(rho_1d), len(z_1d)
    R_grid, Z_grid = np.meshgrid(rho_1d, z_1d, indexing="ij")
    derivs = caille_model.eval_derivatives_points(R_grid.ravel(), Z_grid.ravel())
    Du = derivs["Du"].reshape(nr, nz)
    dr = derivs["d_rho"].reshape(nr, nz)
    dr_r = derivs["d_rho_over_r"].reshape(nr, nz)
    dz = derivs["d_z"].reshape(nr, nz)
    dr2 = derivs["d_rho2"].reshape(nr, nz)
    dz2 = derivs["d_z2"].reshape(nr, nz)
    drz = derivs["d_rz"].reshape(nr, nz)

    M_psi = np.diag([1.0 / xi ** 2, 1.0 / xi ** 2, 1.0 / (a_psi * xi) ** 2])
    v_t0 = caille_model.var_wx
    v_z0 = caille_model.var_wz
    A_block = np.diag([v_t0, v_t0, v_z0])
    L_A = np.diag([np.sqrt(v_t0), np.sqrt(v_t0), np.sqrt(v_z0)])
    n_vec = np.array([0.0, 0.0, 1.0])
    perm6 = [0, 3, 1, 2, 4, 5]
    idx_diag6 = np.arange(6)
    idx_diag7 = np.arange(7)

    # Precompute a pool of 64 Cranley-Patterson shifted QMC draws with antithetic outer
    # pairing (+Zo, -Zo) and CRN-paired uncoupled baselines (f2_ind, res_ind).
    # Antithetic Z_out cancels 100% of the odd linear d_z u variance in f2_exact - f2_ind,
    # while CRN-paired res_ind cancels large-r perpendicular variance.
    m_half = max(1, int(round(np.log2(max(2, int(n_mc))))) - 1)
    base_u = qmc.Sobol(d=13, scramble=True, seed=int(base_seed)).random_base2(m=m_half)
    rng = np.random.default_rng(int(base_seed) + 54321)

    n_pool = 64
    pool_Z_out = []
    pool_Z_in = []
    pool_f2_ind = []
    pool_res_ind = []
    for _ in range(n_pool):
        shift = rng.random((1, 13))
        Zp = ndtri(np.clip((base_u + shift) % 1.0, 1e-12, 1.0 - 1e-12))
        Zo_half = Zp[:, :7]
        Zi_half = Zp[:, 7:13]
        Zo = np.vstack([Zo_half, -Zo_half])
        Zi = np.vstack([Zi_half, Zi_half])

        w0_i = Zo[:, 0:3] @ L_A.T
        wr_i = Zo[:, 3:6] @ L_A.T
        k0_i = np.pi * (n_vec[None, :] - w0_i)
        kr_i = np.pi * (n_vec[None, :] - wr_i)
        R0_i, kn0_i = _orthonormal_frame_from_k(k0_i)
        Rr_i, knr_i = _orthonormal_frame_from_k(kr_i)
        M00_i = np.einsum("nij,jk,nlk->nil", R0_i, M_psi, R0_i)
        M00_i[:, 0, 0] += kn0_i ** 2
        Mrr_i = np.einsum("nij,jk,nlk->nil", Rr_i, M_psi, Rr_i)
        Mrr_i[:, 0, 0] += knr_i ** 2
        f2_i = np.sqrt(M00_i[:, 0, 0] * Mrr_i[:, 0, 0]) / (np.pi ** 2)
        Y0_i = np.einsum("nij,nj->ni", np.linalg.cholesky(M00_i), Zi[:, [0, 2, 3]])
        Yr_i = np.einsum("nij,nj->ni", np.linalg.cholesky(Mrr_i), Zi[:, [1, 4, 5]])
        res_i = (
            np.linalg.norm(Y0_i, axis=1) * np.linalg.norm(Yr_i, axis=1)
            - np.abs(Y0_i[:, 0]) * np.abs(Yr_i[:, 0])
        ) / (2.0 * np.pi)

        pool_Z_out.append(Zo)
        pool_Z_in.append(Zi)
        pool_f2_ind.append(f2_i)
        pool_res_ind.append(res_i)
    n_eff = len(pool_Z_out[0])
    dC = np.zeros((nr, nz), dtype=np.float64)

    for i in range(nr):
        r_val = rho_1d[i]
        for j in range(nz):
            z_val = z_1d[j]
            if r_val == 0.0 and z_val == 0.0:
                continue
            g_ij = np.exp(-0.5 * (r_val ** 2 + (z_val / a_psi) ** 2) / xi ** 2)

            p_idx = (i * 41 + j * 17) % n_pool
            Z_out = pool_Z_out[p_idx]
            Z_in = pool_Z_in[p_idx]
            f2_ind = pool_f2_ind[p_idx]
            res_ind = pool_res_ind[p_idx]

            c_w = np.array([0.5 * dr[i, j], 0.0, 0.5 * dz[i, j]])
            B = np.array([
                [0.5 * dr2[i, j], 0.0, 0.5 * drz[i, j]],
                [0.0, 0.5 * dr_r[i, j], 0.0],
                [0.5 * drz[i, j], 0.0, 0.5 * dz2[i, j]],
            ])
            S_U = np.zeros((7, 7))
            S_U[0:3, 0:3] = A_block
            S_U[3:6, 3:6] = A_block
            S_U[0:3, 3:6] = B
            S_U[3:6, 0:3] = B.T
            S_U[6, 0:3] = c_w
            S_U[6, 3:6] = c_w
            S_U[0:3, 6] = c_w
            S_U[3:6, 6] = c_w
            S_U[6, 6] = Du[i, j]
            S_U = 0.5 * (S_U + S_U.T)
            S_U[idx_diag7, idx_diag7] += 1e-13
            L_U = np.linalg.cholesky(S_U)
            U = Z_out @ L_U.T

            w0 = U[:, 0:3]
            wr = U[:, 3:6]
            du = U[:, 6]
            k0 = np.pi * (n_vec[None, :] - w0)
            kr = np.pi * (n_vec[None, :] - wr)
            R0, kn0 = _orthonormal_frame_from_k(k0)
            Rr, knr = _orthonormal_frame_from_k(kr)

            if g_ij < 1e-10:
                M00_rot = np.einsum("nij,jk,nlk->nil", R0, M_psi, R0)
                M00_rot[:, 0, 0] += kn0 ** 2
                Mrr_rot = np.einsum("nij,jk,nlk->nil", Rr, M_psi, Rr)
                Mrr_rot[:, 0, 0] += knr ** 2
                f2_u = np.sqrt(M00_rot[:, 0, 0] * Mrr_rot[:, 0, 0]) / (np.pi ** 2)
                Y0_u = np.einsum("nij,nj->ni", np.linalg.cholesky(M00_rot), Z_in[:, [0, 2, 3]])
                Yr_u = np.einsum("nij,nj->ni", np.linalg.cholesky(Mrr_rot), Z_in[:, [1, 4, 5]])
                res_u = (
                    np.linalg.norm(Y0_u, axis=1) * np.linalg.norm(Yr_u, axis=1)
                    - np.abs(Y0_u[:, 0]) * np.abs(Yr_u[:, 0])
                ) / (2.0 * np.pi)
                dC[i, j] = np.mean((f2_u - f2_ind) + (res_u - res_ind))
                continue

            dphi = np.pi * (z_val - du)
            cp = np.cos(dphi)
            sp = np.sin(dphi)
            gb = g_ij * cp
            denom = np.maximum(1.0 - gb ** 2, 1e-12)
            inv_d = 1.0 / denom
            p0 = 1.0 / (2.0 * np.pi * np.sqrt(denom))

            f_A1_A2 = ((1.0 - g_ij ** 2) * inv_d) * (
                1.0 + gb * np.arcsin(np.clip(gb, -1.0, 1.0)) / np.sqrt(denom)
            )

            dg = np.array([-r_val / xi ** 2, 0.0, -z_val / (a_psi * xi) ** 2]) * g_ij
            ddg = np.array([
                [(r_val ** 2 / xi ** 4 - 1.0 / xi ** 2), 0.0, r_val * z_val / (a_psi ** 2 * xi ** 4)],
                [0.0, -1.0 / xi ** 2, 0.0],
                [r_val * z_val / (a_psi ** 2 * xi ** 4), 0.0, (z_val ** 2 / (a_psi * xi) ** 4 - 1.0 / (a_psi * xi) ** 2)],
            ]) * g_ij

            h0 = -dg[None, :] * cp[:, None] + (g_ij * sp)[:, None] * k0
            hr = dg[None, :] * cp[:, None] - (g_ij * sp)[:, None] * kr
            h0_r = np.einsum("nij,nj->ni", R0, h0)
            hr_r = np.einsum("nij,nj->ni", Rr, hr)
            M00_r = np.einsum("nij,jk,nlk->nil", R0, M_psi, R0)
            M00_r[:, 0, 0] += kn0 ** 2
            Mrr_r = np.einsum("nij,jk,nlk->nil", Rr, M_psi, Rr)
            Mrr_r[:, 0, 0] += knr ** 2

            M0r = (
                -ddg[None, :, :] * cp[:, None, None]
                + (dg[None, :, None] * kr[:, None, :] + k0[:, :, None] * dg[None, None, :]) * sp[:, None, None]
                + (g_ij * cp)[:, None, None] * (k0[:, :, None] * kr[:, None, :])
            )
            M0r_r = np.einsum("nij,njk,nlk->nil", R0, M0r, Rr)

            C00_r = M00_r - (h0_r[:, :, None] * h0_r[:, None, :]) * inv_d[:, None, None]
            Crr_r = Mrr_r - (hr_r[:, :, None] * hr_r[:, None, :]) * inv_d[:, None, None]
            C0r_r = M0r_r + (gb * inv_d)[:, None, None] * (h0_r[:, :, None] * hr_r[:, None, :])

            Cov = np.empty((n_eff, 6, 6))
            Cov[:, :3, :3] = C00_r
            Cov[:, 3:, 3:] = Crr_r
            Cov[:, :3, 3:] = C0r_r
            Cov[:, 3:, :3] = np.swapaxes(C0r_r, 1, 2)
            Cov = 0.5 * (Cov + np.swapaxes(Cov, 1, 2))
            Cov_p = Cov[:, perm6, :][:, :, perm6]
            Cov_p[:, idx_diag6, idx_diag6] += 1e-13

            # Exact 2x2 parallel-block analytical expectation
            s0 = np.sqrt(np.maximum(Cov_p[:, 0, 0], 1e-15))
            sr = np.sqrt(np.maximum(Cov_p[:, 1, 1], 1e-15))
            rho0r = np.clip(Cov_p[:, 0, 1] / (s0 * sr), -1.0, 1.0)
            f2_exact = p0 * (2.0 / np.pi) * s0 * sr * (
                np.sqrt(np.maximum(1.0 - rho0r ** 2, 0.0)) + rho0r * np.arcsin(rho0r)
            )

            L6 = np.linalg.cholesky(Cov_p)
            Y_p = np.einsum("nij,nj->ni", L6, Z_in)
            y0 = np.sqrt(Y_p[:, 0] ** 2 + Y_p[:, 2] ** 2 + Y_p[:, 3] ** 2)
            yr = np.sqrt(Y_p[:, 1] ** 2 + Y_p[:, 4] ** 2 + Y_p[:, 5] ** 2)
            res_mc = p0 * (y0 * yr - np.abs(Y_p[:, 0]) * np.abs(Y_p[:, 1]))

            dC[i, j] = np.mean((f2_exact - f2_ind) - (f_A1_A2 - 1.0) + (res_mc - res_ind))

    return dC


def compute_lowQ_mc_comparison(
    caille_model,
    xi,
    a_psi=1.0,
    Q_over_2pi=None,
    n_mc=512,
    r_max_mult=5.0,
    n_rho_panels=6,
    rho_order=6,
    z_order_per_half=4,
    n_rep=2,
    run_mc=True,
    seed=1000,
):
    """Compare semianalytic harmonic series vs. Sec. 1.3 conditional Gaussian MC in Q < pi.

    Computes I_0(Q) for Case 1 (L-P only), Case 2 (dislocations only), and Case 3 (both),
    returning both the semianalytic curves (fine grid) and, when ``run_mc=True``, the full
    MC curves along with independent-seed standard error estimates for Cases 2 and 3.
    Set ``run_mc=False`` for fast review of the semianalytic curves alone.
    """
    if Q_over_2pi is None:
        Q_over_2pi = np.concatenate([
            np.geomspace(0.008, 0.30, 28),
            np.linspace(0.32, 1.35, 36),
        ])
    Q_over_2pi = np.asarray(Q_over_2pi, dtype=np.float64)
    Q_arr = 2.0 * np.pi * Q_over_2pi

    # 1. High-accuracy semianalytic baseline on fine cylindrical grid
    grids_sa = build_analysis_grids(
        xi=xi,
        a_psi=a_psi,
        q_min_over_2pi=max(0.05, float(Q_over_2pi[0])),
        q_max_over_2pi=max(1.5, float(Q_over_2pi[-1])),
    )
    rho_sa = grids_sa["rho_2d"]
    w_rho_sa = grids_sa["w_rho_2d"]
    z_sa = grids_sa["z_2d"]
    L_win = grids_sa["L_win_caille"]
    Du_sa = caille_model.eval_Du(rho_sa, z_sa)
    n_harm = max(8, grids_sa["n_harm_min"])

    C1_caille = analytical_harmonic_C(rho_sa, z_sa, Du_sa, xi=None, n_max=n_harm)
    C1_sa = analytical_linearized_caille_C(rho_sa, z_sa, caille_model, xi=None, n_max=n_harm)
    C2_sa = analytical_harmonic_C(rho_sa, z_sa, np.zeros_like(Du_sa), xi=xi, a_psi=a_psi, n_max=n_harm)
    C3_caille = analytical_harmonic_C(rho_sa, z_sa, Du_sa, xi=xi, a_psi=a_psi, n_max=n_harm)
    C3_sa = analytical_linearized_caille_C(rho_sa, z_sa, caille_model, xi=xi, a_psi=a_psi, n_max=n_harm)
    C0_sa = 0.5 * caille_model.eval_derivatives(rho_sa, z_sa)["d_z2"]

    I1_caille = powder_average_I0(rho_sa, z_sa, C1_caille, Q_arr, L_gauss=L_win, w_r=w_rho_sa)
    I1_sa = powder_average_I0(rho_sa, z_sa, C1_sa, Q_arr, L_gauss=L_win, w_r=w_rho_sa)
    I2_sa = powder_average_I0(rho_sa, z_sa, C2_sa, Q_arr, L_gauss=None, w_r=w_rho_sa)
    I3_caille = powder_average_I0(rho_sa, z_sa, C3_caille, Q_arr, L_gauss=None, w_r=w_rho_sa)
    I3_sa = powder_average_I0(rho_sa, z_sa, C3_sa, Q_arr, L_gauss=L_win, w_r=w_rho_sa)
    I0_fine = powder_average_I0(rho_sa, z_sa, C0_sa, Q_arr, L_gauss=L_win, w_r=w_rho_sa)

    # Exact analytical n=0 smectic compressibility scattering <Q_par^2 S_u(Q)>_Omega (note_sub_rev.tex Eq. 27)
    I1_compress = caille_model.eval_n0_compressibility_powder(Q_arr, beta=1.0, d=0.0)

    res = {
        "Q_over_2pi": Q_over_2pi,
        "Q": Q_arr,
        "I1_caille": I1_caille,
        "I1_sa": I1_sa,
        "I2_sa": I2_sa,
        "I3_sa": I3_sa,
        "I1_compress": I1_compress,
        "run_mc": bool(run_mc),
    }
    if not run_mc:
        return res

    # 2. MC residual grid spanning [0, r_max_mult * xi]
    r_max_mc = float(r_max_mult) * float(xi)
    z_max_mc = float(r_max_mult) * float(a_psi) * float(xi)
    rho_mc, w_rho_mc, z_mc, w_z_mc = build_mc_cylindrical_grid(
        r_max_mc,
        z_max=z_max_mc,
        n_rho_panels=n_rho_panels,
        rho_order=rho_order,
        z_order_per_half=z_order_per_half,
    )

    # Case 1 MC residual (A2 slope correction; use z_order >= 8 to resolve sharp small-r peaks)
    z_ord_c1 = max(8, int(z_order_per_half))
    if z_ord_c1 > int(z_order_per_half):
        rho_c1, w_rho_c1, z_c1, w_z_c1 = build_mc_cylindrical_grid(
            r_max_mc,
            z_max=z_max_mc,
            n_rho_panels=n_rho_panels,
            rho_order=rho_order,
            z_order_per_half=z_ord_c1,
        )
    else:
        rho_c1, w_rho_c1, z_c1, w_z_c1 = rho_mc, w_rho_mc, z_mc, w_z_mc
    dC1 = mc_residual_case1_caille(rho_c1, z_c1, caille_model, n_mc=n_mc, base_seed=seed)
    dI1 = powder_average_I0_weighted(rho_c1, w_rho_c1, z_c1, w_z_c1, dC1, Q_arr, L_gauss=L_win)

    # Subtract only the smooth long-range n=0 mode 0.5 * d_z^2 D_u on the MC grid
    # (handled analytically on the fine grid as I0_fine) so Case 3 MC integrates only
    # the short-range residual without box-truncation ringing or window bias at Q=pi.
    C0_mc = 0.5 * caille_model.eval_derivatives(rho_mc, z_mc)["d_z2"]

    n_rep = max(1, int(n_rep))
    n_mc_c2 = max(1024, 2 * int(n_mc))
    dI2_reps, dI3_reps = [], []
    dC2_sum = np.zeros((len(rho_mc), len(z_mc)), dtype=np.float64)
    dC3_sum = np.zeros((len(rho_mc), len(z_mc)), dtype=np.float64)

    for rep in range(n_rep):
        dC2_r = mc_residual_case2_dislocation(
            rho_mc, z_mc, xi=xi, a_psi=a_psi, n_mc=n_mc_c2, base_seed=seed + 1000 * (rep + 1)
        )
        dI2_reps.append(powder_average_I0_weighted(rho_mc, w_rho_mc, z_mc, w_z_mc, dC2_r, Q_arr))
        dC2_sum += dC2_r

        dC3_r = mc_residual_case3_both(
            rho_mc, z_mc, caille_model, xi=xi, a_psi=a_psi, n_mc=n_mc, base_seed=seed + 5000 + 1000 * rep
        )
        dC3_short = dC3_r - C0_mc
        dI3_reps.append(
            powder_average_I0_weighted(rho_mc, w_rho_mc, z_mc, w_z_mc, dC3_short, Q_arr, L_gauss=None)
        )
        dC3_sum += dC3_short

    dI2_arr = np.asarray(dI2_reps, dtype=np.float64)
    dI3_arr = np.asarray(dI3_reps, dtype=np.float64)
    dI2 = np.mean(dI2_arr, axis=0)
    dI3 = np.mean(dI3_arr, axis=0)
    err2 = np.std(dI2_arr, axis=0, ddof=1) / np.sqrt(n_rep) if n_rep >= 2 else np.zeros_like(dI2)
    err3 = np.std(dI3_arr, axis=0, ddof=1) / np.sqrt(n_rep) if n_rep >= 2 else np.zeros_like(dI3)

    res.update({
        "I1_mc": I1_caille + dI1,
        "I2_mc": I2_sa + dI2,
        "I3_mc": I3_caille + I0_fine + dI3,
        "I2_mc_err": err2,
        "I3_mc_err": err3,
        "dI1": dI1,
        "dI2": dI2,
        "dI3": dI3,
        "rho_mc": rho_mc,
        "z_mc": z_mc,
        "dC2": dC2_sum / n_rep,
        "dC3": dC3_sum / n_rep,
    })
    return res


# ---------------------------------------------------------------------------
# 6. Finite-Thickness Curved-Interface MC & 1-Point Curvature Diagnostics
# ---------------------------------------------------------------------------

def _I_qpar_0_to_4(a, z, qc):
    """Evaluate I_m(a, z) = (d/dz)^m I_0(a, z) for m = 0..4 analytically."""
    a = np.asarray(a, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    I0 = _I_qpar_0(a, z, qc)
    I1 = _I_qpar_1(a, z, qc)
    G = np.sqrt(2.0 * np.pi) * qc * np.exp(-0.5 * (qc * z) ** 2)
    I2 = (a ** 2) * I0 - G
    I3 = (a ** 2) * I1 + (qc ** 2) * z * G
    I4 = (a ** 2) * I2 + (qc ** 2) * (1.0 - (qc * z) ** 2) * G
    return I0, I1, I2, I3, I4


def _bessel_j_over_sk(k, s):
    """Evaluate J_k(s) / s^k safely near s = 0 using a three-term Taylor series."""
    s = np.asarray(s, dtype=np.float64)
    sm = np.abs(s) < 1e-3
    ss = np.where(sm, 1.0, s)
    c0 = 1.0 / ((2.0 ** int(k)) * factorial(int(k)))
    s2 = s * s
    taylor = c0 * (1.0 - s2 / (4.0 * (k + 1)) + (s2 * s2) / (32.0 * (k + 1) * (k + 2)))
    return np.where(sm, taylor, jv(int(k), ss) / (ss ** int(k)))


def _onepoint_u_cov9(caille_model):
    """Exact 9x9 covariance of (grad u(0), V(0)) using 4th-order spectral D_u derivatives."""
    qp = caille_model.qp
    w_env = caille_model.pref * caille_model.w * caille_model.qp * caille_model.env
    I0, _, I2, _, I4 = _I_qpar_0_to_4(caille_model.a, np.zeros_like(caille_model.a), caille_model.qc)
    d1 = -(qp ** 2) * _bessel_j_over_sk(1, np.zeros_like(qp))
    d2 = (qp ** 4) * _bessel_j_over_sk(2, np.zeros_like(qp))

    def _s(fa, Ia):
        return -float(np.sum(w_env * fa * Ia))

    d0 = {
        "xx": _s(d1, I0), "yy": _s(d1, I0), "zz": _s(1.0, I2),
        "xxxx": _s(3.0 * d2, I0), "xxyy": _s(d2, I0), "yyyy": _s(3.0 * d2, I0),
        "xxzz": _s(d1, I2), "yyzz": _s(d1, I2), "zzzz": _s(1.0, I4),
    }
    alphas9 = [(0,), (1,), (2,), (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    names = "xyz"
    A9 = np.zeros((9, 9), dtype=np.float64)
    for a_idx, aa in enumerate(alphas9):
        sa = -0.5 * ((-1) ** len(aa))
        for b_idx, bb in enumerate(alphas9):
            key = "".join(names[c] for c in sorted(aa + bb))
            A9[a_idx, b_idx] = sa * d0.get(key, 0.0)
    return 0.5 * (A9 + A9.T)


def _safe_cholesky(S, jitter=1e-12):
    """Cholesky factor of symmetric PSD matrix S, falling back to clipped eigendecomposition."""
    S = 0.5 * (S + S.T)
    try:
        return np.linalg.cholesky(S + jitter * np.eye(S.shape[0]))
    except np.linalg.LinAlgError:
        ev, vec = np.linalg.eigh(S)
        return vec * np.sqrt(np.maximum(ev, 0.0))[None, :]


def compute_onepoint_curvature_stats_mc(
    caille_model, xi, a_psi=1.0, d=0.0, beta=1.0, n_samples=32768, seed=101
):
    """Exact 1-point area, normal-tilt, curvature, and slab-overlap statistics via 29D QMC.

    Evaluates Eq. eq:caille_onepoint_curvature_expectation by sampling (grad u, V) in 9D
    and the complex envelope 2-jet (Psi, grad Psi, hess Psi) conditioned on psi(0) = Psi_1(0) = 0
    via Hoffman-Ribak conditioning.
    """
    n_samps = int(n_samples)
    has_u = caille_model is not None and float(caille_model.eta) > 0.0
    has_disloc = xi is not None and np.isfinite(xi)
    dim = (9 if has_u else 0) + (20 if has_disloc else 1)
    Z = _sobol_standard_normal(n_samps, dim, seed)
    n_eff = len(Z)
    col = 0

    if has_u:
        A9 = _onepoint_u_cov9(caille_model)
        L9 = _safe_cholesky(A9)
        u9 = Z[:, col:col + 9] @ L9.T
        col += 9
        w = u9[:, :3]
        V = u9[:, 3:9]
        rms_tilt_u_deg = float(np.degrees(np.sqrt(2.0 * caille_model.var_wx)))
    else:
        w = np.zeros((n_eff, 3), dtype=np.float64)
        V = np.zeros((n_eff, 6), dtype=np.float64)
        rms_tilt_u_deg = 0.0

    if has_disloc:
        xi_f = float(xi)
        xi_z = float(a_psi) * xi_f
        alphas10 = [(), (0,), (1,), (2,), (0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        c0 = np.zeros((10, 10), dtype=np.int32)
        c1 = np.zeros((10, 10), dtype=np.int32)
        c2 = np.zeros((10, 10), dtype=np.int32)
        sgn = np.zeros((10, 10), dtype=np.float64)
        for i, ai in enumerate(alphas10):
            s_i = -1.0 if (len(ai) & 1) else 1.0
            for j, aj in enumerate(alphas10):
                sgn[i, j] = s_i
                for ax in ai + aj:
                    if ax == 0:
                        c0[i, j] += 1
                    elif ax == 1:
                        c1[i, j] += 1
                    else:
                        c2[i, j] += 1

        def _he5_0(sig):
            inv = -1.0 / sig
            return np.array([1.0, 0.0, -(inv ** 2), 0.0, 3.0 * (inv ** 4)], dtype=np.float64)

        hx0 = _he5_0(xi_f)
        hz0 = _he5_0(xi_z)
        S10 = sgn * hx0[c0] * hx0[c1] * hz0[c2]
        L10 = _safe_cholesky(S10)
        j1 = Z[:, col:col + 10] @ L10.T
        j2 = Z[:, col + 10:col + 20] @ L10.T
        j1_c = j1 - j1[:, 0:1] * S10[:, 0][None, :]
        g1 = j1_c[:, 1:4]
        dd1 = j1_c[:, 4:10]
        p2 = j2[:, 0]
        g2 = j2[:, 1:4]
    else:
        g1 = np.zeros((n_eff, 3), dtype=np.float64)
        dd1 = np.zeros((n_eff, 6), dtype=np.float64)
        p2 = Z[:, col]
        g2 = np.zeros((n_eff, 3), dtype=np.float64)

    nmw = np.array([0.0, 0.0, 1.0])[None, :] - w
    k = np.pi * nmw
    y = g1 - p2[:, None] * k
    yn = np.linalg.norm(y, axis=1)
    yhat = y / np.maximum(yn[:, None], 1e-15)

    nmw_norm = np.linalg.norm(nmw, axis=1)
    f_b = np.where(nmw_norm > 1e-12, nmw_norm ** (float(beta) - 1.0), 0.0)
    yn_beta = np.linalg.norm(g1 - (p2 * f_b)[:, None] * k, axis=1)

    B00 = dd1[:, 0] - 2.0 * g2[:, 0] * k[:, 0] + np.pi * p2 * V[:, 0]
    B11 = dd1[:, 1] - 2.0 * g2[:, 1] * k[:, 1] + np.pi * p2 * V[:, 1]
    B22 = dd1[:, 2] - 2.0 * g2[:, 2] * k[:, 2] + np.pi * p2 * V[:, 2]
    B01 = dd1[:, 3] - (g2[:, 0] * k[:, 1] + g2[:, 1] * k[:, 0]) + np.pi * p2 * V[:, 3]
    B02 = dd1[:, 4] - (g2[:, 0] * k[:, 2] + g2[:, 2] * k[:, 0]) + np.pi * p2 * V[:, 4]
    B12 = dd1[:, 5] - (g2[:, 1] * k[:, 2] + g2[:, 2] * k[:, 1]) + np.pi * p2 * V[:, 5]

    yh0, yh1, yh2 = yhat[:, 0], yhat[:, 1], yhat[:, 2]
    yBy = (
        yh0 * yh0 * B00 + yh1 * yh1 * B11 + yh2 * yh2 * B22
        + 2.0 * (yh0 * yh1 * B01 + yh0 * yh2 * B02 + yh1 * yh2 * B12)
    )
    H = -((B00 + B11 + B22) - yBy) / (2.0 * np.maximum(yn, 1e-15))
    adj00 = B11 * B22 - B12 * B12
    adj11 = B00 * B22 - B02 * B02
    adj22 = B00 * B11 - B01 * B01
    adj01 = B02 * B12 - B01 * B22
    adj02 = B01 * B12 - B02 * B11
    adj12 = B01 * B02 - B00 * B12
    yAdjy = (
        yh0 * yh0 * adj00 + yh1 * yh1 * adj11 + yh2 * yh2 * adj22
        + 2.0 * (yh0 * yh1 * adj01 + yh0 * yh2 * adj02 + yh1 * yh2 * adj12)
    )
    K = yAdjy / np.maximum(yn * yn, 1e-30)

    wt = yn / np.maximum(np.sum(yn), 1e-15)
    inv_s2pi = 1.0 / np.sqrt(2.0 * np.pi)
    sigma_mean = float(np.mean(yn) * inv_s2pi)
    sigma_beta_mean = float(np.mean(yn_beta) * inv_s2pi)
    rms_tilt_tot_deg = float(np.degrees(np.sqrt(np.sum(wt * np.arccos(np.clip(np.abs(yh2), 0.0, 1.0)) ** 2))))

    H_u = 0.5 * (V[:, 0] + V[:, 1])
    H_u_rms = float(np.std(H_u))
    d_val = float(d)
    H_u_rms_half_d = 0.5 * d_val * H_u_rms

    disc = np.sqrt(np.maximum(H * H - K, 0.0))
    k1 = H + disc
    k2 = H - disc
    kmax = np.abs(H) + disc

    if d_val > 0.0:
        half_d = 0.5 * d_val
        nonov = (half_d * kmax) <= 1.0
        frac_overlap = float(np.sum(wt * (~nonov)))
        K_mean_nonoverlap = float(np.sum(wt * np.where(nonov, K, 0.0)) / np.maximum(np.sum(wt * nonov), 1e-15))
        s_max = np.full(n_eff, half_d, dtype=np.float64)
        p1m = k1 > 1e-12
        p2m = k2 > 1e-12
        s_max = np.where(p1m, np.minimum(s_max, 1.0 / np.where(p1m, k1, 1.0)), s_max)
        s_max = np.where(p2m, np.minimum(s_max, 1.0 / np.where(p2m, k2, 1.0)), s_max)
        s_min = np.full(n_eff, -half_d, dtype=np.float64)
        n1m = k1 < -1e-12
        n2m = k2 < -1e-12
        s_min = np.where(n1m, np.maximum(s_min, 1.0 / np.where(n1m, k1, -1.0)), s_min)
        s_min = np.where(n2m, np.maximum(s_min, 1.0 / np.where(n2m, k2, -1.0)), s_min)
        vol_thick = (s_max - s_min) - H * (s_max ** 2 - s_min ** 2) + (K / 3.0) * (s_max ** 3 - s_min ** 3)
        phi_slab = float(np.mean(yn * np.maximum(vol_thick, 0.0)) * inv_s2pi)
    else:
        frac_overlap = 0.0
        K_mean_nonoverlap = float(np.sum(wt * K))
        phi_slab = 0.0

    return {
        "sigma_mean": sigma_mean,
        "sigma_beta_mean": sigma_beta_mean,
        "rms_tilt_u_deg": rms_tilt_u_deg,
        "rms_tilt_tot_deg": rms_tilt_tot_deg,
        "H_u_rms": H_u_rms,
        "H_u_rms_half_d": H_u_rms_half_d,
        "K_mean_nonoverlap": K_mean_nonoverlap,
        "frac_overlap": frac_overlap,
        "phi_slab": phi_slab,
    }


def _run_single_3d_realization_tsc(args):
    """Evaluate one 3D periodic realization of finite-thickness curved-interface scattering via TSC FFT."""
    if len(args) == 14:
        eta, ell, qc, xi, a_psi, beta, d_slab, Lx, Lz, Nx, Nz, n_s, q_max_bin, seed = args
        q_par_c, p_par = None, 4
    else:
        eta, ell, qc, xi, a_psi, beta, d_slab, Lx, Lz, Nx, Nz, n_s, q_max_bin, seed, q_par_c, p_par = args
    t0 = time.time()
    rng = np.random.default_rng(int(seed))
    hx, hy, hz = Lx / Nx, Lx / Nx, Lz / Nz
    V = Lx * Lx * Lz
    N_tot = Nx * Nx * Nz

    kx = (2.0 * np.pi * fftfreq(Nx, d=hx)).astype(np.float32)
    ky = (2.0 * np.pi * fftfreq(Nx, d=hy)).astype(np.float32)
    kz = (2.0 * np.pi * rfftfreq(Nz, d=hz)).astype(np.float32)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    QP2 = KX * KX + KY * KY
    Q2 = QP2 + KZ * KZ

    def _gen_hat(S_k):
        w = rng.standard_normal((Nx, Nx, Nz), dtype=np.float32)
        return rfftn(w, workers=1) * np.sqrt(np.maximum(np.float32(N_tot / V) * S_k, np.float32(0.0)))

    # 1. Layer displacement u(r) and gradient grad u(r)
    if float(eta) > 0.0:
        if q_par_c is None:
            cutoff_env = np.exp(np.float32(-0.5 / (qc * qc)) * Q2)
        else:
            cutoff_env = np.exp(
                np.float32(-0.5 / (qc * qc)) * QP2
                - (np.abs(KZ) / np.float32(q_par_c)) ** np.float32(p_par)
            )
        Su = (
            np.float32(2.0 * eta * ell / np.pi)
            * cutoff_env
            / np.maximum(KZ * KZ + (np.float32(ell) * QP2) ** 2, np.float32(1e-20))
        )
        Su[0, 0, 0] = 0.0
        u_hat = _gen_hat(Su)
        u = irfftn(u_hat, s=(Nx, Nx, Nz), workers=1)
        ux = irfftn(1j * KX * u_hat, s=(Nx, Nx, Nz), workers=1)
        uy = irfftn(1j * KY * u_hat, s=(Nx, Nx, Nz), workers=1)
        uz = irfftn(1j * KZ * u_hat, s=(Nx, Nx, Nz), workers=1)
        del u_hat, Su
    else:
        u = np.zeros((Nx, Nx, Nz), dtype=np.float32)
        ux = np.zeros_like(u)
        uy = np.zeros_like(u)
        uz = np.zeros_like(u)

    # 2. Complex dislocation envelope Psi = Psi_1 + i Psi_2
    has_disloc = xi is not None and np.isfinite(xi)
    if has_disloc:
        xi_f = float(xi)
        xi_z = float(a_psi) * xi_f
        S_psi = np.float32(((2.0 * np.pi) ** 1.5) * (xi_f * xi_f * xi_z)) * np.exp(
            np.float32(-0.5 * xi_f * xi_f) * QP2 + np.float32(-0.5 * xi_z * xi_z) * (KZ * KZ)
        )
        p1 = irfftn(_gen_hat(S_psi), s=(Nx, Nx, Nz), workers=1)
        p2 = irfftn(_gen_hat(S_psi), s=(Nx, Nx, Nz), workers=1)
        del S_psi
    else:
        p1 = np.ones((Nx, Nx, Nz), dtype=np.float32)
        p2 = np.zeros((Nx, Nx, Nz), dtype=np.float32)

    # 3. Nodal field psi(r) and spectral 1st/2nd derivatives
    z_1d = np.arange(Nz, dtype=np.float32) * np.float32(hz)
    phi = np.float32(np.pi) * (z_1d[None, None, :] - u)
    cp = np.cos(phi)
    sp = np.sin(phi)
    psi = p1 * cp - p2 * sp
    amp_im = p2 * cp + p1 * sp
    del u, p1, p2, cp, sp, phi, z_1d

    psi_hat = rfftn(psi, workers=1)
    yx = irfftn(1j * KX * psi_hat, s=(Nx, Nx, Nz), workers=1)
    yy = irfftn(1j * KY * psi_hat, s=(Nx, Nx, Nz), workers=1)
    yz = irfftn(1j * KZ * psi_hat, s=(Nx, Nx, Nz), workers=1)
    Bxx = irfftn(-(KX * KX) * psi_hat, s=(Nx, Nx, Nz), workers=1)
    Byy = irfftn(-(KY * KY) * psi_hat, s=(Nx, Nx, Nz), workers=1)
    Bzz = irfftn(-(KZ * KZ) * psi_hat, s=(Nx, Nx, Nz), workers=1)
    Bxy = irfftn(-(KX * KY) * psi_hat, s=(Nx, Nx, Nz), workers=1)
    Bxz = irfftn(-(KX * KZ) * psi_hat, s=(Nx, Nx, Nz), workers=1)
    Byz = irfftn(-(KY * KZ) * psi_hat, s=(Nx, Nx, Nz), workers=1)
    del psi_hat

    # 4. Singularity-free beta weight and (A1, A2(beta)) control-variate weight
    nmwx = -ux
    nmwy = -uy
    nmwz = np.float32(1.0) - uz
    nmw_norm = np.sqrt(nmwx * nmwx + nmwy * nmwy + nmwz * nmwz)
    f_b = np.where(nmw_norm > np.float32(1e-6), nmw_norm ** np.float32(beta - 1.0), np.float32(0.0))
    c_shift = amp_im * np.float32(np.pi) * (np.float32(1.0) - f_b)
    yn = np.sqrt(yx * yx + yy * yy + yz * yz)
    yn_beta = np.sqrt((yx + c_shift * nmwx) ** 2 + (yy + c_shift * nmwy) ** 2 + (yz + c_shift * nmwz) ** 2)
    w_beta_grid = yn_beta / np.maximum(yn, np.float32(1e-12))
    w_sa_grid = (np.float32(np.pi) * np.abs(amp_im) * (np.float32(1.0) - np.float32(beta) * uz)) / np.maximum(yn, np.float32(1e-12))
    del ux, uy, uz, nmwx, nmwy, nmwz, nmw_norm, f_b, c_shift, amp_im, yn_beta, yn

    # 5. Sub-voxel Cauchy-Crofton surface extraction along x, y, z edges (cubic-Hermite root)
    parts = []
    for ax, h_ax, dpa in [(0, hx, yx), (1, hy, yy), (2, hz, yz)]:
        psi1 = np.roll(psi, -1, axis=ax)
        mask = ((psi >= 0.0) & (psi1 < 0.0)) | ((psi < 0.0) & (psi1 >= 0.0))
        ix, iy, iz = np.nonzero(mask)
        if len(ix) == 0:
            continue
        p0 = psi[ix, iy, iz].astype(np.float64)
        p1_ = psi1[ix, iy, iz].astype(np.float64)
        t = p0 / (p0 - p1_)
        ix1 = (ix + (1 if ax == 0 else 0)) % Nx
        iy1 = (iy + (1 if ax == 1 else 0)) % Nx
        iz1 = (iz + (1 if ax == 2 else 0)) % Nz
        g0 = h_ax * dpa[ix, iy, iz]
        g1 = h_ax * dpa[ix1, iy1, iz1]
        for _ in range(2):
            t2 = t * t
            t3 = t2 * t
            val = (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + t) * g0 + (-2.0 * t3 + 3.0 * t2) * p1_ + (t3 - t2) * g1
            der = (6.0 * t2 - 6.0 * t) * p0 + (3.0 * t2 - 4.0 * t + 1.0) * g0 + (-6.0 * t2 + 6.0 * t) * p1_ + (3.0 * t2 - 2.0 * t) * g1
            t = np.clip(t - val / np.where(np.abs(der) > 1e-12, der, 1.0), 0.0, 1.0)
        om = 1.0 - t

        def _lerp(arr):
            return om * arr[ix, iy, iz] + t * arr[ix1, iy1, iz1]

        gx_c = _lerp(yx)
        gy_c = _lerp(yy)
        gz_c = _lerp(yz)
        gn_c = np.sqrt(gx_c * gx_c + gy_c * gy_c + gz_c * gz_c)
        yh0 = gx_c / np.maximum(gn_c, 1e-15)
        yh1 = gy_c / np.maximum(gn_c, 1e-15)
        yh2 = gz_c / np.maximum(gn_c, 1e-15)
        area_t = (hy * hz) if ax == 0 else ((hx * hz) if ax == 1 else (hx * hy))
        dA = area_t * np.abs(yh0 if ax == 0 else (yh1 if ax == 1 else yh2))
        wb = _lerp(w_beta_grid)
        wsa = _lerp(w_sa_grid)
        b00 = _lerp(Bxx)
        b11 = _lerp(Byy)
        b22 = _lerp(Bzz)
        b01 = _lerp(Bxy)
        b02 = _lerp(Bxz)
        b12 = _lerp(Byz)
        yBy = yh0 * yh0 * b00 + yh1 * yh1 * b11 + yh2 * yh2 * b22 + 2.0 * (yh0 * yh1 * b01 + yh0 * yh2 * b02 + yh1 * yh2 * b12)
        H = -((b00 + b11 + b22) - yBy) / (2.0 * np.maximum(gn_c, 1e-15))
        adj00 = b11 * b22 - b12 * b12
        adj11 = b00 * b22 - b02 * b02
        adj22 = b00 * b11 - b01 * b01
        adj01 = b02 * b12 - b01 * b22
        adj02 = b01 * b12 - b02 * b11
        adj12 = b01 * b02 - b00 * b12
        K = (
            yh0 * yh0 * adj00 + yh1 * yh1 * adj11 + yh2 * yh2 * adj22
            + 2.0 * (yh0 * yh1 * adj01 + yh0 * yh2 * adj02 + yh1 * yh2 * adj12)
        ) / np.maximum(gn_c * gn_c, 1e-30)
        parts.append((
            (ix + (t if ax == 0 else 0.0)) * hx,
            (iy + (t if ax == 1 else 0.0)) * hy,
            (iz + (t if ax == 2 else 0.0)) * hz,
            yh0, yh1, yh2, dA, wb, wsa, H, K,
        ))

    px = np.concatenate([x[0] for x in parts])
    py = np.concatenate([x[1] for x in parts])
    pz = np.concatenate([x[2] for x in parts])
    nx_ = np.concatenate([x[3] for x in parts])
    ny_ = np.concatenate([x[4] for x in parts])
    nz_ = np.concatenate([x[5] for x in parts])
    dA = np.concatenate([x[6] for x in parts])
    wb = np.concatenate([x[7] for x in parts])
    wsa = np.concatenate([x[8] for x in parts])
    H = np.concatenate([x[9] for x in parts])
    K = np.concatenate([x[10] for x in parts])
    sig_mean = float(np.sum(dA) / V)
    del psi, yx, yy, yz, Bxx, Byy, Bzz, Bxy, Bxz, Byz, w_beta_grid, w_sa_grid, parts

    # 6. Vectorized 3-point TSC quadratic B-spline deposition + exact window deconvolution
    inv_hx, inv_hy, inv_hz = 1.0 / hx, 1.0 / hy, 1.0 / hz

    def _tsc_deposit(xs, ys, zs, ws, out_flat=None):
        if out_flat is None:
            out_flat = np.zeros(N_tot, dtype=np.float64)
        fx = (xs * inv_hx) % Nx
        fy = (ys * inv_hy) % Nx
        fz = (zs * inv_hz) % Nz
        rx = np.rint(fx)
        ry = np.rint(fy)
        rz = np.rint(fz)
        ic = rx.astype(np.int32) % Nx
        jc = ry.astype(np.int32) % Nx
        kc = rz.astype(np.int32) % Nz
        dx = fx - rx
        dy = fy - ry
        dz = fz - rz
        wx = (0.5 * (0.5 - dx) ** 2, 0.75 - dx * dx, 0.5 * (0.5 + dx) ** 2)
        wy = (0.5 * (0.5 - dy) ** 2, 0.75 - dy * dy, 0.5 * (0.5 + dy) ** 2)
        wz = (0.5 * (0.5 - dz) ** 2, 0.75 - dz * dz, 0.5 * (0.5 + dz) ** 2)
        ixs = ((ic - 1) % Nx, ic, (ic + 1) % Nx)
        jys = ((jc - 1) % Nx, jc, (jc + 1) % Nx)
        kzs = ((kc - 1) % Nz, kc, (kc + 1) % Nz)
        sxy = Nx * Nz
        for ii, w_x in zip(ixs, wx):
            bi = ii * sxy
            for jj, w_y in zip(jys, wy):
                bij = bi + jj * Nz
                wxy = ws * w_x * w_y
                out_flat += np.bincount(bij + kzs[0], weights=wxy * wz[0], minlength=N_tot)
                out_flat += np.bincount(bij + kzs[1], weights=wxy * wz[1], minlength=N_tot)
                out_flat += np.bincount(bij + kzs[2], weights=wxy * wz[2], minlength=N_tot)
        return out_flat

    W_tsc = (
        (np.sinc(kx.astype(np.float64) * hx / (2.0 * np.pi)) ** 3)[:, None, None]
        * (np.sinc(ky.astype(np.float64) * hy / (2.0 * np.pi)) ** 3)[None, :, None]
        * (np.sinc(kz.astype(np.float64) * hz / (2.0 * np.pi)) ** 3)[None, None, :]
    ).astype(np.float32)
    inv_W2 = (np.float32(1.0) / np.maximum(W_tsc * W_tsc, np.float32(1e-6))) / np.float32(V)
    P_qpar = uniform_slab_form_factor_P(KZ.astype(np.float64), d_slab).astype(np.float32)

    def _psd_from_flat(flat, extra_P=None):
        f_hat = rfftn(flat.astype(np.float32).reshape(Nx, Nx, Nz), workers=1)
        p3 = (f_hat.real ** 2 + f_hat.imag ** 2) * inv_W2
        if extra_P is not None:
            p3 = p3 * extra_P
        p3[0, 0, 0] = 0.0
        return p3

    P_sa = _psd_from_flat(_tsc_deposit(px, py, pz, dA * wsa), extra_P=P_qpar)
    P_zero = _psd_from_flat(_tsc_deposit(px, py, pz, dA * wb), extra_P=P_qpar)

    dA_wb = dA * wb
    if float(d_slab) > 0.0:
        gl_x, gl_w = np.polynomial.legendre.leggauss(int(n_s))
        disc = np.sqrt(np.maximum(H * H - K, 0.0))
        k1 = H + disc
        k2 = H - disc
        half = 0.5 * float(d_slab)
        s_max = np.full_like(H, half)
        p1m = k1 > 1e-12
        p2m = k2 > 1e-12
        s_max = np.where(p1m, np.minimum(s_max, 1.0 / np.where(p1m, k1, 1.0)), s_max)
        s_max = np.where(p2m, np.minimum(s_max, 1.0 / np.where(p2m, k2, 1.0)), s_max)
        s_min = np.full_like(H, -half)
        n1m = k1 < -1e-12
        n2m = k2 < -1e-12
        s_min = np.where(n1m, np.maximum(s_min, 1.0 / np.where(n1m, k1, -1.0)), s_min)
        s_min = np.where(n2m, np.maximum(s_min, 1.0 / np.where(n2m, k2, -1.0)), s_min)
        mid = 0.5 * (s_min + s_max)
        hlf = 0.5 * (s_max - s_min)

        flat_tilt = np.zeros(N_tot, dtype=np.float64)
        flat_full = np.zeros(N_tot, dtype=np.float64)
        for j in range(int(n_s)):
            sj_t = half * gl_x[j]
            _tsc_deposit(px + sj_t * nx_, py + sj_t * ny_, pz + sj_t * nz_, dA_wb * (0.5 * gl_w[j]), out_flat=flat_tilt)
            sj_f = mid + hlf * gl_x[j]
            J_f = np.maximum(1.0 - 2.0 * H * sj_f + K * sj_f * sj_f, 0.0)
            _tsc_deposit(
                px + sj_f * nx_, py + sj_f * ny_, pz + sj_f * nz_,
                dA_wb * ((hlf / float(d_slab)) * gl_w[j] * J_f), out_flat=flat_full,
            )
        vol_frac_full = float(np.sum(flat_full) * float(d_slab) / V)
        P_tilt = _psd_from_flat(flat_tilt)
        P_full = _psd_from_flat(flat_full)
    else:
        vol_frac_full = 0.0
        P_tilt = P_zero
        P_full = P_zero

    # 7. Isotropic radial Q binning (2*dq width for Q < 2.5 to improve low-Q mode statistics, dq above)
    dq = 2.0 * np.pi / Lx
    e_low = np.arange(0.5 * dq, 2.5 + 1e-9, 2.0 * dq)
    if len(e_low) == 0:
        q_edges = np.arange(0.5 * dq, float(q_max_bin) + dq, dq)
    else:
        e_hi = np.arange(e_low[-1] + dq, float(q_max_bin) + dq, dq)
        q_edges = np.concatenate([e_low, e_hi])

    mult = np.full((Nx, Nx, len(kz)), 2.0, dtype=np.float32)
    mult[:, :, 0] = 1.0
    if Nz % 2 == 0:
        mult[:, :, -1] = 1.0

    qf = np.sqrt(Q2).ravel()
    mf = mult.ravel()
    b_idx = np.digitize(qf, q_edges) - 1
    n_bins = len(q_edges) - 1
    valid = (b_idx >= 0) & (b_idx < n_bins)
    bv = b_idx[valid]
    mv = mf[valid].astype(np.float64)
    denom = np.bincount(bv, weights=mv, minlength=n_bins)
    keep = denom > 0.0
    q_mean = (np.bincount(bv, weights=mv * qf[valid], minlength=n_bins)[keep]) / denom[keep]

    def _ravg(P3):
        return (np.bincount(bv, weights=mv * P3.ravel()[valid], minlength=n_bins)[keep]) / denom[keep]

    return (
        q_mean,
        _ravg(P_sa),
        _ravg(P_zero),
        _ravg(P_tilt),
        _ravg(P_full),
        sig_mean,
        vol_frac_full,
        time.time() - t0,
    )


def compute_finite_thickness_mc_coupling(
    eta,
    ell,
    qc,
    xi,
    a_psi,
    beta,
    d_slab,
    Lx=16.0,
    Lz=16.0,
    Nx=224,
    Nz=224,
    n_s=8,
    n_rep=4,
    q_max_tilde=None,
    seed=1001,
    max_workers=2,
    q_par_c=None,
    p_par=4,
):
    """Evaluate exact finite-thickness curved-interface scattering & CRN coupling ratios via 3D spectral MC.

    Runs ``n_rep`` periodic 3D realizations (``Lz`` must be an even integer for periodicity of e^{i pi z})
    and evaluates four CRN-paired estimators per realization:
      - ``I_sa_box``:   semianalytic weight (A1, A2(beta)) x P(Q_par)
      - ``I_zero_box``: full exact gradient weight |y_beta| x P(Q_par)
      - ``I_tilt_box``: normal-tilt bilayer F_d(Q . y_hat) without curvature volume Jacobian
      - ``I_full_box``: exact parallel-surface curvature-volume coupling (Eq. eq:caille_slab_fourier)

    When ``q_par_c`` is provided, uses the smooth Brillouin-zone cutoff
    exp(-q_perp^2 / (2 qc^2) - (|q_par| / q_par_c)^p_par); otherwise uses the isotropic Gaussian cutoff.
    Returns mean intensities, jackknife CRN ratios R_mode = mean(I_mode_box) / mean(I_sa_box) with SEs,
    and box-averaged geometric checks.
    """
    Lx = float(Lx)
    Lz = float(Lz)
    if abs(Lz - round(Lz)) > 1e-9 or (int(round(Lz)) % 2 != 0):
        raise ValueError(f"Lz must be an even integer for periodic exp(i*pi*z); got Lz={Lz}.")
    q_nyq = np.pi * int(Nx) / Lx
    q_max_bin = min(float(q_max_tilde), 0.95 * q_nyq) if q_max_tilde is not None else 0.95 * q_nyq

    t_start = time.time()
    n_rep = max(1, int(n_rep))
    task_args = [
        (float(eta), float(ell), float(qc), xi, float(a_psi), float(beta), float(d_slab),
         Lx, Lz, int(Nx), int(Nz), int(n_s), float(q_max_bin), int(seed) + 100 * r,
         None if q_par_c is None else float(q_par_c), int(p_par))
        for r in range(n_rep)
    ]

    if int(max_workers) > 1 and n_rep > 1:
        with ProcessPoolExecutor(max_workers=min(int(max_workers), n_rep)) as ex:
            reps = list(ex.map(_run_single_3d_realization_tsc, task_args))
    else:
        reps = [_run_single_3d_realization_tsc(a) for a in task_args]

    Q_tilde = reps[0][0]
    I_sa_reps = np.asarray([r[1] for r in reps], dtype=np.float64)
    I_zero_reps = np.asarray([r[2] for r in reps], dtype=np.float64)
    I_tilt_reps = np.asarray([r[3] for r in reps], dtype=np.float64)
    I_full_reps = np.asarray([r[4] for r in reps], dtype=np.float64)
    sigs = np.array([r[5] for r in reps], dtype=np.float64)
    vfs = np.array([r[6] for r in reps], dtype=np.float64)

    I_sa_box = np.mean(I_sa_reps, axis=0)
    I_zero_box = np.mean(I_zero_reps, axis=0)
    I_tilt_box = np.mean(I_tilt_reps, axis=0)
    I_full_box = np.mean(I_full_reps, axis=0)

    def _se(arr):
        return np.std(arr, axis=0, ddof=1) / np.sqrt(n_rep) if n_rep >= 2 else np.zeros(arr.shape[1], dtype=np.float64)

    def _ratio_jackknife(num_reps, den_reps):
        num_sum = np.sum(num_reps, axis=0)
        den_sum = np.sum(den_reps, axis=0)
        ratio = num_sum / np.maximum(den_sum, 1e-30)
        if n_rep < 2:
            return ratio, np.zeros_like(ratio)
        r_loo = np.empty_like(num_reps)
        for k in range(n_rep):
            r_loo[k] = (num_sum - num_reps[k]) / np.maximum(den_sum - den_reps[k], 1e-30)
        r_bar = np.mean(r_loo, axis=0)
        se = np.sqrt(((n_rep - 1.0) / n_rep) * np.sum((r_loo - r_bar[None, :]) ** 2, axis=0))
        return ratio, se

    R_zero, R_zero_se = _ratio_jackknife(I_zero_reps, I_sa_reps)
    R_tilt, R_tilt_se = _ratio_jackknife(I_tilt_reps, I_sa_reps)
    R_full, R_full_se = _ratio_jackknife(I_full_reps, I_sa_reps)

    return {
        "Q_tilde": Q_tilde,
        "I_sa_box": I_sa_box,
        "I_sa_box_se": _se(I_sa_reps),
        "I_zero_box": I_zero_box,
        "I_tilt_box": I_tilt_box,
        "I_full_box": I_full_box,
        "R_zero": R_zero,
        "R_zero_se": R_zero_se,
        "R_tilt": R_tilt,
        "R_tilt_se": R_tilt_se,
        "R_full": R_full,
        "R_full_se": R_full_se,
        "sigma_mean_box": float(np.mean(sigs)),
        "sigma_mean_box_se": float(np.std(sigs, ddof=1) / np.sqrt(n_rep)) if n_rep >= 2 else 0.0,
        "vol_frac_box": float(np.mean(vfs)),
        "elapsed_s": time.time() - t_start,
        "Lx": Lx,
        "Lz": Lz,
        "Nx": int(Nx),
        "Nz": int(Nz),
        "n_s": int(n_s),
        "n_rep": n_rep,
    }
