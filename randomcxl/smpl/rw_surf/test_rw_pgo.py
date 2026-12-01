"""
Tools for Random-Wave Domain Alignment Operator simulations.

Implements the domain alignment operator:
    psi(r) = exp[ (Gamma / 4) * (3 B - I) ] psi_0(r)
where:
    chi(r) = [[chi_1(r), chi_2(r)], [chi_2(r), -chi_1(r)]]
    n(r)   = principal unit eigenvector of chi(r) (headless nematic director)
    B      = (-lap)^(-1/2) [ -div( n(r) n(r)^T grad ) ] (-lap)^(-1/2)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, List, Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt


@dataclass
class PGOGrid2D:
    """2D padded spatial and spectral grid for FFT-based operator evaluation."""
    n_view: int
    l_view: float
    pad_each_side: int
    n_full: int
    l_full: float
    dx: float
    x_full: np.ndarray
    y_full: np.ndarray
    x_view: np.ndarray
    y_view: np.ndarray
    crop_slice: slice
    kx: np.ndarray
    ky: np.ndarray
    k_mag: np.ndarray
    kx_hat: np.ndarray
    ky_hat: np.ndarray


def make_grid_2d(
    l_view: float = 16.0,
    n_view: int = 512,
    pad_periods: float = 4.0,
) -> PGOGrid2D:
    """
    Construct a 2D periodic FFT grid with padding around the viewing window
    [0, l_view] x [0, l_view] to avoid periodic wrap-around artifacts.

    Parameters
    ----------
    l_view : float
        Viewing window side length in units of lamellar wavelength lambda_psi = 1.
    n_view : int
        Number of grid points along each axis in the viewing window.
    pad_periods : float
        Padding width on each side in units of lambda_psi.
    """
    dx = l_view / n_view
    pad_each_side = int(round(pad_periods / dx))
    n_full = n_view + 2 * pad_each_side
    l_full = n_full * dx

    x_1d_full = np.linspace(-pad_each_side * dx, l_view + pad_each_side * dx, n_full, endpoint=False)
    x_full, y_full = np.meshgrid(x_1d_full, x_1d_full, indexing="xy")

    crop_slice = slice(pad_each_side, pad_each_side + n_view)
    x_view = x_full[crop_slice, crop_slice]
    y_view = y_full[crop_slice, crop_slice]

    kx_1d = 2.0 * np.pi * np.fft.fftfreq(n_full, d=dx)
    kx, ky = np.meshgrid(kx_1d, kx_1d, indexing="xy")
    k_mag = np.sqrt(kx**2 + ky**2)
    k_safe = np.where(k_mag == 0.0, 1.0, k_mag)
    kx_hat = np.where(k_mag == 0.0, 0.0, kx / k_safe)
    ky_hat = np.where(k_mag == 0.0, 0.0, ky / k_safe)

    return PGOGrid2D(
        n_view=n_view,
        l_view=l_view,
        pad_each_side=pad_each_side,
        n_full=n_full,
        l_full=l_full,
        dx=dx,
        x_full=x_full,
        y_full=y_full,
        x_view=x_view,
        y_view=y_view,
        crop_slice=crop_slice,
        kx=kx,
        ky=ky,
        k_mag=k_mag,
        kx_hat=kx_hat,
        ky_hat=ky_hat,
    )


def _synthesize_isotropic_plane_waves(
    grid: PGOGrid2D,
    wavelength: float,
    sigma_rel: float,
    n_waves: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    """
    Synthesize a single centered, unit-variance isotropic Gaussian scalar field
    on the full grid via separable plane-wave superposition:
        sum_j cos(kx_j x + ky_j y + phi_j) = Re[ E_y^T E_x ].
    Supports arbitrarily narrow or strictly monochromatic spectra (sigma_rel >= 0)
    without square-lattice quantization artifacts.
    """
    k0 = 2.0 * np.pi / wavelength
    if sigma_rel > 0.0:
        k_mags = np.abs(rng.normal(k0, sigma_rel * k0, size=n_waves))
    else:
        k_mags = np.full(n_waves, k0)

    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_waves)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=n_waves)
    kx = k_mags * np.cos(angles)
    ky = k_mags * np.sin(angles)

    x_1d = grid.x_full[0, :]
    y_1d = grid.y_full[:, 0]
    ex = np.exp(1j * (kx[:, None] * x_1d[None, :] + phases[:, None]))
    ey = np.exp(1j * (ky[:, None] * y_1d[None, :]))
    return np.sqrt(2.0 / n_waves) * np.real(ey.T @ ex)


def generate_carrier_field_psi0(
    grid: PGOGrid2D,
    lambda_psi: float = 1.0,
    sigma_k_rel: float = 0.08,
    seed: int = 42,
    method: str = "plane_wave",
    n_waves: int = 1000,
) -> np.ndarray:
    """
    Generate the unit-variance isotropic random-wave carrier field psi_0(r)
    with a Gaussian radial wavenumber distribution P(k) centered at k0 = 2*pi/lambda_psi.

    Parameters
    ----------
    grid : PGOGrid2D
        Spatial/spectral grid object.
    lambda_psi : float
        Characteristic lamellar wavelength (default 1.0).
    sigma_k_rel : float
        Relative radial spectral width sigma_k / k0 (0 gives a monochromatic shell
        when method="plane_wave").
    seed : int
        Random seed for reproducibility.
    method : {"plane_wave", "fft"}
        Synthesis method. Default "plane_wave" uses separable isotropic plane-wave
        superposition (artifact-free for arbitrarily small sigma_k_rel). "fft" uses
        FFT-based Gaussian radial filtering on the periodic grid.
    n_waves : int
        Number of isotropic plane waves used when method="plane_wave".
    """
    rng = np.random.RandomState(seed)

    if method == "plane_wave":
        psi0 = _synthesize_isotropic_plane_waves(
            grid=grid,
            wavelength=lambda_psi,
            sigma_rel=sigma_k_rel,
            n_waves=n_waves,
            rng=rng,
        )
    elif method == "fft":
        if sigma_k_rel <= 0.0:
            raise ValueError("method='fft' requires sigma_k_rel > 0; use method='plane_wave' for monochromatic shells.")
        k0 = 2.0 * np.pi / lambda_psi
        sigma_k = sigma_k_rel * k0
        white_fft = np.fft.fft2(rng.randn(grid.n_full, grid.n_full))
        radial_env = np.exp(-0.5 * ((grid.k_mag - k0) / sigma_k) ** 2) * (grid.k_mag > 0.0)
        psi0 = np.real(np.fft.ifft2(white_fft * radial_env))
    else:
        raise ValueError(f"Unknown carrier synthesis method {method!r}; choose 'plane_wave' or 'fft'.")

    psi0 /= np.std(psi0)
    return psi0


def generate_guiding_tensor_chi(
    grid: PGOGrid2D,
    lambda_chi: float = 16.0,
    sigma_q_rel: float = 0.15,
    n_waves: int = 200,
    seed: int = 11,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate the 2D symmetric traceless Gaussian tensorial guiding field
        chi(r) = [[chi_1(r), chi_2(r)], [chi_2(r), -chi_1(r)]]
    from two independent, centered, unit-variance isotropic Gaussian scalar fields
    chi_1(r) and chi_2(r), and extract its headless principal unit eigenvector
    n(r) = (cos(theta), sin(theta)) with theta = 0.5 * atan2(chi_2, chi_1).

    Uses direct plane-wave superposition so wavelengths lambda_chi larger than
    the viewing box size are represented without box-quantization artifacts.

    Parameters
    ----------
    grid : PGOGrid2D
        Spatial/spectral grid object.
    lambda_chi : float
        Characteristic wavelength of chi(r) in units of lambda_psi.
    sigma_q_rel : float
        Relative wavenumber spread sigma_q / q0 of P_chi(q).
    n_waves : int
        Number of isotropic plane waves used per independent tensor component.
    seed : int
        Random seed.

    Returns
    -------
    chi1, chi2 : np.ndarray
        Independent symmetric traceless tensor components on the full grid.
    nx, ny : np.ndarray
        Principal unit eigenvector components n(r) on the full grid.
    """
    rng = np.random.RandomState(seed)
    chi1 = _synthesize_isotropic_plane_waves(grid, lambda_chi, sigma_q_rel, n_waves, rng)
    chi2 = _synthesize_isotropic_plane_waves(grid, lambda_chi, sigma_q_rel, n_waves, rng)

    theta = 0.5 * np.arctan2(chi2, chi1)
    nx = np.cos(theta)
    ny = np.sin(theta)
    return chi1, chi2, nx, ny


def apply_B_operator(
    f: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    grid: PGOGrid2D,
) -> np.ndarray:
    """
    Apply the dimensionless directional operator:
        B f = (-lap)^(-1/2) [ -div( n(r) n(r)^T grad f ) ] (-lap)^(-1/2)
    which is self-adjoint, sign-invariant under n -> -n, with spectrum in [0, 1].
    """
    f_fft = np.fft.fft2(f)
    # R = grad (-lap)^(-1/2) f -> Fourier multiplier +i k_hat
    rx = np.real(np.fft.ifft2(1j * grid.kx_hat * f_fft))
    ry = np.real(np.fft.ifft2(1j * grid.ky_hat * f_fft))

    # Pointwise projection onto local nematic director n(r)
    proj = nx * rx + ny * ry
    px = nx * proj
    py = ny * proj

    # -(-lap)^(-1/2) div P -> Fourier multiplier -i k_hat . P_fft
    px_fft = np.fft.fft2(px)
    py_fft = np.fft.fft2(py)
    bf = np.real(np.fft.ifft2(-1j * (grid.kx_hat * px_fft + grid.ky_hat * py_fft)))
    return bf


def apply_domain_alignment_operator(
    psi0: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    grid: PGOGrid2D,
    gamma: float = 16.0,
    n_steps: int = 16,
) -> np.ndarray:
    """
    Apply the domain alignment operator:
        psi(r) = exp[ (Gamma / 4) * (3 B - I) ] psi_0(r)
    by integrating the operator flow d(psi)/dt = (3 B - I) psi from t = 0 to t = Gamma / 4
    using 4th-order Runge-Kutta and rescaling to unit variance.

    Parameters
    ----------
    psi0 : np.ndarray
        Input isotropic carrier field.
    nx, ny : np.ndarray
        Principal unit director components n(r).
    grid : PGOGrid2D
        Spatial/spectral grid object.
    gamma : float
        Local alignment parameter Gamma.
    n_steps : int
        Number of RK4 integration steps for the operator exponential.
    """
    if gamma == 0.0:
        return psi0 / np.std(psi0)

    dt = (gamma / 4.0) / n_steps
    psi = psi0.copy()
    for _ in range(n_steps):
        k1 = 3.0 * apply_B_operator(psi, nx, ny, grid) - psi
        p2 = psi + 0.5 * dt * k1
        k2 = 3.0 * apply_B_operator(p2, nx, ny, grid) - p2
        p3 = psi + 0.5 * dt * k2
        k3 = 3.0 * apply_B_operator(p3, nx, ny, grid) - p3
        p4 = psi + dt * k3
        k4 = 3.0 * apply_B_operator(p4, nx, ny, grid) - p4
        psi = psi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        psi /= np.std(psi)
    return psi


def get_cet_c8_cmap():
    """
    Return the cyclic ColorCET CET_C8 colormap (colorcet:cet_c8).
    Uses `colorcet` or `cmap` if installed, otherwise falls back to an embedded
    33-stop LinearSegmentedColormap matching CET_C8.
    """
    try:
        import colorcet as cc
        return cc.cm.CET_C8
    except ImportError:
        pass
    try:
        from cmap import Colormap
        return Colormap("colorcet:cet_c8").to_mpl()
    except ImportError:
        pass

    from matplotlib.colors import LinearSegmentedColormap

    stops = [
        (0.9130, 0.5809, 0.5857), (0.9303, 0.6151, 0.5488), (0.9391, 0.6519, 0.5141),
        (0.9396, 0.6902, 0.4816), (0.9326, 0.7291, 0.4513), (0.9184, 0.7679, 0.4230),
        (0.8962, 0.8061, 0.3978), (0.8603, 0.8424, 0.3815), (0.8011, 0.8704, 0.3898),
        (0.7267, 0.8770, 0.4320), (0.6573, 0.8679, 0.4842), (0.5918, 0.8522, 0.5356),
        (0.5261, 0.8335, 0.5848), (0.4582, 0.8126, 0.6319), (0.3880, 0.7895, 0.6767),
        (0.3156, 0.7643, 0.7188), (0.2410, 0.7372, 0.7577), (0.1645, 0.7086, 0.7930),
        (0.0863, 0.6787, 0.8244), (0.0194, 0.6479, 0.8517), (0.0335, 0.6165, 0.8750),
        (0.1027, 0.5843, 0.8947), (0.1786, 0.5513, 0.9101), (0.2730, 0.5173, 0.9173),
        (0.3973, 0.4856, 0.9067), (0.5229, 0.4686, 0.8732), (0.6187, 0.4671, 0.8319),
        (0.6935, 0.4740, 0.7897), (0.7555, 0.4861, 0.7476), (0.8079, 0.5026, 0.7059),
        (0.8515, 0.5239, 0.6649), (0.8864, 0.5500, 0.6248), (0.9099, 0.5765, 0.5909),
    ]
    return LinearSegmentedColormap.from_list("cet_c8", stops, N=256)


def find_disclinations_2d(
    grid: PGOGrid2D,
    arg_n: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect +1/2 and -1/2 nematic disclinations on the viewing grid using the
    counter-clockwise plaquette winding number of arg_n = 2*theta in [0, 2*pi).

    Returns
    -------
    xp, yp : np.ndarray
        (x, y) coordinates of +1/2 disclination cores.
    xm, ym : np.ndarray
        (x, y) coordinates of -1/2 disclination cores.
    """
    def _wrap(delta: np.ndarray) -> np.ndarray:
        return (delta + np.pi) % (2.0 * np.pi) - np.pi

    p00 = arg_n[:-1, :-1]
    p01 = arg_n[:-1, 1:]
    p11 = arg_n[1:, 1:]
    p10 = arg_n[1:, :-1]

    winding = np.rint(
        (_wrap(p01 - p00) + _wrap(p11 - p01) + _wrap(p10 - p11) + _wrap(p00 - p10))
        / (2.0 * np.pi)
    ).astype(int)

    xc = 0.5 * (grid.x_view[:-1, :-1] + grid.x_view[:-1, 1:])
    yc = 0.5 * (grid.y_view[:-1, :-1] + grid.y_view[1:, :-1])

    plus_mask = winding > 0
    minus_mask = winding < 0
    return xc[plus_mask], yc[plus_mask], xc[minus_mask], yc[minus_mask]


def run_pgo_case(
    grid: PGOGrid2D,
    psi0_full: np.ndarray,
    lambda_chi: float = 16.0,
    gamma: float = 16.0,
    sigma_q_rel: float = 0.15,
    n_chi_waves: int = 200,
    chi_seed: int = 11,
    n_rk4_steps: int = 16,
) -> dict:
    """
    Run a single 2D domain alignment operator simulation driven by the symmetric
    traceless Gaussian tensorial guiding field chi(r), returning cropped fields
    on the viewing window [0, l_view] x [0, l_view].
    """
    chi1_full, chi2_full, nx_full, ny_full = generate_guiding_tensor_chi(
        grid=grid,
        lambda_chi=lambda_chi,
        sigma_q_rel=sigma_q_rel,
        n_waves=n_chi_waves,
        seed=chi_seed,
    )
    psi_full = apply_domain_alignment_operator(
        psi0=psi0_full,
        nx=nx_full,
        ny=ny_full,
        grid=grid,
        gamma=gamma,
        n_steps=n_rk4_steps,
    )

    s = grid.crop_slice
    chi1_view = chi1_full[s, s]
    chi2_view = chi2_full[s, s]
    arg_n_view = np.mod(np.arctan2(chi2_view, chi1_view), 2.0 * np.pi)
    theta_view = 0.5 * arg_n_view
    chi_norm_view = np.sqrt(chi1_view**2 + chi2_view**2)
    xp, yp, xm, ym = find_disclinations_2d(grid, arg_n_view)

    psi_view = psi_full[s, s]
    psi_view = psi_view / np.std(psi_view)

    return {
        "lambda_chi": lambda_chi,
        "gamma": gamma,
        "chi1": chi1_view,
        "chi2": chi2_view,
        "chi_norm": chi_norm_view,
        "theta": theta_view,
        "arg_n": arg_n_view,
        "disclinations_plus": (xp, yp),
        "disclinations_minus": (xm, ym),
        "nx": nx_full[s, s],
        "ny": ny_full[s, s],
        "psi": psi_view,
        "binary": (psi_view > 0.0).astype(float),
    }


def plot_pgo_cases(
    grid: PGOGrid2D,
    results: List[dict],
    axes: np.ndarray,
    director_stride: int = 24,
    ticks: Optional[Sequence[float]] = None,
    angle_cmap=None,
    mark_disclinations: bool = True,
    title_fontsize: float = 15.0,
    label_fontsize: float = 15.0,
    panel_fontsize: float = 15.0,
    tick_fontsize: float = 14.0,
) -> np.ndarray:
    """
    Plot 3 columns per case onto a caller-provided Matplotlib axes array of shape
    (len(results), 3), with bold panel labels (a), (b), ... at the upper-left corner,
    LaTeX column titles on the top row, headless nematic director rods n(r),
    optional +/-1/2 disclination markers, identical x/y ticks, and axes in units of lambda_psi.
    """
    axes_2d = np.atleast_2d(axes)
    n_rows = len(results)
    if axes_2d.shape != (n_rows, 3):
        raise ValueError(f"Expected axes of shape ({n_rows}, 3), got {axes_2d.shape}.")

    L = grid.l_view
    axis_ticks = np.linspace(0.0, L, 5) if ticks is None else list(ticks)
    cmap_angle = get_cet_c8_cmap() if angle_cmap is None else angle_cmap
    xq = grid.x_view[::director_stride, ::director_stride]
    yq = grid.y_view[::director_stride, ::director_stride]

    col_titles = [
        r"$\mathbf{n}(\mathbf{r})$ and $\arg\mathbf{n}(\mathbf{r})$",
        r"$\psi(\mathbf{r}) = \exp\!\left[\frac{\Gamma}{4}(3\mathcal{B}-\mathsf{I})\right]\psi_0(\mathbf{r})$",
        r"$\psi(\mathbf{r}) > 0$ white, $\psi(\mathbf{r}) < 0$ black",
    ]

    rod_kw = dict(
        headwidth=0,
        headlength=0,
        headaxislength=0,
        pivot="mid",
        scale=24,
        width=0.0045,
    )

    panel_idx = 0
    for row, res in enumerate(results):
        arg_n = res["arg_n"]
        nx = res["nx"]
        ny = res["ny"]
        psi = res["psi"]
        binary = res["binary"]
        xp, yp = res.get("disclinations_plus", (np.array([]), np.array([])))
        xm, ym = res.get("disclinations_minus", (np.array([]), np.array([])))

        nx_q = nx[::director_stride, ::director_stride]
        ny_q = ny[::director_stride, ::director_stride]

        # Column 0: Nematic orientation phase in [0, 2*pi] (colorcet:cet_c8) and headless director n(r)
        # Pre-map to RGBA so imshow interpolates in color space and never averages across the 0 / 2pi seam
        ax0 = axes_2d[row, 0]
        arg_rgba = cmap_angle(arg_n / (2.0 * np.pi))
        ax0.imshow(arg_rgba, extent=[0, L, 0, L], origin="lower")
        ax0.quiver(xq, yq, nx_q, ny_q, color="k", alpha=0.85, **rod_kw)

        # Column 1: Continuous aligned wave field psi(r)
        ax1 = axes_2d[row, 1]
        ax1.imshow(psi, extent=[0, L, 0, L], origin="lower", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
        ax1.quiver(xq, yq, nx_q, ny_q, color="k", alpha=0.75, **rod_kw)

        # Column 2: Binary phase rendering (psi > 0 white, psi < 0 black)
        ax2 = axes_2d[row, 2]
        ax2.imshow(binary, extent=[0, L, 0, L], origin="lower", cmap="gray", vmin=0, vmax=1)
        ax2.quiver(xq, yq, nx_q, ny_q, color="#32a877", alpha=0.85, **rod_kw)

        for col, ax in enumerate((ax0, ax1, ax2)):
            if mark_disclinations:
                if len(xp) > 0:
                    ax.scatter(
                        xp,
                        yp,
                        s=90,
                        marker="o",
                        facecolors="#ffd700",
                        edgecolors="black",
                        linewidths=1.8,
                        zorder=6,
                        label=r"$+1/2$",
                    )
                if len(xm) > 0:
                    ax.scatter(
                        xm,
                        ym,
                        s=105,
                        marker="^",
                        facecolors="#FF0000",
                        edgecolors="black",
                        linewidths=1.8,
                        zorder=6,
                        label=r"$-1/2$",
                    )
                if col == 0 and (len(xp) > 0 or len(xm) > 0):
                    ax.legend(
                        loc="upper right",
                        frameon=True,
                        facecolor="white",
                        framealpha=0.85,
                        edgecolor="none",
                        fontsize=12.5,
                        handletextpad=0.3,
                        borderpad=0.3,
                    )
            if row == 0:
                ax.set_title(col_titles[col], fontsize=title_fontsize, pad=10)
            ax.set_xlabel(r"$x / \lambda_\psi$", fontsize=label_fontsize)
            ax.set_ylabel(r"$y / \lambda_\psi$", fontsize=label_fontsize)
            ax.set_xticks(axis_ticks)
            ax.set_yticks(axis_ticks)
            ax.tick_params(axis="both", labelsize=tick_fontsize)
            for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
                tick_label.set_fontfamily("sans-serif")
            label_char = chr(ord("a") + panel_idx)
            ax.text(
                0.03,
                0.96,
                f"({label_char})",
                transform=ax.transAxes,
                fontsize=panel_fontsize,
                fontweight="bold",
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
            )
            panel_idx += 1

    return axes_2d
