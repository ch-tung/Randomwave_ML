"""
3D PyVista rendering of a 16-layer multilamellar cell combining:
  - Level 1: 3D Caille thermal displacement field u(r)
             S_u(q) = (2 pi eta ell / k0^2) * f(q) / (q_para^2 + ell^2 q_perp^4)
  - Level 2: Complex Gaussian dislocation envelope Psi(r) = Psi1(r) + i Psi2(r)

    psi(r) = Re[ Psi(r) * exp(i * k0 * (z - u(r))) ]

Dislocation lines (Psi1 = Psi2 = 0) are traced directly as 1D phase-winding
vortex lines and spline-smoothed into uniform-radius tubes.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pyvista as pv
from scipy.interpolate import splev, splrep


# =============================================================================
# Configuration
# =============================================================================

GRID_SIZE = 128                 # 128^3 grid (8 pts per layer, 16 pts per wavelength)
NUM_LAYERS = 16                 # 16 lamellar nodal layers across the cubic cell
ENVELOPE_PERIOD_RATIO = 6.0     # lambda_Psi / lambda_lam
RANDOM_SEED = 42

# Level 1 Caille displacement parameters
CAILLE_ETA = 0.45               # dimensionless Caille fluctuation exponent
CAILLE_ELL_OVER_D0 = 0.80       # penetration length ell / d0
CAILLE_QC_OVER_K0 = 0.90        # smooth UV cutoff q_c / k0 (keeps |grad u| < 1)

# Vortex-line tracing & smoothing
VORTEX_FACE_PREFILTER = True
VORTEX_FACE_ZERO_TOL = 0.0
VORTEX_TUBE_RADIUS = 0.60
MIN_VORTEX_SEGMENT_LENGTH = 0.0
SMOOTH_VORTEX_LINES = True
VORTEX_SMOOTHING_SCALE = 4
VORTEX_MIN_SMOOTH_POINTS = 5
VORTEX_SPLINE_SMOOTHING: float | None = None

ZERO_SURFACE_OPACITY = 1.0
TRANSLUCENT_SURFACE_OPACITY = 0.25
LINE_DOMAIN_OPACITY = 0.98

SHOW_PHI_SURFACE_EDGES = False
PHI_SURFACE_EDGE_COLOR = "black"
SHOW_TUBE_EDGES = False
TUBE_EDGE_COLOR = "black"

SLACK_RED = "#CE375C"
SURFACE_COLOR = "#A0A0A0"
DISLOCATION_COLOR = SLACK_RED
BACKGROUND_COLOR = "white"
BOUNDING_BOX_COLOR = "black"
BOUNDING_BOX_LINE_WIDTH = 1.2

USE_CUSTOM_LIGHTING = True
HEADLIGHT_INTENSITY = 0.55
TOP_LIGHT_INTENSITY = 0.75
AMBIENT_LIGHT_INTENSITY = 0.18

CAMERA_AZIMUTH_DEGREES = 34.0
CAMERA_POLAR_DEGREES = 62.0
CAMERA_ZOOM = 0.88

WINDOW_SIZE = (1300, 1300)
ANTIALIASING_MODE = "fxaa"

OUTPUT_DIR = Path("/home/antigravity")


# =============================================================================
# Field generation
# =============================================================================


def build_lowpass_gaussian_field(
    grid_size: int,
    xi_grid: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a periodic 3D real Gaussian field with covariance exp(-r^2 / (2 xi^2))."""

    white = rng.standard_normal((grid_size, grid_size, grid_size))
    fk = np.fft.rfftn(white)

    kx = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=1.0)
    ky = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=1.0)
    kz = 2.0 * np.pi * np.fft.rfftfreq(grid_size, d=1.0)
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2

    filt = np.exp(-0.25 * (xi_grid ** 2) * k2)
    filt[0, 0, 0] = 0.0

    field = np.fft.irfftn(fk * filt, s=(grid_size, grid_size, grid_size), axes=(0, 1, 2))
    field -= np.mean(field)
    field /= np.std(field)
    return field


def build_caille_displacement_field(
    grid_size: int,
    k0: float,
    eta: float,
    ell: float,
    q_c: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a periodic 3D Caille displacement field u(r) with spectrum:
        S_u(q) = (2 pi eta ell / k0^2) * exp(-(q_perp^2 + q_para^2) / (2 q_c^2))
                 / (q_para^2 + ell^2 q_perp^4)
    """

    white = rng.standard_normal((grid_size, grid_size, grid_size))
    fk = np.fft.rfftn(white)

    qx = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=1.0)
    qy = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=1.0)
    qz = 2.0 * np.pi * np.fft.rfftfreq(grid_size, d=1.0)

    q_perp2 = qx[:, None, None] ** 2 + qy[None, :, None] ** 2
    q_para2 = qz[None, None, :] ** 2
    q2 = q_perp2 + q_para2

    denom = q_para2 + (ell ** 2) * (q_perp2 ** 2)
    f_uv = np.exp(-0.5 * q2 / (q_c ** 2))

    # Avoid division by zero at q = 0 (zero-mean mode)
    S_u = np.zeros_like(denom)
    mask = denom > 0.0
    S_u[mask] = (2.0 * np.pi * eta * ell / (k0 ** 2)) * f_uv[mask] / denom[mask]

    # Exact discrete-to-continuum FFT scaling: <|fk|^2> = N^3, irfftn divides by N^3
    # -> Var(u) = (1/N^3) sum_{q != 0} S_u(q) ~ integral S_u(q) d^3q / (2 pi)^3
    u = np.fft.irfftn(fk * np.sqrt(S_u), s=(grid_size, grid_size, grid_size), axes=(0, 1, 2))
    return u


def build_caille_dislocation_fields(
    grid_size: int,
    num_layers: int,
    envelope_period_ratio: float,
    eta: float,
    ell_over_d0: float,
    qc_over_k0: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct Psi1, Psi2, u, and psi = Re[Psi * exp(i k0 (z - u))]."""

    rng = np.random.default_rng(seed)

    L = float(grid_size)
    d0 = L / float(num_layers)             # spacing between adjacent nodal planes
    lambda_lam = 2.0 * d0                  # full cosine wavelength (2 layers per 2 pi)
    k0 = 2.0 * np.pi / lambda_lam          # = pi / d0

    # Level 2: Complex dislocation envelope Psi
    lambda_psi = envelope_period_ratio * lambda_lam
    q_rms = 2.0 * np.pi / lambda_psi
    xi_grid = np.sqrt(3.0) / q_rms

    psi1 = build_lowpass_gaussian_field(grid_size, xi_grid, rng)
    psi2 = build_lowpass_gaussian_field(grid_size, xi_grid, rng)

    # Level 1: 3D Caille displacement field u(r)
    ell = ell_over_d0 * d0
    q_c = qc_over_k0 * k0
    u = build_caille_displacement_field(grid_size, k0, eta, ell, q_c, rng)

    z = np.arange(grid_size, dtype=float)[None, None, :]
    phase = k0 * (z - u)
    psi = psi1 * np.cos(phase) - psi2 * np.sin(phase)

    u_rms_over_d0 = float(np.std(u)) / d0
    grad_u_rms = float(
        np.sqrt(
            np.mean(np.gradient(u, axis=0) ** 2)
            + np.mean(np.gradient(u, axis=1) ** 2)
            + np.mean(np.gradient(u, axis=2) ** 2)
        )
    )
    print(
        f"Grid: {grid_size}^3 | Layers: {num_layers} | d0={d0:.2f} | "
        f"lambda_Psi={lambda_psi:.1f} (xi={xi_grid:.1f}) | "
        f"Caille: eta={eta:.2f}, ell/d0={ell_over_d0:.2f}, q_c/k0={qc_over_k0:.1f} | "
        f"u_rms/d0={u_rms_over_d0:.3f}, |grad u|_rms={grad_u_rms:.3f}"
    )
    return psi1, psi2, u, psi


# =============================================================================
# Vortex-line tracing and spline smoothing
# =============================================================================


def _wrapped_phase_difference(delta: np.ndarray) -> np.ndarray:
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def _plaquette_winding(
    p00: np.ndarray,
    p10: np.ndarray,
    p11: np.ndarray,
    p01: np.ndarray,
) -> np.ndarray:
    total = (
        _wrapped_phase_difference(p10 - p00)
        + _wrapped_phase_difference(p11 - p10)
        + _wrapped_phase_difference(p01 - p11)
        + _wrapped_phase_difference(p00 - p01)
    )
    return np.rint(total / (2.0 * np.pi)).astype(np.int8)


def _face_zero_candidate(
    f00: np.ndarray,
    f10: np.ndarray,
    f11: np.ndarray,
    f01: np.ndarray,
    *,
    zero_tol: float,
) -> np.ndarray:
    f_min = np.minimum(np.minimum(f00, f10), np.minimum(f11, f01))
    f_max = np.maximum(np.maximum(f00, f10), np.maximum(f11, f01))
    tol = float(zero_tol)
    return (f_min <= tol) & (f_max >= -tol)


def _prefiltered_plaquette_winding(
    phase_corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    real_corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    imag_corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    zero_tol: float,
) -> np.ndarray:
    candidate = _face_zero_candidate(*real_corners, zero_tol=zero_tol) & _face_zero_candidate(
        *imag_corners,
        zero_tol=zero_tol,
    )
    winding = np.zeros(candidate.shape, dtype=np.int8)
    if not np.any(candidate):
        return winding

    p00, p10, p11, p01 = phase_corners
    winding[candidate] = _plaquette_winding(
        p00[candidate],
        p10[candidate],
        p11[candidate],
        p01[candidate],
    )
    return winding


def phase_winding_faces(
    phi_real: np.ndarray,
    phi_imag: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    phase = np.angle(phi_real + 1j * phi_imag)

    if VORTEX_FACE_PREFILTER:
        wx = _prefiltered_plaquette_winding(
            (phase[:, :-1, :-1], phase[:, 1:, :-1], phase[:, 1:, 1:], phase[:, :-1, 1:]),
            (phi_real[:, :-1, :-1], phi_real[:, 1:, :-1], phi_real[:, 1:, 1:], phi_real[:, :-1, 1:]),
            (phi_imag[:, :-1, :-1], phi_imag[:, 1:, :-1], phi_imag[:, 1:, 1:], phi_imag[:, :-1, 1:]),
            zero_tol=VORTEX_FACE_ZERO_TOL,
        )
        wy = _prefiltered_plaquette_winding(
            (phase[:-1, :, :-1], phase[:-1, :, 1:], phase[1:, :, 1:], phase[1:, :, :-1]),
            (phi_real[:-1, :, :-1], phi_real[:-1, :, 1:], phi_real[1:, :, 1:], phi_real[1:, :, :-1]),
            (phi_imag[:-1, :, :-1], phi_imag[:-1, :, 1:], phi_imag[1:, :, 1:], phi_imag[1:, :, :-1]),
            zero_tol=VORTEX_FACE_ZERO_TOL,
        )
        wz = _prefiltered_plaquette_winding(
            (phase[:-1, :-1, :], phase[1:, :-1, :], phase[1:, 1:, :], phase[:-1, 1:, :]),
            (phi_real[:-1, :-1, :], phi_real[1:, :-1, :], phi_real[1:, 1:, :], phi_real[:-1, 1:, :]),
            (phi_imag[:-1, :-1, :], phi_imag[1:, :-1, :], phi_imag[1:, 1:, :], phi_imag[:-1, 1:, :]),
            zero_tol=VORTEX_FACE_ZERO_TOL,
        )
        return wx, wy, wz

    wx = _plaquette_winding(phase[:, :-1, :-1], phase[:, 1:, :-1], phase[:, 1:, 1:], phase[:, :-1, 1:])
    wy = _plaquette_winding(phase[:-1, :, :-1], phase[:-1, :, 1:], phase[1:, :, 1:], phase[1:, :, :-1])
    wz = _plaquette_winding(phase[:-1, :-1, :], phase[1:, :-1, :], phase[1:, 1:, :], phase[:-1, 1:, :])
    return wx, wy, wz


def trace_vortex_segments(
    phi_real: np.ndarray,
    phi_imag: np.ndarray,
    *,
    min_segment_length: float = MIN_VORTEX_SEGMENT_LENGTH,
) -> pv.PolyData:
    wx, wy, wz = phase_winding_faces(phi_real, phi_imag)
    nx, ny, nz = phi_real.shape

    points: list[tuple[float, float, float]] = []
    lines: list[int] = []

    def add_segment(a: np.ndarray, b: np.ndarray) -> None:
        if np.linalg.norm(b - a) < min_segment_length:
            return
        start = len(points)
        points.append(tuple(a))
        points.append(tuple(b))
        lines.extend((2, start, start + 1))

    face_count = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.uint8)
    face_count += (wx[:-1, :, :] != 0)
    face_count += (wx[1:, :, :] != 0)
    face_count += (wy[:, :-1, :] != 0)
    face_count += (wy[:, 1:, :] != 0)
    face_count += (wz[:, :, :-1] != 0)
    face_count += (wz[:, :, 1:] != 0)

    active_cells = np.argwhere(face_count >= 2)
    for i, j, k in active_cells:
        face_points: list[np.ndarray] = []

        if wx[i, j, k] != 0:
            face_points.append(np.array([i, j + 0.5, k + 0.5], dtype=float))
        if wx[i + 1, j, k] != 0:
            face_points.append(np.array([i + 1, j + 0.5, k + 0.5], dtype=float))
        if wy[i, j, k] != 0:
            face_points.append(np.array([i + 0.5, j, k + 0.5], dtype=float))
        if wy[i, j + 1, k] != 0:
            face_points.append(np.array([i + 0.5, j + 1, k + 0.5], dtype=float))
        if wz[i, j, k] != 0:
            face_points.append(np.array([i + 0.5, j + 0.5, k], dtype=float))
        if wz[i, j, k + 1] != 0:
            face_points.append(np.array([i + 0.5, j + 0.5, k + 1], dtype=float))

        if len(face_points) == 2:
            add_segment(face_points[0], face_points[1])
        elif len(face_points) > 2:
            center = np.mean(face_points, axis=0)
            for face_point in face_points:
                add_segment(face_point, center)

    poly = pv.PolyData()
    if points:
        poly.points = np.asarray(points)
        poly.lines = np.asarray(lines, dtype=np.int_)
    return poly


def _polydata_segments_to_paths(poly: pv.PolyData) -> list[np.ndarray]:
    if poly.n_points == 0 or poly.n_lines == 0:
        return []

    raw_points = np.asarray(poly.points)
    point_ids: dict[tuple[float, float, float], int] = {}
    points: list[np.ndarray] = []
    adjacency: dict[int, set[int]] = {}

    def merged_id(point: np.ndarray) -> int:
        key = tuple(np.round(point.astype(float), 6))
        if key not in point_ids:
            point_ids[key] = len(points)
            points.append(np.asarray(point, dtype=float))
            adjacency[point_ids[key]] = set()
        return point_ids[key]

    lines = np.asarray(poly.lines)
    cursor = 0
    edges: set[tuple[int, int]] = set()
    while cursor < len(lines):
        n_in_cell = int(lines[cursor])
        ids = lines[cursor + 1 : cursor + 1 + n_in_cell]
        cursor += n_in_cell + 1
        if n_in_cell != 2:
            continue
        a = merged_id(raw_points[int(ids[0])])
        b = merged_id(raw_points[int(ids[1])])
        if a == b:
            continue
        edge = tuple(sorted((a, b)))
        if edge in edges:
            continue
        edges.add(edge)
        adjacency[a].add(b)
        adjacency[b].add(a)

    visited_edges: set[tuple[int, int]] = set()
    paths: list[np.ndarray] = []

    def walk(start: int, nxt: int) -> list[int]:
        path = [start, nxt]
        visited_edges.add(tuple(sorted((start, nxt))))
        prev, cur = start, nxt

        while True:
            candidates = [
                node
                for node in adjacency[cur]
                if node != prev and tuple(sorted((cur, node))) not in visited_edges
            ]
            if len(candidates) != 1 or len(adjacency[cur]) != 2:
                break
            nxt_node = candidates[0]
            visited_edges.add(tuple(sorted((cur, nxt_node))))
            path.append(nxt_node)
            prev, cur = cur, nxt_node
        return path

    branch_or_end_nodes = [node for node, neighbors in adjacency.items() if len(neighbors) != 2]
    for node in branch_or_end_nodes:
        for neighbor in adjacency[node]:
            edge = tuple(sorted((node, neighbor)))
            if edge not in visited_edges:
                paths.append(np.array([points[idx] for idx in walk(node, neighbor)]))

    for a, b in edges:
        edge = tuple(sorted((a, b)))
        if edge in visited_edges:
            continue
        loop = walk(a, b)
        paths.append(np.array([points[idx] for idx in loop]))

    return [path for path in paths if len(path) >= 2]


def _smooth_path(path: np.ndarray) -> np.ndarray:
    if len(path) < VORTEX_MIN_SMOOTH_POINTS:
        return path

    x = np.arange(len(path), dtype=float)
    x_fine = np.linspace(0.0, len(path) - 1.0, max(len(path) * VORTEX_SMOOTHING_SCALE, len(path)))
    smoothing = (
        len(path) + np.sqrt(2.0 * len(path))
        if VORTEX_SPLINE_SMOOTHING is None
        else float(VORTEX_SPLINE_SMOOTHING)
    )
    k = min(3, len(path) - 1)
    splines = [splrep(x, path[:, axis], s=smoothing, k=k) for axis in range(3)]
    return np.array([splev(x_fine, spline) for spline in splines]).T


def smooth_vortex_polydata(poly: pv.PolyData) -> pv.PolyData:
    paths = _polydata_segments_to_paths(poly)
    if not paths:
        return poly

    out = pv.PolyData()
    points: list[np.ndarray] = []
    lines: list[int] = []

    for path in paths:
        smooth_path = _smooth_path(path) if SMOOTH_VORTEX_LINES else path
        if len(smooth_path) < 2:
            continue
        start = len(points)
        points.extend(smooth_path)
        lines.extend([len(smooth_path), *range(start, start + len(smooth_path))])

    if points:
        out.points = np.asarray(points)
        out.lines = np.asarray(lines, dtype=np.int_)
    return out


# =============================================================================
# PyVista visualization
# =============================================================================


def make_image_data(grid_size: int) -> pv.ImageData:
    grid = pv.ImageData()
    grid.dimensions = (grid_size, grid_size, grid_size)
    grid.origin = (0.0, 0.0, 0.0)
    grid.spacing = (1.0, 1.0, 1.0)
    return grid


def add_scalar_field(grid: pv.ImageData, name: str, values: np.ndarray) -> None:
    grid.point_data[name] = np.asarray(values).ravel(order="F")


def add_isosurface_to_plotter(
    plotter: pv.Plotter,
    grid: pv.ImageData,
    scalar_name: str,
    *,
    value: float = 0.0,
    color: str = "#A0A0A0",
    backface_color: str = "#303030",
    opacity: float = ZERO_SURFACE_OPACITY,
    smooth_shading: bool = True,
    show_edges: bool = SHOW_PHI_SURFACE_EDGES,
    edge_color: str = PHI_SURFACE_EDGE_COLOR,
) -> pv.PolyData:
    surface = grid.contour(isosurfaces=[value], scalars=scalar_name)
    backface_params = dict(
        color=backface_color,
        ambient=0.2,
        diffuse=0.8,
        specular=0.1,
        specular_power=10,
        opacity=opacity,
    )
    plotter.add_mesh(
        surface,
        show_scalar_bar=False,
        color=color,
        ambient=0.2,
        diffuse=0.8,
        specular=0.1,
        specular_power=10,
        backface_params=backface_params,
        opacity=opacity,
        smooth_shading=smooth_shading,
        show_edges=show_edges,
        edge_color=edge_color,
        name=f"{scalar_name}_isosurface",
    )
    return surface


def add_line_domain_to_plotter(
    plotter: pv.Plotter,
    mesh: pv.PolyData,
    *,
    color: str,
    opacity: float = LINE_DOMAIN_OPACITY,
    name: str,
    show_edges: bool = SHOW_TUBE_EDGES,
    edge_color: str = TUBE_EDGE_COLOR,
) -> None:
    plotter.add_mesh(
        mesh,
        color=color,
        opacity=opacity,
        smooth_shading=True,
        show_edges=show_edges,
        edge_color=edge_color,
        specular=0.25,
        name=name,
    )


def add_camera_and_top_lights(plotter: pv.Plotter, grid_size: int) -> None:
    if not USE_CUSTOM_LIGHTING:
        return

    plotter.remove_all_lights()

    camera_position = np.asarray(plotter.camera.position, dtype=float)
    camera_focal_point = np.asarray(plotter.camera.focal_point, dtype=float)
    view_direction = camera_focal_point - camera_position
    norm = np.linalg.norm(view_direction)
    if norm == 0.0:
        view_direction = np.array([-1.0, -1.0, -1.0])
    else:
        view_direction /= norm

    headlight = pv.Light(
        position=tuple(camera_position),
        focal_point=tuple(camera_focal_point),
        color="white",
        light_type="scene light",
        intensity=float(HEADLIGHT_INTENSITY),
    )
    plotter.add_light(headlight)

    center = np.array([0.5 * (grid_size - 1)] * 3, dtype=float)
    top_position = center + np.array([0.0, 0.0, 2.4 * grid_size])
    top_focal_point = center + 0.15 * grid_size * view_direction
    top_light = pv.Light(
        position=tuple(top_position),
        focal_point=tuple(top_focal_point),
        color="white",
        light_type="scene light",
        intensity=float(TOP_LIGHT_INTENSITY),
    )
    plotter.add_light(top_light)

    if AMBIENT_LIGHT_INTENSITY > 0:
        ambient = pv.Light(
            color="white",
            light_type="headlight",
            intensity=float(AMBIENT_LIGHT_INTENSITY),
        )
        plotter.add_light(ambient)


def set_camera_from_angles(plotter: pv.Plotter, grid_size: int) -> None:
    center = np.array([0.5 * (grid_size - 1)] * 3, dtype=float)
    azimuth = np.deg2rad(float(CAMERA_AZIMUTH_DEGREES))
    polar = np.deg2rad(float(CAMERA_POLAR_DEGREES))
    direction = np.array(
        [
            np.sin(polar) * np.cos(azimuth),
            np.sin(polar) * np.sin(azimuth),
            np.cos(polar),
        ],
        dtype=float,
    )
    distance = 1.7 * np.sqrt(3.0) * max(1.0, float(grid_size - 1))
    position = center + distance * direction
    view_up = (0.0, 0.0, 1.0)
    if abs(float(np.dot(direction, view_up))) > 0.98:
        view_up = (0.0, 1.0, 0.0)

    plotter.camera.position = tuple(position)
    plotter.camera.focal_point = tuple(center)
    plotter.camera.up = view_up


def add_fixed_box_outline(plotter: pv.Plotter, grid_size: int) -> pv.PolyData:
    l_value = float(grid_size - 1)
    box = pv.Box(bounds=(0.0, l_value, 0.0, l_value, 0.0, l_value)).outline()
    plotter.add_mesh(
        box,
        color=BOUNDING_BOX_COLOR,
        line_width=BOUNDING_BOX_LINE_WIDTH,
        name="fixed_box_outline",
    )
    return box


def render_view(
    grid: pv.ImageData,
    disl_tubes: pv.PolyData,
    grid_size: int,
    surface_opacity: float,
    out_path: Path,
) -> None:
    plotter = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
    plotter.set_background(BACKGROUND_COLOR)
    if ANTIALIASING_MODE is not None:
        plotter.enable_anti_aliasing(ANTIALIASING_MODE)

    add_isosurface_to_plotter(
        plotter,
        grid,
        "psi",
        value=0.0,
        color=SURFACE_COLOR,
        opacity=surface_opacity,
    )
    if disl_tubes.n_points:
        add_line_domain_to_plotter(
            plotter,
            disl_tubes,
            color=DISLOCATION_COLOR,
            opacity=LINE_DOMAIN_OPACITY,
            name="dislocation_lines",
        )

    add_fixed_box_outline(plotter, grid_size)
    plotter.reset_camera()
    set_camera_from_angles(plotter, grid_size)
    plotter.camera.zoom(CAMERA_ZOOM)
    plotter.camera.reset_clipping_range()
    add_camera_and_top_lights(plotter, grid_size)

    plotter.screenshot(str(out_path))
    plotter.close()
    print(f"Saved: {out_path}")


def main() -> None:
    psi1, psi2, _, psi = build_caille_dislocation_fields(
        GRID_SIZE,
        NUM_LAYERS,
        ENVELOPE_PERIOD_RATIO,
        CAILLE_ETA,
        CAILLE_ELL_OVER_D0,
        CAILLE_QC_OVER_K0,
        RANDOM_SEED,
    )

    grid = make_image_data(GRID_SIZE)
    add_scalar_field(grid, "psi", psi)

    print("Tracing 1D dislocation lines via phase winding of Psi = Psi1 + i*Psi2...")
    raw_lines = trace_vortex_segments(psi1, psi2)
    smooth_lines = smooth_vortex_polydata(raw_lines)
    disl_tubes = smooth_lines.tube(radius=VORTEX_TUBE_RADIUS) if smooth_lines.n_points else smooth_lines
    print(
        f"Traced {smooth_lines.n_lines} dislocation curves "
        f"({smooth_lines.n_points} vertices -> {disl_tubes.n_cells} tube cells)"
    )

    # 1. Opaque undulating 16-layer sheets + 1D dislocation lines
    render_view(
        grid,
        disl_tubes,
        GRID_SIZE,
        surface_opacity=ZERO_SURFACE_OPACITY,
        out_path=OUTPUT_DIR / "caille_dislocation_3d_opaque.png",
    )

    # 2. Translucent undulating 16-layer sheets + 1D dislocation lines
    render_view(
        grid,
        disl_tubes,
        GRID_SIZE,
        surface_opacity=TRANSLUCENT_SURFACE_OPACITY,
        out_path=OUTPUT_DIR / "caille_dislocation_3d_translucent.png",
    )


if __name__ == "__main__":
    main()
