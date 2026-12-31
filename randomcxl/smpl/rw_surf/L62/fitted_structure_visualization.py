"""Render fitted L62 lamellar membrane centers and dislocation lines.

The fitted dislocation-envelope field is

    psi(r) = Re[Psi(r) exp(i pi (z / d0 - u(r)))].

For a single-layer Burgers displacement, select the negative-real ray of
Z = Psi exp(2 pi i (z / d0 - u)) instead of the two crossings of psi.

Its zero level gives the membrane-center surfaces.  The phase-winding zero
lines of the complex Gaussian envelope Psi are the dislocations.  The random
fields follow the fitted model: u is sampled from the finite-cutoff Caille
spectrum using the fitted eta and ell, while xi and a_Psi set the transverse
and longitudinal envelope correlation lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys
from typing import BinaryIO

import numpy as np
import pyvista as pv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import rw_line_network as line_style


SURFACE_COLOR = "#A0A0A0"
SURFACE_BACK_COLOR = "#303030"
DISLOCATION_COLOR = "#CE375C"
HEADLIGHT_INTENSITY = 0.55
TOP_LIGHT_INTENSITY = 0.75
AMBIENT_LIGHT_INTENSITY = 0.18
CAMERA_AZIMUTH_DEGREES = 34.0
CAMERA_POLAR_DEGREES = 62.0
CAMERA_ZOOM = 0.88
QC_FIXED = 8.0


@dataclass(frozen=True)
class StructureRenderDiagnostics:
    output_path: Path | None
    membrane_points: int
    membrane_cells: int
    dislocation_points: int
    dislocation_lines: int
    xi_grid: float
    xi_z_grid: float
    u_rms_d0: float
    u_peak_to_peak_d0: float
    expected_dislocations_per_xy_face: float


def _wavevector_mesh_rfft(
    shape: tuple[int, int, int],
    box_lengths: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz = shape
    lx, ly, lz = box_lengths
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=lx / nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=ly / ny)
    kz = 2.0 * np.pi * np.fft.rfftfreq(nz, d=lz / nz)
    return kx[:, None, None], ky[None, :, None], kz[None, None, :]


def _filtered_real_field(
    rng: np.random.Generator,
    amplitude_filter: np.ndarray,
) -> np.ndarray:
    shape = (amplitude_filter.shape[0], amplitude_filter.shape[1], 2 * (amplitude_filter.shape[2] - 1))
    white = rng.standard_normal(shape)
    field = np.fft.irfftn(np.fft.rfftn(white) * amplitude_filter, s=shape, axes=(0, 1, 2))
    field -= np.mean(field)
    return field


def sample_caille_displacement_field(
    shape: tuple[int, int, int],
    box_lengths_d0: tuple[float, float, float],
    *,
    eta: float,
    ell: float,
    qc: float = QC_FIXED,
    q_par_c: float | None = None,
    p_par: int = 4,
    random_seed: int,
) -> np.ndarray:
    """Sample u/d0 with the fitted isotropic or smooth Brillouin-zone cutoff."""
    eta_f = float(eta)
    ell_f = float(ell)
    qc_f = float(qc)
    if eta_f <= 0.0:
        return np.zeros(shape, dtype=float)
    if ell_f <= 0.0 or qc_f <= 0.0:
        raise ValueError("ell and qc must be positive.")

    kx, ky, kz = _wavevector_mesh_rfft(shape, box_lengths_d0)
    qp2 = kx**2 + ky**2
    if q_par_c is None:
        q2 = qp2 + kz**2
        denominator = kz**2 + (ell_f * qp2) ** 2
        spectrum = (
            (2.0 * eta_f * ell_f / np.pi)
            * np.exp(-0.5 * q2 / qc_f**2)
            / np.maximum(denominator, np.finfo(float).tiny)
        )
    else:
        from test_caille_lamellar import CailleDisplacementModel

        model = CailleDisplacementModel.from_smooth_bz(
            eta=eta_f, ell=ell_f, q_perp_c=qc_f, q_par_c=q_par_c, p_par=p_par
        )
        spectrum = model.eval_Su(np.sqrt(qp2), kz)
    spectrum[0, 0, 0] = 0.0

    rng = np.random.default_rng(random_seed)
    white = rng.standard_normal(shape)
    n_total = float(np.prod(shape))
    volume = float(np.prod(box_lengths_d0))
    u_hat = np.fft.rfftn(white) * np.sqrt((n_total / volume) * spectrum)
    u = np.fft.irfftn(u_hat, s=shape, axes=(0, 1, 2))
    u -= np.mean(u)
    return u


def sample_complex_envelope(
    shape: tuple[int, int, int],
    box_lengths: tuple[float, float, float],
    *,
    xi: float,
    a_psi: float,
    random_seed: int,
) -> np.ndarray:
    """Sample Psi with covariance exp[-(rho^2 + (z/aPsi)^2)/(2 xi^2)]."""

    kx, ky, kz = _wavevector_mesh_rfft(shape, box_lengths)
    exponent = xi**2 * (kx**2 + ky**2) + (a_psi * xi) ** 2 * kz**2
    amplitude_filter = np.exp(-0.25 * exponent)
    amplitude_filter[0, 0, 0] = 0.0
    rng = np.random.default_rng(random_seed)
    psi_1 = _filtered_real_field(rng, amplitude_filter)
    psi_2 = _filtered_real_field(rng, amplitude_filter)
    psi_1 /= max(float(np.std(psi_1)), np.finfo(float).eps)
    psi_2 /= max(float(np.std(psi_2)), np.finfo(float).eps)
    return psi_1 + 1j * psi_2


def build_fitted_structure_fields(
    fit: dict[str, float],
    *,
    shape: tuple[int, int, int] = (160, 160, 160),
    box_lengths: tuple[float, float, float] = (16.0, 16.0, 16.0),
    num_layers: int = 16,
    random_seed: int = 42,
    qc: float = QC_FIXED,
    q_par_c: float | None = None,
    p_par: int = 4,
    defect_free: bool = False,
    burgers_layers: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Return the real nodal field (p=2) or complex phase field (p=1) and diagnostics."""
    if burgers_layers not in (1, 2):
        raise ValueError("burgers_layers must be 1 or 2.")

    d0 = float(box_lengths[2]) / float(num_layers)
    box_lengths_d0 = tuple(float(length) / d0 for length in box_lengths)
    displacement = sample_caille_displacement_field(
        shape,
        box_lengths_d0,
        eta=float(fit["eta"]),
        ell=float(fit["ell"]),
        qc=qc,
        q_par_c=q_par_c,
        p_par=p_par,
        random_seed=random_seed + 10_000,
    )

    if defect_free:
        envelope = np.ones(shape, dtype=complex)
    else:
        envelope = sample_complex_envelope(
            shape,
            box_lengths,
            xi=float(fit["xi"]),
            a_psi=float(fit["a_psi"]),
            random_seed=random_seed,
        )
    dz = box_lengths[2] / shape[2]
    z = (dz * np.arange(shape[2]))[None, None, :]
    carrier = np.exp((2j * np.pi / burgers_layers) * (z / d0 - displacement))
    membrane_field = envelope * carrier
    if burgers_layers == 2:
        membrane_field = membrane_field.real
    points_per_layer = float(shape[2]) / float(num_layers)
    xi_grid = np.inf if defect_free else float(fit["xi"]) * points_per_layer
    xi_z_grid = np.inf if defect_free else float(fit["a_psi"]) * xi_grid
    expected = (float(shape[0]) * float(shape[1])) / (2.0 * np.pi * xi_grid**2)
    return membrane_field, envelope, displacement, xi_grid, xi_z_grid, expected


def _image_grid(
    values: np.ndarray,
    box_lengths: tuple[float, float, float],
    scalar_name: str,
    *,
    num_layers: int = 16,
) -> pv.ImageData:
    shape = tuple(int(n) for n in values.shape)
    spacing = tuple(length / n for n, length in zip(shape, box_lengths))
    origin = (0.0, 0.0, 0.0)
    # Include the last cell on each axis. The carrier flips sign for an odd layer count.
    values = np.pad(values, (0, 1), mode="wrap")
    if num_layers % 2:
        values[:, :, -1] *= -1
    grid = pv.ImageData(dimensions=values.shape, spacing=spacing, origin=origin)
    grid.point_data[scalar_name] = np.asarray(values, dtype=np.float32).ravel(order="F")
    return grid


def _membrane_mesh(field, box_lengths, num_layers):
    """Select one membrane per d0 without introducing phase-wrap surfaces."""
    if not np.iscomplexobj(field):
        grid = _image_grid(field, box_lengths, "membrane_center_field", num_layers=num_layers)
        return grid.contour(isosurfaces=[0.0], scalars="membrane_center_field")
    # Z is periodic even for an odd number of repeats. Interpolate Re Z on
    # the Im Z = 0 mesh before cutting, so sheets can end at the envelope core.
    grid = _image_grid(field.imag, box_lengths, "imag_Z", num_layers=2 * num_layers)
    real = np.pad(field.real, (0, 1), mode="wrap")
    grid.point_data["real_Z"] = real.astype(np.float32).ravel(order="F")
    both = grid.contour(isosurfaces=[0.0], scalars="imag_Z")
    return both.clip_scalar(scalars="real_Z", value=0.0, invert=True)


def _dislocation_polydata(
    envelope: np.ndarray,
    box_lengths: tuple[float, float, float],
) -> pv.PolyData:
    """Trace on the periodic grid and keep each curve unwrapped until after tubing."""
    periods = np.asarray(envelope.shape)
    padded = np.pad(envelope, (0, 1), mode="wrap")
    segments = line_style.trace_vortex_segments(padded.real, padded.imag)
    if not segments.n_lines:
        return segments
    # Identify identical face crossings on opposite sides before walking the graph.
    segments.points = segments.points % periods
    lines = pv.PolyData()
    points, cells, closed = [], [], []
    for path in line_style._polydata_segments_to_paths(segments):
        loop = np.array_equal(path[0], path[-1])
        path = np.unwrap(path, axis=0, period=periods)
        if line_style.SMOOTH_VORTEX_LINES:
            path = line_style._smooth_path(path, closed=loop)
        start = len(points)
        points.extend(path)
        cells.extend([len(path), *range(start, len(points))])
        closed.append(loop)
    lines.points = np.asarray(points) * (np.asarray(box_lengths) / periods)
    lines.lines = np.asarray(cells, dtype=np.int_)
    lines.cell_data["closed"] = np.asarray(closed, dtype=np.uint8)
    return lines


def _loop_tube(path: np.ndarray, radius: float, sides: int = 16) -> pv.PolyData:
    """Sweep a circular section with matching position and orientation at the seam."""
    steps = np.diff(path, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    directions = steps / lengths[:, None]
    tangent = directions + np.roll(directions, 1, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.vstack([tangent, tangent[0]])

    # Parallel transport around the loop, then remove the accumulated rotation
    # gradually along its arc length so the final ring aligns with the first.
    normal = np.empty_like(tangent)
    normal[0] = np.cross(tangent[0], np.eye(3)[np.argmin(abs(tangent[0]))])
    normal[0] /= np.linalg.norm(normal[0])
    for i, bisector in enumerate(tangent[1:] + tangent[:-1]):
        b = bisector / np.linalg.norm(bisector)
        normal[i + 1] = normal[i] - 2 * np.dot(normal[i], b) * b
    binormal = np.cross(tangent, normal)
    correction = np.arctan2(normal[0] @ binormal[-1], normal[0] @ normal[-1])
    arc = np.r_[0, lengths.cumsum()]
    angle = correction * (arc / arc[-1])[:, None] + 2 * np.pi * np.arange(sides) / sides
    radial = (np.cos(angle)[..., None] * normal[:, None]
              + np.sin(angle)[..., None] * binormal[:, None])
    radial[-1] = radial[0]
    rings = path[:, None] + radius * radial
    ids = np.arange(len(path) * sides).reshape(-1, sides)
    if np.array_equal(path[0], path[-1]):
        # Share the first ring's vertices. Winding loops meet in translated copies.
        rings = rings[:-1]
        ids[-1] = ids[0]
    nxt = np.roll(ids, -1, axis=1)
    faces = np.stack((ids[:-1], nxt[:-1], nxt[1:], ids[1:]), axis=-1)
    return pv.PolyData.from_regular_faces(rings.reshape(-1, 3), faces.reshape(-1, 4))


def _clip_to_box(mesh: pv.PolyData, box: np.ndarray) -> pv.PolyData:
    """Clip a surface to [0, box] without closing its cut edges."""
    for dim, axis in enumerate(np.eye(3)):
        if not mesh.n_points:
            break
        if mesh.points[:, dim].min() < 0:
            mesh = mesh.clip(normal=axis, origin=(0, 0, 0), invert=False)
        if mesh.n_points and mesh.points[:, dim].max() > box[dim]:
            mesh = mesh.clip(normal=axis, origin=box)
    return mesh


def _dislocation_tubes(
    lines: pv.PolyData, box_lengths: tuple[float, float, float], radius: float
) -> pv.PolyData:
    """Clip translated tube surfaces into one cell without drawing chords across it."""
    if not lines.n_lines:
        return pv.PolyData()
    box = np.asarray(box_lengths, dtype=float)
    pieces = []
    for i, loop in enumerate(lines.cell_data["closed"]):
        path = lines.get_cell(i).points
        if loop:
            tube = _loop_tube(path, radius)
        else:
            tube = pv.lines_from_points(path).strip().tube(radius=radius, n_sides=16)
        first = np.floor(tube.points.min(axis=0) / box).astype(int)
        last = np.floor(tube.points.max(axis=0) / box).astype(int)
        for shift in product(*(range(a, b + 1) for a, b in zip(first, last))):
            piece = tube.translate(-box * shift)
            piece = _clip_to_box(piece, box)
            if piece.n_cells:
                pieces.append(piece)
    # Translating a ring by one period can leave roundoff-sized gaps at the seam.
    return pv.merge(pieces, merge_points=False).clean(tolerance=1e-9 * box.min(), absolute=True)


def _set_camera_and_lights(
    plotter: pv.Plotter,
    box_lengths: tuple[float, float, float],
    *,
    side_view: bool = False,
) -> None:
    actual_lengths = np.asarray(box_lengths, dtype=float)
    center = 0.5 * actual_lengths
    azimuth = np.deg2rad(CAMERA_AZIMUTH_DEGREES)
    polar = np.deg2rad(CAMERA_POLAR_DEGREES)
    direction = np.array(
        [
            np.sin(polar) * np.cos(azimuth),
            np.sin(polar) * np.sin(azimuth),
            np.cos(polar),
        ]
    )
    if side_view:
        direction = np.array([0.0, -1.0, 0.0])  # Project onto x-z with z up.
    max_length = float(max(box_lengths))
    distance = 1.7 * np.sqrt(3.0) * max_length
    position = center + distance * direction
    plotter.camera.position = tuple(position)
    plotter.camera.focal_point = tuple(center)
    plotter.camera.up = (0.0, 0.0, 1.0)
    if side_view:
        plotter.camera.parallel_projection = True
        width, height = plotter.window_size
        plotter.camera.parallel_scale = 0.63 * max(box_lengths[2], box_lengths[0] * height / width)
    else:
        plotter.camera.view_angle = 30.0
        plotter.camera.zoom(CAMERA_ZOOM)
    plotter.camera.reset_clipping_range()

    plotter.remove_all_lights()
    plotter.add_light(
        pv.Light(
            position=tuple(position),
            focal_point=tuple(center),
            color="white",
            light_type="scene light",
            intensity=HEADLIGHT_INTENSITY,
        )
    )
    plotter.add_light(
        pv.Light(
            position=tuple(center + np.array([0.0, 0.0, 2.4 * max_length])),
            focal_point=tuple(center + 0.15 * max_length * (-direction)),
            color="white",
            light_type="scene light",
            intensity=TOP_LIGHT_INTENSITY,
        )
    )
    plotter.add_light(
        pv.Light(
            color="white",
            light_type="headlight",
            intensity=AMBIENT_LIGHT_INTENSITY,
        )
    )


def render_fitted_structure(
    fit: dict[str, float],
    output_path: str | Path | BinaryIO,
    *,
    shape: tuple[int, int, int] = (160, 160, 160),
    box_lengths: tuple[float, float, float] = (16.0, 16.0, 16.0),
    num_layers: int = 16,
    random_seed: int = 42,
    window_size: tuple[int, int] = (1300, 1300),
    surface_opacity: float = 0.25,
    view_layers: float | None = None,
    defect_free: bool = False,
    side_view: bool = False,
    burgers_layers: int = 2,
    qc: float = QC_FIXED,
    q_par_c: float | None = None,
    p_par: int = 4,
) -> StructureRenderDiagnostics:
    """Render the full realization or its central view_layers repeat spacings.

    Fractional view_layers allow matching a physical length across samples.
    The zoom preserves the box aspect ratio. Diagnostics refer to the full field.
    The side view is orthographic. The defect-free option fixes Psi = 1.
    """
    if view_layers is not None and not 0 < view_layers <= num_layers:
        raise ValueError("view_layers must be positive and no greater than num_layers.")

    opacity = float(surface_opacity)
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("surface_opacity must lie between 0 and 1.")

    output = Path(output_path) if isinstance(output_path, (str, Path)) else None
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
    membrane_field, envelope, displacement, xi_grid, xi_z_grid, expected = build_fitted_structure_fields(
        fit,
        shape=shape,
        box_lengths=box_lengths,
        num_layers=num_layers,
        random_seed=random_seed,
        defect_free=defect_free,
        burgers_layers=burgers_layers,
        qc=qc,
        q_par_c=q_par_c,
        p_par=p_par,
    )
    membrane = _membrane_mesh(membrane_field, box_lengths, num_layers)
    dislocations = pv.PolyData() if defect_free else _dislocation_polydata(envelope, box_lengths)

    # Trace and smooth the full periodic network before cutting the viewing box.
    d0 = float(box_lengths[2]) / float(num_layers)
    tubes = _dislocation_tubes(dislocations, box_lengths, radius=0.075 * d0)
    view_lengths = box_lengths
    visible_membrane = membrane
    if view_layers is not None and view_layers < num_layers:
        box = np.asarray(box_lengths, dtype=float)
        view = box * (view_layers / num_layers)
        offset = (box - view) / 2
        view_lengths = tuple(view)
        visible_membrane = _clip_to_box(membrane.translate(-offset), view)
        if tubes.n_points:
            tubes = _clip_to_box(tubes.translate(-offset), view)

    bounds = tuple(coordinate for length in view_lengths for coordinate in (0.0, length))
    outline = pv.Box(bounds=bounds).outline()

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    plotter.enable_anti_aliasing("fxaa")
    backface_params = {
        "color": SURFACE_BACK_COLOR,
        "ambient": 0.2,
        "diffuse": 0.8,
        "specular": 0.1,
        "specular_power": 10.0,
        "opacity": opacity,
    }
    plotter.add_mesh(
        visible_membrane,
        color=SURFACE_COLOR,
        opacity=opacity,
        ambient=0.2,
        diffuse=0.8,
        specular=0.1,
        specular_power=10.0,
        backface_params=backface_params,
        smooth_shading=True,
        show_edges=False,
        name="membrane_centers",
    )
    if tubes.n_points:
        plotter.add_mesh(
            tubes,
            color=DISLOCATION_COLOR,
            opacity=0.98,
            smooth_shading=True,
            show_edges=False,
            specular=0.25,
            name="dislocations",
        )
    plotter.add_mesh(outline, color="black", line_width=1.2, name="box_outline")
    plotter.reset_camera()
    _set_camera_and_lights(plotter, view_lengths, side_view=side_view)
    plotter.render()
    target = str(output) if output is not None else output_path
    plotter.screenshot(target, transparent_background=False)
    plotter.close()

    return StructureRenderDiagnostics(
        output_path=output,
        membrane_points=int(membrane.n_points),
        membrane_cells=int(membrane.n_cells),
        dislocation_points=int(dislocations.n_points),
        dislocation_lines=int(dislocations.n_lines),
        xi_grid=xi_grid,
        xi_z_grid=xi_z_grid,
        u_rms_d0=float(np.std(displacement)),
        u_peak_to_peak_d0=float(np.ptp(displacement)),
        expected_dislocations_per_xy_face=expected,
    )
