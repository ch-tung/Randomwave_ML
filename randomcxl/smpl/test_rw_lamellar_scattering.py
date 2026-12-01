from __future__ import annotations

import numpy as np

from smpl.rw_surf import rw_surf_scattering_tools as scattering

# Both solver families now share one public namespace.  The aliases retain the
# physical meaning used by the individual tests below.
lamellar = scattering
isotropic = scattering


def test_angular_quadrature_is_normalized_and_inversion_symmetric() -> None:
    quadrature = lamellar.make_angular_quadrature(3.0, n_u=10, n_phi=20)
    assert np.isclose(np.sum(quadrature.weights), 1.0)
    assert np.allclose(
        np.average(quadrature.directions, axis=0, weights=quadrature.weights),
        0.0,
        atol=1.0e-14,
    )


def test_positive_gamma_aligns_wavevectors_with_lamellar_normal() -> None:
    isotropic = lamellar.make_angular_quadrature(0.0, n_u=48, n_phi=8)
    aligned = lamellar.make_angular_quadrature(16.0, n_u=48, n_phi=8)
    isotropic_u2 = np.average(
        isotropic.directions[:, 2] ** 2, weights=isotropic.weights
    )
    aligned_u2 = np.average(aligned.directions[:, 2] ** 2, weights=aligned.weights)
    assert np.isclose(isotropic_u2, 1.0 / 3.0)
    assert aligned_u2 > isotropic_u2


def test_powder_quadrature_uses_distinct_positive_directions() -> None:
    mu, weights = lamellar.make_powder_mu_quadrature(32)
    assert np.all((0.0 < mu) & (mu < 1.0))
    assert np.isclose(np.sum(weights), 1.0)
    assert mu[0] < 2.0e-3


def test_gamma_zero_covariance_matches_isotropic_radial_formulation() -> None:
    spectrum = lamellar.make_radial_spectrum(
        16, "gaussian_radial", k0=1.0, sigma_k=0.17
    )
    vectors = np.array([[0.2, 0.0, 0.1], [1.3, 0.4, 0.7], [5.0, 0.0, 2.0]])
    errors = lamellar.validate_isotropic_covariance(
        vectors, spectrum, n_u=12, n_phi=24
    )
    assert max(errors.values()) < 1.0e-11


def test_isotropic_gamma_covariance_is_rotation_invariant_at_long_range() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 32)
    vectors = np.array([[80.0, 0.0, 0.0], [0.0, 0.0, 80.0]])
    result = lamellar.evaluate_covariance(
        vectors, spectrum, gamma=0.0, n_u=8, n_phi=8
    )
    assert np.isclose(result.g[0], result.g[1], rtol=1.0e-13, atol=1.0e-15)
    assert np.allclose(
        np.sort(np.linalg.eigvalsh(result.hessian[0])),
        np.sort(np.linalg.eigvalsh(result.hessian[1])),
        rtol=1.0e-12,
        atol=1.0e-15,
    )


def test_isotropic_gamma_fourth_derivatives_avoid_angular_aliasing() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.1, 96)
    quadrature_spectrum = lamellar.RadialSpectrum(
        spectrum.k, spectrum.weights, "gamma quadrature reference"
    )
    vectors = np.array([[0.3, 0.2, 0.1], [1.0, 0.5, 0.25], [4.0, 2.0, 1.0]])
    analytical = lamellar.evaluate_covariance(
        vectors, spectrum, gamma=0.0, n_u=8, n_phi=8, derivative_order=4
    )
    reference = lamellar.evaluate_covariance(
        vectors,
        quadrature_spectrum,
        gamma=0.0,
        n_u=96,
        n_phi=48,
        derivative_order=4,
    )
    for field in (
        "g",
        "gradient",
        "hessian",
        "third_derivative",
        "fourth_derivative",
        "hessian_covariance",
    ):
        assert np.allclose(
            getattr(analytical, field), getattr(reference, field), atol=2.0e-11
        )
    long_vectors = np.array([[20.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    long_fourth = lamellar.evaluate_covariance(
        long_vectors, spectrum, gamma=0.0, n_u=8, n_phi=8, derivative_order=4
    )
    long_second = lamellar.evaluate_covariance(
        long_vectors, spectrum, gamma=0.0, n_u=8, n_phi=8, derivative_order=2
    )
    assert np.allclose(long_fourth.g, long_second.g, atol=1.0e-14)
    assert np.allclose(long_fourth.hessian, long_second.hessian, atol=1.0e-13)


def test_zero_gamma_surface_correlation_matches_existing_tool() -> None:
    r = np.linspace(0.05, 6.0, 36)
    spectrum = lamellar.make_radial_spectrum(1, "single_shell", k0=1.0)
    result = lamellar.compute_surface_correlation(
        r,
        spectrum,
        gamma=0.0,
        n_u=8,
        n_phi=16,
        n_mu=6,
        n_samp=2**10,
        random_seed=19,
        progress=False,
    )
    _, reference = isotropic.compute_CS(
        r, k0=1.0, n_samp=2**10, random_seed=19, progress=False
    )
    assert np.isclose(result.rho0, isotropic.rho0_from_k_radii(np.array([1.0])))
    assert lamellar.relative_l2_error(result.C_powder, reference) < 3.0e-3


def test_explicit_background_is_removed_before_transform() -> None:
    r = np.linspace(0.01, 10.0, 200)
    q = np.array([0.0, 0.5, 2.0])
    background = 0.137
    result = lamellar.compute_powder_intensity(
        r,
        np.full_like(r, background),
        q,
        np.sqrt(background),
        r_taper_start=8.0,
        background=background,
    )
    assert np.allclose(result.C_coherent, 0.0)
    assert np.allclose(result.I, 0.0)


def test_residual_tail_offset_is_removed_before_transform() -> None:
    r = np.linspace(0.01, 100.0, 1000)
    q = np.array([0.1, 1.0, 10.0])
    background = 0.137
    residual = 2.0e-6
    result = lamellar.compute_powder_intensity(
        r,
        np.full_like(r, background + residual),
        q,
        np.sqrt(background),
        r_taper_start=80.0,
        background=background,
    )
    assert np.isclose(result.tail_offset, residual)
    assert np.allclose(result.C_coherent, 0.0, atol=1.0e-15)
    assert np.allclose(result.I, 0.0, atol=1.0e-10)


def test_gradient_hessian_conditioning_preserves_gradient_block() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 20)
    covariance = lamellar.evaluate_covariance(
        np.array([[0.7, 0.2, 0.4]]),
        spectrum,
        gamma=5.0,
        n_u=10,
        n_phi=16,
        derivative_order=4,
    )
    sigma18 = lamellar.conditional_gradient_hessian_covariance(
        covariance.g[0],
        covariance.gradient[0],
        covariance.hessian[0],
        covariance.third_derivative[0],
        covariance.fourth_derivative[0],
        covariance.gradient_covariance,
        covariance.hessian_covariance,
    )
    sigma6 = lamellar.conditional_gradient_covariance(
        covariance.g[0],
        covariance.gradient[0],
        covariance.hessian[0],
        covariance.gradient_covariance,
    )
    gradient_indices = np.r_[0:3, 9:12]
    assert np.allclose(sigma18[np.ix_(gradient_indices, gradient_indices)], sigma6)


def test_finite_thickness_factor_has_stable_flat_and_zero_limits() -> None:
    normals = np.array([[0.0, 0.0, 1.0]])
    q_vectors = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    flat = lamellar.finite_thickness_factor(
        q_vectors,
        normals,
        np.zeros(1),
        np.zeros(1),
        0.3,
    )[0]
    assert np.allclose(flat, [1.0, np.sinc(0.3 / np.pi)])
    zero = lamellar.finite_thickness_factor(
        q_vectors,
        normals,
        np.array([2.0]),
        np.array([-3.0]),
        0.0,
    )
    assert np.allclose(zero, 1.0)
    assert np.allclose(
        lamellar.planar_slab_form_factor(np.array([0.0, 2.0]), 0.3),
        np.abs(flat) ** 2,
    )


def test_powder_thickness_kernel_matches_direct_direction_average() -> None:
    q = np.array([1.7])
    separation = np.array([0.8, 0.2, 0.5])
    normal0 = np.array([[0.2, 0.3, 0.9327379]])
    normal1 = np.array([[-0.4, 0.1, 0.911043]])
    normal0 /= np.linalg.norm(normal0, axis=1)[:, None]
    normal1 /= np.linalg.norm(normal1, axis=1)[:, None]
    mean0, mean1 = np.array([0.3]), np.array([-0.2])
    gaussian0, gaussian1 = np.array([-0.1]), np.array([0.15])
    physical_thickness = 0.4
    reduced = lamellar.powder_thickness_kernel(
        q,
        separation,
        normal0,
        mean0,
        gaussian0,
        normal1,
        mean1,
        gaussian1,
        physical_thickness,
        n_s=8,
    )[0, 0]
    angular = lamellar.make_angular_quadrature(0.0, n_u=24, n_phi=48)
    q_vectors = q[0] * angular.directions
    factor0 = lamellar.finite_thickness_factor(
        q_vectors, normal0, mean0, gaussian0, physical_thickness
    )[0]
    factor1 = lamellar.finite_thickness_factor(
        q_vectors, normal1, mean1, gaussian1, physical_thickness
    )[0]
    direct = np.real(
        np.dot(
            angular.weights,
            np.exp(1j * (q_vectors @ separation)) * factor0 * np.conjugate(factor1),
        )
    )
    assert np.isclose(reduced, direct, rtol=1.0e-11, atol=1.0e-12)


def test_isotropic_volume_fraction_matches_curvature_expression() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 24)
    sampled = lamellar.mean_interphase_statistics(
        spectrum,
        0.1,
        gamma=0.0,
        n_u=12,
        n_phi=20,
        n_samp=2**13,
        random_seed=31,
    )
    analytical = lamellar.isotropic_interphase_volume_fraction(spectrum, 0.1)
    assert np.isclose(sampled.volume_fraction, analytical, rtol=2.0e-3)
    assert sampled.curvature_diagnostics.invalid_tube_fraction < 0.01


def test_directional_decorrelation_screen_skips_only_fast_aligned_tails() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.15, 24)
    radial = lamellar.make_r_grid(
        0.05, 35.0, 36, mode="mixed", r_split=3.0, n_small=10
    )
    common = dict(
        thickness=0.15,
        gamma=64.0,
        n_u=20,
        n_phi=12,
        n_mu=4,
        n_thickness_quadrature=3,
        n_samp=64,
        random_seed=7,
        r_taper_start=20.0,
        angular_refinement=[(35.0, 20, 12)],
        decorrelation_cutoff=35.0,
        progress=False,
    )
    q = np.array([0.3, 2.0])
    full = lamellar.compute_thickness_scattering(radial, q, spectrum, **common)
    screened = lamellar.compute_thickness_scattering(
        radial,
        q,
        spectrum,
        directional_decorrelation_tolerance=0.05,
        directional_taper_factor=5.0,
        **common,
    )
    assert screened.directional_active_fraction < 0.95
    assert screened.directional_cutoff_r.shape == (4,)
    assert screened.directional_cutoff_r[0] > screened.directional_cutoff_r[-1]
    full_delta = full.I - full.zero_control_I
    screened_delta = screened.I - screened.zero_control_I
    assert lamellar.relative_l2_error(screened_delta, full_delta) < 3.0e-2


def test_gradient_importance_mixture_preserves_gaussian_moments() -> None:
    normal_samples, components = lamellar._importance_normal_blocks(
        2**12,
        use_qmc=True,
        random_seed=17,
    )
    samples, weights, effective_size, maximum_weight, _ = (
        lamellar._gradient_importance_samples(
            np.eye(18),
            normal_samples,
            components,
            importance_scale=0.35,
            jitter_scale=1.0e-12,
        )
    )
    gradients = samples[:, lamellar._PAIR_GRADIENT_INDICES]
    weighted_variances = np.mean(weights[:, None] * gradients**2, axis=0)
    assert np.isclose(np.mean(weights), 1.0, rtol=5.0e-3)
    assert np.allclose(weighted_variances, 1.0, rtol=2.0e-2)
    assert effective_size > 0.25 * weights.size
    assert maximum_weight <= 4.0 * (1.0 + 1.0e-12)


def test_gradient_importance_small_thickness_reaches_original_limit() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 16)
    r = np.linspace(0.05, 3.0, 12)
    q = np.array([0.5, 2.0])
    common = dict(
        gamma=0.0,
        n_u=8,
        n_phi=12,
        n_mu=4,
        n_samp=2**9,
        random_seed=29,
        r_taper_start=2.4,
        progress=False,
    )
    zero = lamellar.compute_thickness_scattering(r, q, spectrum, 0.0, **common)
    thin = lamellar.compute_thickness_scattering(
        r,
        q,
        spectrum,
        1.0e-6,
        n_thickness_quadrature=4,
        thickness_sampling="gradient_importance",
        importance_scale=0.35,
        **common,
    )
    assert thin.sampling_method == "gradient_importance"
    assert thin.importance_effective_sample_size > 0.0
    assert thin.zero_control_C_powder is not None
    assert thin.zero_control_I is not None
    assert np.isfinite(thin.zero_control_background)
    assert np.allclose(thin.zero_control_C_powder, zero.C_powder)
    assert np.allclose(thin.zero_control_I, zero.I)
    assert np.isclose(thin.zero_control_background, zero.background_zero)
    assert np.allclose(thin.C_powder, zero.C_powder, rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(thin.I, zero.I, rtol=1.0e-8, atol=1.0e-10)


def test_small_thickness_scattering_reaches_original_limit() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 16)
    r = np.linspace(0.05, 3.0, 12)
    q = np.array([0.5, 2.0])
    common = dict(
        gamma=0.0,
        n_u=8,
        n_phi=12,
        n_mu=4,
        n_samp=2**9,
        random_seed=23,
        r_taper_start=2.4,
        progress=False,
    )
    zero = lamellar.compute_thickness_scattering(r, q, spectrum, 0.0, **common)
    thin = lamellar.compute_thickness_scattering(
        r,
        q,
        spectrum,
        1.0e-6,
        n_thickness_quadrature=4,
        **common,
    )
    assert np.allclose(thin.C_powder, zero.C_powder, rtol=1.0e-8, atol=1.0e-10)
    assert np.allclose(thin.I, zero.I, rtol=1.0e-8, atol=1.0e-10)


def test_shared_thickness_series_matches_direct_reference() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 16)
    r = np.linspace(0.05, 4.0, 14)
    q = np.array([0.2, 1.5, 4.0])
    common = dict(
        gamma=0.0,
        n_u=8,
        n_phi=8,
        n_mu=4,
        n_thickness_quadrature=3,
        n_samp=2**8,
        random_seed=37,
        r_taper_start=3.0,
        progress=False,
        directional_decorrelation_tolerance=None,
    )
    direct = lamellar.compute_thickness_scattering(
        r, q, spectrum, thickness=0.12, **common
    )
    zero, shared = lamellar.compute_thickness_scattering_series(
        r,
        q,
        spectrum,
        [0.0, 0.12],
        min_n_samp=2**8,
        adaptive_sampling=False,
        phase_adaptive_quadrature=False,
        **common,
    )
    assert np.allclose(shared.C_powder, direct.C_powder)
    assert np.allclose(shared.I, direct.I)
    assert np.allclose(zero.I, shared.zero_control_I)
    assert shared.sample_count_min == 2**8
    assert shared.valid_q.shape == q.shape


def test_thickness_legendre_kernel_l0_is_powder_kernel() -> None:
    q = np.array([0.3, 1.7])
    separation = np.array([0.8, 0.2, 0.5])
    normal0 = np.array([[0.2, 0.3, 0.9327379]])
    normal1 = np.array([[-0.4, 0.1, 0.911043]])
    normal0 /= np.linalg.norm(normal0, axis=1)[:, None]
    normal1 /= np.linalg.norm(normal1, axis=1)[:, None]
    mean0, mean1 = np.array([0.3]), np.array([-0.2])
    gaussian0, gaussian1 = np.array([-0.1]), np.array([0.15])
    powder = lamellar.powder_thickness_kernel(
        q,
        separation,
        normal0,
        mean0,
        gaussian0,
        normal1,
        mean1,
        gaussian1,
        0.4,
        n_s=6,
    )
    modes = lamellar.thickness_legendre_kernel(
        q,
        separation,
        normal0,
        mean0,
        gaussian0,
        normal1,
        mean1,
        gaussian1,
        0.4,
        [0, 2, 4],
        n_s=6,
    )
    assert np.allclose(modes[:, 0, :], powder)


def test_single_domain_l0_reproduces_existing_powder_transform() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 12)
    r = np.linspace(0.05, 6.0, 36)
    q = np.array([0.3, 1.0, 2.0])
    surface = lamellar.compute_surface_correlation(
        r,
        spectrum,
        gamma=5.0,
        n_u=10,
        n_phi=12,
        n_mu=6,
        n_samp=2**7,
        random_seed=13,
        progress=False,
    )
    modes = lamellar.legendre_intensity_from_surface_correlation(
        surface, q, l_max=6, r_taper_start=4.5
    )
    powder = lamellar.intensity_from_correlation(
        surface, q, r_taper_start=4.5
    )
    assert np.allclose(modes.coefficients[0], powder.I)


def test_domain_alignment_and_detector_ring_identities() -> None:
    q = np.linspace(0.2, 2.0, 5)
    ell = np.array([0, 2, 4, 6])
    coefficients = np.vstack(
        (np.ones_like(q), 0.3 * q, -0.04 * q**2, 0.01 * q)
    )
    result = lamellar.LegendreIntensityResult(
        np.linspace(0.1, 1.0, 4),
        q,
        ell,
        coefficients,
        coefficients.copy(),
        np.ones(4),
        np.zeros((ell.size, q.size)),
        64.0,
        0.0,
        0.0,
        0,
        0,
        0,
        0.0,
    )
    assert np.allclose(lamellar.domain_orientation_moments(0.0, ell), [1, 0, 0, 0])
    assert np.allclose(lamellar.detector_ring_average(result, 0.0), coefficients[0])
    phi = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    analytical = lamellar.detector_ring_average(result, 5.0)
    numerical = np.mean(
        lamellar.domain_averaged_detector_intensity(
            result, q[:, None], phi[None, :], 5.0
        ),
        axis=1,
    )
    assert np.allclose(analytical, numerical, atol=2.0e-12)
    aligned = lamellar.domain_averaged_detector_intensity(
        result, q[:, None], phi[None, :], np.inf
    )
    single = lamellar.single_domain_intensity(
        result, q[:, None], np.cos(phi)[None, :]
    )
    assert np.allclose(aligned, single)


def test_anisotropic_finite_thickness_modes_are_available() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 10)
    result = lamellar.compute_single_domain_legendre_intensity(
        np.linspace(0.08, 3.0, 8),
        np.array([0.4, 1.5]),
        spectrum,
        0.05,
        gamma=5.0,
        l_max=2,
        n_u=8,
        n_phi=8,
        n_mu=2,
        n_thickness_quadrature=2,
        n_samp=32,
        random_seed=43,
        r_taper_start=2.3,
        progress=False,
    )
    assert result.thickness == 0.05
    assert np.array_equal(result.ell, [0, 2])
    assert result.coefficients.shape == (2, 2)
    assert np.all(np.isfinite(result.coefficients))


def _positive_directional_fixture() -> lamellar.DirectionalIntensityResult:
    mu, weights = lamellar.make_intrinsic_mu_quadrature(65)
    q = np.array([0.5, 1.5, 2.5])
    intensity = (1.0 + 0.6 * mu[:, None] ** 2) * (1.0 + 0.2 * q[None, :])
    return lamellar.DirectionalIntensityResult(
        np.linspace(0.1, 1.0, 4),
        q,
        mu,
        weights,
        intensity,
        intensity.copy(),
        np.ones(4),
        np.zeros(mu.size),
        64.0,
        0.0,
        0.0,
        0,
        0,
        0,
        0.0,
    )


def test_positive_domain_kernel_is_normalized_and_symmetric() -> None:
    phi = np.array([0.1, 0.7, 0.1 + np.pi, 0.7 + np.pi])
    kernel = lamellar.make_domain_angular_kernel(
        64.0, phi, n_mu=48, n_alpha=128
    )
    assert kernel.minimum_weight >= 0.0
    assert kernel.normalization_error < 5.0e-15
    assert np.allclose(np.sum(kernel.weights, axis=1), 1.0)
    assert np.allclose(kernel.weights[:2], kernel.weights[2:], atol=1.0e-14)
    random_kernel = lamellar.make_domain_angular_kernel(
        0.0, phi[:1], n_mu=48, n_alpha=32
    )
    assert np.allclose(random_kernel.weights[0], 0.5 * random_kernel.mu_weights)


def test_positive_domain_average_preserves_nonnegativity_and_limits() -> None:
    result = _positive_directional_fixture()
    phi = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    random, _ = lamellar.positive_domain_detector_intensity(
        result, 0.0, phi, n_kernel_mu=48, n_alpha=64
    )
    powder = 0.5 * result.mu_weights @ result.I
    assert np.allclose(random, powder[:, None], rtol=3.0e-5)
    aligned = lamellar.perfectly_aligned_detector_intensity(result, phi)
    expected = (1.0 + 0.6 * np.cos(phi)[None, :] ** 2) * (
        1.0 + 0.2 * result.q[:, None]
    )
    assert np.allclose(aligned, expected, rtol=3.0e-3)
    assert np.min(random) >= 0.0
    assert np.min(aligned) >= 0.0
    partial, _ = lamellar.positive_domain_detector_intensity(
        result, 5.0, phi, n_kernel_mu=64, n_alpha=128
    )
    s2 = lamellar.domain_orientation_moments(5.0, np.array([2]))[0]
    expected_partial = (
        1.2 + 0.4 * s2 * lamellar.p2(np.cos(phi))[None, :]
    ) * (1.0 + 0.2 * result.q[:, None])
    assert np.allclose(partial, expected_partial, rtol=3.0e-5)


def test_positive_ring_kernel_matches_completed_detector_average() -> None:
    result = _positive_directional_fixture()
    n_phi = 256
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    detector, _ = lamellar.positive_domain_detector_intensity(
        result, 5.0, phi, n_kernel_mu=48, n_alpha=96
    )
    ring, ring_weights = lamellar.positive_detector_ring_average(
        result, 5.0, n_kernel_mu=48, n_alpha=96, n_phi=n_phi
    )
    assert np.all(ring_weights >= 0.0)
    assert np.isclose(np.sum(ring_weights), 1.0)
    assert np.allclose(ring, np.mean(detector, axis=1))


def test_direct_intrinsic_powder_average_matches_existing_transform() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 12)
    r = np.linspace(0.05, 6.0, 36)
    q = np.array([0.3, 1.0, 2.0])
    surface = lamellar.compute_surface_correlation(
        r,
        spectrum,
        gamma=5.0,
        n_u=10,
        n_phi=12,
        n_mu=6,
        n_samp=2**7,
        random_seed=53,
        progress=False,
    )
    direct = lamellar.directional_intensity_from_surface_correlation(
        surface, q, n_intrinsic_mu=48, r_taper_start=4.5
    )
    powder = lamellar.intensity_from_correlation(
        surface, q, r_taper_start=4.5
    )
    assert np.allclose(0.5 * direct.mu_weights @ direct.I, powder.I, atol=2.0e-10)

def test_direct_anisotropic_finite_thickness_intensity_is_available() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 10)
    result = lamellar.compute_single_domain_directional_intensity(
        np.linspace(0.08, 3.0, 8),
        np.array([0.4, 1.5]),
        spectrum,
        0.05,
        gamma=5.0,
        n_intrinsic_mu=8,
        n_u=8,
        n_phi=8,
        n_mu=2,
        n_thickness_quadrature=2,
        n_samp=32,
        random_seed=59,
        r_taper_start=2.3,
        progress=False,
    )
    assert result.thickness == 0.05
    assert result.I.shape == (8, 2)
    assert np.all(np.isfinite(result.I))
    assert np.allclose(result.I, result.I[::-1])
    detector, kernel = lamellar.positive_domain_detector_intensity(
        result,
        5.0,
        np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False),
        n_kernel_mu=16,
        n_alpha=32,
    )
    assert kernel.normalization_error < 5.0e-15
    assert np.min(detector) >= 0.0


def test_cylindrical_transform_matches_anisotropic_gaussians() -> None:
    cases = ((1.0, 1.0), (0.3, 1.5), (1.5, 0.3))
    for transverse_scale, longitudinal_scale in cases:
        diagnostics = lamellar.validate_cylindrical_gaussian_transform(
            transverse_scale,
            longitudinal_scale,
            4.0,
            samples_per_shortest_wavelength=7.0,
        )
        assert diagnostics["maximum_peak_normalized_absolute_error"] < 2.0e-5
        assert diagnostics["minimum_intensity"] > -1.0e-9
        assert diagnostics["radial_nyquist_ratio"] < 0.5
        assert diagnostics["longitudinal_nyquist_ratio"] < 0.5


def test_cylindrical_directional_powder_validation_is_independent() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 12)
    r = np.linspace(0.02, 8.0, 96)
    q = np.linspace(0.2, 3.0, 12)
    surface = lamellar.compute_surface_correlation(
        r,
        spectrum,
        gamma=0.0,
        n_u=10,
        n_phi=12,
        n_mu=6,
        n_samp=2**7,
        random_seed=71,
        progress=False,
    )
    cylindrical = lamellar.cylindrical_directional_intensity_from_surface_correlation(
        surface,
        q,
        n_intrinsic_mu=32,
        rho_max=8.0,
        z_max=8.0,
        samples_per_shortest_wavelength=10.0,
        gaussian_window_scale=2.5,
    )
    assert cylindrical.powder_relative_l2_error < 3.0e-2
    assert cylindrical.minimum_intensity > -2.0e-3
    assert cylindrical.negative_fraction < 1.0e-2
    assert np.allclose(cylindrical.directional.I, cylindrical.directional.I[::-1])

    phi = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    detector, _ = lamellar.positive_domain_detector_intensity(
        cylindrical.directional,
        0.0,
        phi,
        n_kernel_mu=32,
        n_alpha=64,
        require_nonnegative=False,
    )
    azimuthal_mean = np.mean(detector, axis=1)
    assert np.max(np.ptp(detector, axis=1)) < 1.0e-10
    assert lamellar.relative_l2_error(
        azimuthal_mean, cylindrical.powder_reference
    ) < 3.0e-2


def test_cylindrical_elliptical_window_uses_independent_powder_average() -> None:
    spectrum = lamellar.gamma_radial_spectrum(1.0, 0.2, 12)
    r = np.linspace(0.02, 8.0, 96)
    q = np.linspace(0.2, 3.0, 10)
    surface = lamellar.compute_surface_correlation(
        r,
        spectrum,
        gamma=4.0,
        n_u=16,
        n_phi=12,
        n_mu=10,
        n_samp=2**7,
        random_seed=72,
        progress=False,
    )
    cylindrical = lamellar.cylindrical_directional_intensity_from_surface_correlation(
        surface,
        q,
        n_intrinsic_mu=32,
        rho_max=6.0,
        z_max=8.0,
        samples_per_shortest_wavelength=10.0,
        gaussian_window_scale_perpendicular=1.5,
        gaussian_window_scale_parallel=2.0,
        singularity_split_scale=0.8,
    )
    assert cylindrical.gaussian_window_scale is None
    assert cylindrical.gaussian_window_scale_perpendicular == 1.5
    assert cylindrical.gaussian_window_scale_parallel == 2.0
    assert cylindrical.powder_relative_l2_error < 5.0e-2
    assert np.all(np.isfinite(cylindrical.directional.I))


def test_cylindrical_transform_rejects_spatial_aliasing() -> None:
    rho = np.linspace(0.0, 2.0, 8)
    z = np.linspace(0.0, 2.0, 8)
    correlation = np.exp(-rho[:, None] ** 2 - z[None, :] ** 2)
    with np.testing.assert_raises(ValueError):
        lamellar.cylindrical_fourier_bessel_transform(
            rho,
            z,
            correlation,
            correlation,
            q_max=20.0,
        )
