"""Unit tests for the star-subtraction library (phot/subtract.py)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import fftconvolve

from mophot.config import SubtractConfig
from mophot.phot import subtract as lib


def _star_field(shape, xy, flux, sigma):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    img = np.zeros(shape)
    for (x, y), f in zip(xy, flux):
        peak = f / (2 * np.pi * sigma ** 2)
        img += peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    return img


def test_poly_terms_and_bases():
    assert lib.poly_terms(0) == [(0, 0)]
    assert len(lib.poly_terms(2)) == 6
    bases = lib.make_bases(11, [1.0, 2.0], [1, 0])
    assert bases.shape == (3 + 1, 11, 11)         # order1 -> 3 terms, order0 -> 1


def test_capsule_mask_area():
    # stadium area = pi r^2 + 2 r L; the boolean mask counts pixel centres
    # (<=), so it runs a half-perimeter generous - fine for a mask
    r, L = 6.0, 20.0
    mask = lib.capsule_mask((80, 80), (30.0, 40.0), (30.0 + L, 40.0), r)
    area = np.pi * r ** 2 + 2 * r * L
    assert area <= mask.sum() < area + 1.2 * (np.pi * r + L)


def test_grid_background_recovers_plane():
    ny, nx = 128, 128
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    sky = 200.0 + 0.1 * xx - 0.05 * yy
    rng = np.random.default_rng(1)
    img = sky + rng.normal(0, 3.0, (ny, nx))
    img += _star_field((ny, nx), [(40, 60), (90, 30)], [5e4, 8e4], 2.0)
    bkg = lib.grid_background(img, box_size=32)
    # interior pixels (edges extrapolate): the plane comes back
    inner = (slice(16, -16), slice(16, -16))
    assert np.median(np.abs(bkg[inner] - sky[inner])) < 2.0


def test_alard_apply_kernel_matches_per_basis_form():
    cfg = SubtractConfig(kernel_size=9, gauss_sigmas=[0.8, 1.8],
                         gauss_orders=[2, 1], spatial_order=1)
    backend = lib.AlardBackend(cfg)
    rng = np.random.default_rng(2)
    template = rng.normal(0, 1, (64, 64))
    kcoef = rng.normal(0, 1, (len(backend.bases), len(backend.spatial_terms)))

    # reference: one convolution per basis, modulated by its own polynomial
    ny, nx = template.shape
    gy, gx = np.mgrid[0:ny, 0:nx]
    u, v = lib._norm_xy(gx, gy, nx, ny)
    ref = np.zeros((ny, nx))
    for k, basis in enumerate(backend.bases):
        conv = fftconvolve(template, basis, mode="same")
        pk = sum(kcoef[k, si] * u ** m * v ** n
                 for si, (m, n) in enumerate(backend.spatial_terms))
        ref += conv * pk

    np.testing.assert_allclose(backend._apply_kernel(template, kcoef), ref,
                               rtol=0, atol=1e-8)


def test_alard_subtracts_stars_keeps_target():
    """Template (sharp) vs frame (broader PSF, scaled, offset background):
    the fit removes the stars to ~noise and leaves the frame-only source."""
    shape = (128, 128)
    rng = np.random.default_rng(3)
    xy = [(30, 30), (30, 90), (64, 64), (95, 40), (90, 95), (50, 70)]
    flux = [8e4, 1.2e5, 6e4, 2e5, 1e5, 9e4]
    sigma_t, sigma_f, scale, noise = 1.4, 2.0, 1.25, 2.0

    template = _star_field(shape, xy, flux, sigma_t)
    frame = scale * _star_field(shape, xy, flux, sigma_f) + 10.0
    target_xy, target_flux = (70.0, 25.0), 5e4
    frame += _star_field(shape, [target_xy], [target_flux], sigma_f)
    frame += rng.normal(0, noise, shape)

    cfg = SubtractConfig(kernel_size=13, spatial_order=0, min_stamps=3,
                         bkg_order=0)
    backend = lib.AlardBackend(cfg)
    meta = lib.FrameMeta(gain=1.0, bkg_rms=noise, fwhm=2.355 * sigma_f,
                         tmpl_scale=1.0)
    result = backend.subtract(frame, template, np.array(xy, dtype=float), meta)

    assert result.n_stamps >= 3
    assert result.kernel_sum == pytest.approx(scale, rel=0.05)
    chi = lib.star_chi(result.diff, frame, np.array(xy, dtype=float), meta)
    assert chi < 3.0
    # the frame-only source survives with its flux (aperture sum, r = 3 sigma)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    ap = np.hypot(xx - target_xy[0], yy - target_xy[1]) < 3 * sigma_f
    recovered = float(result.diff[ap].sum())
    assert recovered == pytest.approx(target_flux, rel=0.05)


def test_chain_flux_scales_recovers_throughput():
    """Five frames sliding along a strip, no common overlap between the
    ends: the chained solve recovers every frame's throughput through the
    frame-to-frame overlap graph (DESIGN.md §12.5)."""
    rng = np.random.default_rng(42)
    n_glob = 80
    gxy = np.column_stack([rng.uniform(0.0, 500.0, n_glob),
                           rng.uniform(0.0, 100.0, n_glob)])
    base = rng.uniform(1e3, 1e5, n_glob)
    throughput = np.array([1.0, 0.8, 1.25, 0.9, 1.1])

    stars_list = []
    for k, s in enumerate(throughput):
        seen = (gxy[:, 0] > 80.0 * k) & (gxy[:, 0] < 80.0 * k + 180.0)
        xy = gxy[seen] + rng.normal(0, 0.05, (int(seen.sum()), 2))
        flux = base[seen] * s * rng.normal(1.0, 0.01, int(seen.sum()))
        stars_list.append((xy, flux))
    # frames 0 (x < 180) and 4 (x > 320) share no stars by construction:
    # only the chain through the intermediate frames connects them
    scales, n_used = lib.chain_flux_scales(stars_list, match_radius_px=1.0,
                                           min_stars=3)
    assert np.isfinite(scales).all()
    assert (n_used >= 3).all()
    # the multiplier is 1/throughput up to one global normalisation
    prod = scales * throughput
    np.testing.assert_allclose(prod, prod.mean(), rtol=0.02)


def test_chain_flux_scales_flags_unconstrained_frame():
    xy = np.array([[10.0, 10.0], [40.0, 20.0], [25.0, 40.0],
                   [60.0, 60.0], [80.0, 15.0]])
    flux = np.array([100.0, 200.0, 300.0, 150.0, 250.0])
    lonely = (np.array([[500.0, 500.0]]), np.array([123.0]))
    scales, n_used = lib.chain_flux_scales(
        [(xy, flux), (xy + 0.1, 2.0 * flux), lonely], 1.0, 3)
    assert np.isfinite(scales[:2]).all()
    assert scales[0] / scales[1] == pytest.approx(2.0, rel=1e-3)
    assert np.isnan(scales[2])
    assert n_used[2] == 0


def test_flux_scale_and_stack_core():
    xy = np.array([[10.0, 10.0], [40.0, 20.0], [25.0, 40.0]])
    ref = (xy, np.array([100.0, 200.0, 300.0]))
    frame = (xy + 0.3, np.array([50.0, 100.0, 150.0]))
    assert lib.flux_scale(ref, frame, 2.0, 3) == pytest.approx(2.0)
    assert lib.flux_scale(ref, (xy[:1], np.array([50.0])), 2.0, 3) is None

    # 4 constant frames; a capsule mask walks across one row
    shape = (20, 20)
    frames = [np.full(shape, float(k + 1), dtype=np.float32) for k in range(4)]
    capsules = [[((5.0 + 3 * k, 10.0), (5.0 + 3 * k, 10.0), 2.0)]
                for k in range(4)]
    scales = np.array([1.0, 1.0, 1.0, 1.0])
    weights = np.ones(4)
    template, nframes, holes = lib.stack_core(
        lambda k, r0, r1: frames[k][r0:r1], 4, shape, scales, weights,
        capsules, sigma=5.0, band_rows=7)
    assert not holes.any()
    assert nframes.max() == 4
    assert (nframes < 4).any()                    # masked pixels lost frames
    corner = template[0, 0]
    assert corner == pytest.approx(np.mean([1, 2, 3, 4]))
