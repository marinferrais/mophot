"""Matched-filter trail photometry on analytic sources (DESIGN.md §12.2)."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.phot import trailfit

SIGMA = 1.6            # PSF sigma, px
GAIN = 1.1


def render_trail(shape, p0, p1, total_flux, sigma, n_sub=41, background=0.0):
    """A trailed source as many PSF sub-steps along the segment — the same
    trick test_apertures uses; the ground truth for the closed-form model."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    img = np.full(shape, background, dtype=float)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    for f in (np.arange(n_sub) + 0.5) / n_sub:     # midpoint rule -> continuum
        cx, cy = p0 + f * (p1 - p0)
        img += (total_flux / n_sub / (2 * np.pi * sigma ** 2)
                * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2)
                         / (2 * sigma ** 2)))
    return img


def test_kernel_unit_sum_and_point_limit():
    yy, xx = np.mgrid[0:61, 0:61].astype(float)
    k_trail = trailfit.trail_kernel(xx, yy, (20.0, 30.0), (40.0, 34.0), SIGMA)
    assert k_trail.sum() == pytest.approx(1.0)
    # h -> 0 reduces to the plain Gaussian
    k_pt = trailfit.trail_kernel(xx, yy, (30.0, 30.0), (30.0, 30.0), SIGMA)
    g = np.exp(-((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / (2 * SIGMA ** 2))
    np.testing.assert_allclose(k_pt, g / g.sum(), atol=1e-12)


def test_kernel_matches_rendered_trail():
    """The closed form is the continuum limit of the sub-step rendering."""
    yy, xx = np.mgrid[0:81, 0:81].astype(float)
    p0, p1 = (25.0, 40.0), (55.0, 46.0)
    k = trailfit.trail_kernel(xx, yy, p0, p1, SIGMA)
    r = render_trail((81, 81), p0, p1, 1.0, SIGMA, n_sub=301)
    np.testing.assert_allclose(k, r / r.sum(), atol=3e-5)


def test_fit_recovers_flux_sky_and_errors():
    rng = np.random.default_rng(5)
    shape, back, noise = (91, 91), 120.0, 4.0
    p0, p1, flux = (30.0, 42.0), (58.0, 50.0), 3.0e4
    img = render_trail(shape, p0, p1, flux, SIGMA, background=back)
    img += rng.normal(0, noise, shape)

    res = trailfit.fit_trail(img, p0, p1, SIGMA, bkg_rms=noise, gain=GAIN)
    assert res["flux"] == pytest.approx(flux, rel=0.02)
    assert res["sky"] == pytest.approx(back, abs=1.0)
    assert res["chi"] == pytest.approx(1.0, abs=0.2)
    assert 0.0 < res["flux_err"] < 0.1 * flux
    # unshifted injection: the chi^2 minimum sits at zero offset
    assert abs(res["d_along"]) < 0.2
    assert abs(res["d_cross"]) < 0.2


def test_shift_diagnostics_see_an_offset_trail():
    """Data shifted along the trail (an ephemeris timing error) shows up in
    d_along; the cross-trail axis stays clean."""
    shape = (91, 91)
    p0, p1 = np.array([30.0, 45.0]), np.array([58.0, 45.0])
    unit = (p1 - p0) / np.hypot(*(p1 - p0))
    img = render_trail(shape, p0 + 0.5 * unit, p1 + 0.5 * unit, 4.0e4, SIGMA,
                       background=100.0)
    res = trailfit.fit_trail(img, p0, p1, SIGMA, bkg_rms=3.0, gain=GAIN)
    assert res["d_along"] == pytest.approx(0.5, abs=0.15)
    assert abs(res["d_cross"]) < 0.1


def test_contaminant_pixels_are_masked_from_the_fit():
    shape, back = (91, 91), 80.0
    p0, p1, flux = (30.0, 42.0), (52.0, 48.0), 2.0e4
    img = render_trail(shape, p0, p1, flux, SIGMA, background=back)
    # a bright star just off the trail, inside the stamp
    img += render_trail(shape, (44.0, 56.0), (44.0, 56.0), 3.0e5, SIGMA)

    biased = trailfit.fit_trail(img, p0, p1, SIGMA, bkg_rms=3.0, gain=GAIN)
    clean = trailfit.fit_trail(img, p0, p1, SIGMA, bkg_rms=3.0, gain=GAIN,
                               sources_xy=[(44.0, 56.0)], mask_radius=6.0)
    assert clean["flux"] == pytest.approx(flux, rel=0.03)
    assert abs(clean["flux"] - flux) < abs(biased["flux"] - flux)
    assert clean["chi"] < biased["chi"]


def test_off_frame_or_overmasked_returns_nan():
    img = np.zeros((40, 40))
    res = trailfit.fit_trail(img, (-30.0, -30.0), (-20.0, -30.0), SIGMA,
                             bkg_rms=3.0, gain=GAIN)
    assert np.isnan(res["flux"]) and np.isnan(res["flux_err"])


def test_point_apcorr_recovers_the_capture_fraction():
    """Aperture/total for a Gaussian in radius r is 1 - exp(-r^2/2sigma^2):
    the fitted corrections must land on the analytic curve."""
    rng = np.random.default_rng(11)
    shape, back, noise = (161, 161), 90.0, 2.0
    coords = np.array([[40.0, 40.0], [120.0, 44.0], [46.0, 118.0],
                       [116.0, 116.0], [80.0, 80.0]])
    fluxes = np.array([5e4, 8e4, 6e4, 9e4, 7e4])
    img = np.full(shape, back)
    for (x, y), f in zip(coords, fluxes):
        img += render_trail(shape, (x, y), (x, y), f, SIGMA)
    img += rng.normal(0, noise, shape)

    radii = np.array([1.5 * SIGMA, 2.5 * SIGMA, 4.0 * SIGMA])
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    ladder = np.empty((len(coords), len(radii)))
    for j, (x, y) in enumerate(coords):
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        for a, r in enumerate(radii):
            sel = d2 <= r * r
            ladder[j, a] = float((img[sel] - back).sum())

    apcorr, n_used = trailfit.point_apcorr(img, coords, ladder, SIGMA,
                                           bkg_rms=noise, gain=GAIN)
    assert n_used == len(coords)
    # the corrections must equal aperture/TRUE-total: i.e. the point fit
    # recovered each star's total flux (the pixel-sum aperture definition
    # cancels out of the comparison)
    expected = np.median(ladder / fluxes[:, None], axis=0)
    np.testing.assert_allclose(apcorr, expected, atol=0.02)
    # and they behave like capture fractions: monotonic, approaching 1
    assert np.all(np.diff(apcorr) > 0) and apcorr[-1] > 0.97
