"""Capsule geometry and stadium photometry on analytic sources (DESIGN.md §14)."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.phot.apertures import (
    segment_distance,
    stadium_area,
    stadium_photometry,
    trail_endpoints,
)


def gaussian_image(shape, x0, y0, total_flux, sigma, background=0.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    peak = total_flux / (2 * np.pi * sigma ** 2)
    return background + peak * np.exp(
        -((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2)
    )


def test_segment_distance_geometry():
    p0, p1 = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    x = np.array([5.0, -3.0, 13.0, 5.0])
    y = np.array([2.0, 0.0, 4.0, 0.0])
    d = segment_distance(x, y, p0, p1)
    assert d == pytest.approx([2.0, 3.0, 5.0, 0.0])
    # degenerate segment (a point) -> plain euclidean distance
    d0 = segment_distance(x, y, p0, p0)
    assert d0 == pytest.approx(np.hypot(x, y))


def test_capsule_pixel_area_matches_analytic():
    # count supersampled pixels within r of a segment: pi r^2 + 2 r L
    p0, p1 = np.array([40.0, 50.0]), np.array([60.0, 50.0])
    r, length = 8.0, 20.0
    yy, xx = np.mgrid[0:100, 0:100].astype(float)

    def sampled_area(sub):
        offsets = (np.arange(sub) + 0.5) / sub - 0.5
        frac = np.mean(
            np.stack([segment_distance(xx + dx, yy + dy, p0, p1) <= r
                      for dy in offsets for dx in offsets], axis=-1),
            axis=-1,
        )
        return frac.sum()

    analytic = stadium_area(r, length)
    errors = [abs(sampled_area(sub) - analytic) / analytic for sub in (2, 4, 16)]
    assert errors == sorted(errors, reverse=True)   # finer sampling converges
    assert errors[-1] < 1e-4


def test_zero_trail_recovers_circular_photometry():
    # point source, no trail: the stadium is a circle and captures the flux
    total, sigma, back = 5e4, 2.0, 120.0
    img = gaussian_image((101, 101), 50.0, 50.0, total, sigma, back)
    p = np.array([50.0, 50.0])
    flux, sky = stadium_photometry(
        img, p, p, radii=[5 * sigma], annulus_out=8.0, fwhm=2.355 * sigma,
        sources_xy=None, mask_radius=6.0,
    )
    assert sky == pytest.approx(back, rel=1e-3)
    assert flux[0] == pytest.approx(total, rel=0.01)


def test_trailed_source_needs_the_capsule():
    # simulate a trail: many faint PSF copies along a segment
    total, sigma, back = 6e4, 1.8, 60.0
    n_steps = 40
    img = np.full((101, 101), back)
    p0, p1 = np.array([35.0, 50.0]), np.array([65.0, 50.0])
    for f in np.linspace(0, 1, n_steps):
        x = p0[0] + f * (p1[0] - p0[0])
        img += gaussian_image((101, 101), x, 50.0, total / n_steps, sigma)

    capsule, sky = stadium_photometry(
        img, p0, p1, radii=[4 * sigma], annulus_out=10.0, fwhm=2.355 * sigma,
        sources_xy=None, mask_radius=6.0,
    )
    assert sky == pytest.approx(back, rel=0.01)
    assert capsule[0] == pytest.approx(total, rel=0.02)

    # a circle of the same cap radius at the midpoint misses trail flux
    mid = (p0 + p1) / 2
    circle, _ = stadium_photometry(
        img, mid, mid, radii=[4 * sigma], annulus_out=10.0, fwhm=2.355 * sigma,
        sources_xy=None, mask_radius=6.0,
    )
    assert circle[0] < 0.75 * total


def test_curve_of_growth_is_monotonic():
    img = gaussian_image((101, 101), 50.0, 50.0, 3e4, 2.5, 10.0)
    p = np.array([50.0, 50.0])
    radii = [1.0, 2.0, 4.0, 8.0, 12.0]
    flux, _ = stadium_photometry(
        img, p, p, radii=radii, annulus_out=9.0, fwhm=6.0,
        sources_xy=None, mask_radius=5.0,
    )
    assert np.all(np.diff(flux) > 0)


def test_contaminating_source_is_masked_from_annulus():
    total, sigma, back = 4e4, 2.0, 100.0
    img = gaussian_image((101, 101), 50.0, 50.0, total, sigma, back)
    # a bright neighbour sitting inside the annulus
    img += gaussian_image((101, 101), 68.0, 50.0, 5e5, sigma)
    p = np.array([50.0, 50.0])
    kwargs = dict(radii=[5 * sigma], annulus_out=10.0, fwhm=2.355 * sigma,
                  mask_radius=8.0)
    flux_masked, sky_masked = stadium_photometry(
        img, p, p, sources_xy=[(68.0, 50.0)], **kwargs)
    assert sky_masked == pytest.approx(back, rel=0.02)
    assert flux_masked[0] == pytest.approx(total, rel=0.03)
    # a source on the trail itself (the target) is never masked
    flux_self, _ = stadium_photometry(
        img, p, p, sources_xy=[(50.0, 50.0), (68.0, 50.0)], **kwargs)
    assert flux_self[0] == pytest.approx(flux_masked[0], rel=1e-6)


def test_capsule_outline_traces_the_stadium_boundary():
    """The movie's capsule overlay: every outline point sits exactly at the
    cap radius from the trail segment — the boundary of the stadium that
    stadium_photometry integrates."""
    from mophot.viz.video import _capsule_outline

    p0, p1, r = np.array([40.0, 50.0]), np.array([65.0, 58.0]), 7.0
    pts = _capsule_outline(p0, p1, r, n=48)
    d = segment_distance(pts[:, 0], pts[:, 1], p0, p1)
    assert d == pytest.approx(np.full(len(pts), r), abs=1e-9)
    # closed and non-degenerate: spans the full stadium bounding box
    assert pts[:, 0].min() == pytest.approx(min(p0[0], p1[0]) - r, abs=0.05)
    assert pts[:, 0].max() == pytest.approx(max(p0[0], p1[0]) + r, abs=0.05)


def test_trail_endpoints_from_rates():
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [50.0, 50.0]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]     # 1 arcsec/px

    mid = SkyCoord(150.0, 20.0, unit="deg")
    # 60 arcsec/hour in RA over a 600 s exposure -> 10 arcsec = 10 px trail
    p0, p1 = trail_endpoints(wcs, mid, ra_rate=60.0, dec_rate=0.0, exptime=600.0)
    assert np.hypot(*(p1 - p0)) == pytest.approx(10.0, rel=1e-3)
    # centred on the mid-exposure position
    assert (p0 + p1) / 2 == pytest.approx([49.0, 49.0], abs=1e-3)
    # pure-declination motion is vertical in this WCS
    q0, q1 = trail_endpoints(wcs, mid, ra_rate=0.0, dec_rate=30.0, exptime=600.0)
    assert abs(q1[0] - q0[0]) < 1e-6
    assert q1[1] - q0[1] == pytest.approx(5.0, rel=1e-3)
