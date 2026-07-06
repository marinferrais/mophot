"""Detection / FWHM / measurement core on the synthetic scene."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "synthetic"))
from scene import make_night  # noqa: E402

from mophot.phot.detect import (  # noqa: E402
    detect_sources,
    estimate_fwhm,
    frame_stats,
    masked_annulus_background,
    measure_forced_circle,
    measure_sources,
)


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    truth = make_night(tmp_path_factory.mktemp("scene"), n_frames=1, seed=3)
    from astropy.io import fits

    data = np.asarray(fits.getdata(truth.files[0]), dtype=float)
    return data, truth


def test_detects_the_injected_stars(frame):
    data, truth = frame
    coords, peaks, ellip = detect_sources(data)
    # every injected star + the target has a detection within 1 px
    injected = np.vstack([truth.star_xy, truth.target_xy[0]])
    for x, y in injected:
        d = np.hypot(coords[:, 0] - x, coords[:, 1] - y)
        assert d.min() < 1.0
    assert peaks[0] >= peaks[-1]                # brightest first
    assert ellip < 0.35                          # round PSFs


def test_fwhm_recovered(frame):
    data, truth = frame
    coords, _, _ = detect_sources(data)
    fwhm = estimate_fwhm(data, coords, cutout_size=(21, 21))
    assert fwhm == pytest.approx(truth.fwhm_px, rel=0.2)


def test_frame_stats(frame):
    data, truth = frame
    bkg, rms, sat = frame_stats(data)
    assert bkg == pytest.approx(truth.background, rel=0.02)
    assert 0 < rms < 30
    assert sat == 0.0


def test_measure_sources_recovers_star_fluxes(frame):
    data, truth = frame
    radii = np.array([2.0, 3.0, 4.0]) * truth.fwhm_px
    flux, sky = measure_sources(data, truth.star_xy, radii, 8.0, truth.fwhm_px)
    assert flux.shape == (len(truth.star_xy), 3)
    expected = truth.star_flux * truth.transparency[0]
    # widest aperture captures ~all the flux
    assert flux[:, 2] == pytest.approx(expected, rel=0.05)
    assert sky == pytest.approx(np.full(len(sky), truth.background), rel=0.05)


def test_forced_circle_matches_field_measurement(frame):
    data, truth = frame
    radii = np.array([3.0 * truth.fwhm_px])
    xy = truth.target_xy[0]
    flux, sky = measure_forced_circle(
        data, xy, radii, 8.0, truth.fwhm_px,
        sources_xy=truth.star_xy, mask_radius=3 * truth.fwhm_px)
    assert flux[0] == pytest.approx(
        truth.target_flux[0] * truth.transparency[0], rel=0.05)
    assert sky == pytest.approx(truth.background, rel=0.05)


def test_masked_annulus_ignores_neighbour():
    rng = np.random.default_rng(5)
    data = 100.0 + rng.normal(0, 2.0, (81, 81))
    yy, xx = np.mgrid[0:81, 0:81].astype(float)
    # bright neighbour inside the annulus of a source at the centre
    data += 4e4 / (2 * np.pi * 4.0) * np.exp(
        -((xx - 52.0) ** 2 + (yy - 40.0) ** 2) / (2 * 2.0 ** 2))
    plain = masked_annulus_background(data, 40.0, 40.0, 8.0, 16.0, None, 5.0)
    masked = masked_annulus_background(
        data, 40.0, 40.0, 8.0, 16.0, [(52.0, 40.0)], 8.0)
    assert masked == pytest.approx(100.0, abs=1.0)
    assert plain >= masked                      # neighbour inflates the plain median
