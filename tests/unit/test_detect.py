"""Detection / FWHM / measurement core on the synthetic scene."""

from __future__ import annotations

import sys
import warnings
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
    measure_sources_stadium,
)


@pytest.fixture(scope="module")
def frame(tmp_path_factory):
    truth = make_night(tmp_path_factory.mktemp("scene"), n_frames=1, seed=3)
    from astropy.io import fits

    data = np.asarray(fits.getdata(truth.files[0]), dtype=float)
    return data, truth


def test_detects_the_injected_stars(frame):
    data, truth = frame
    coords, peaks, ellip, shape = detect_sources(data)
    # every injected star + the target has a detection within 1 px
    injected = np.vstack([truth.star_xy, truth.target_xy[0]])
    for x, y in injected:
        d = np.hypot(coords[:, 0] - x, coords[:, 1] - y)
        assert d.min() < 1.0
    assert peaks[0] >= peaks[-1]                # brightest first
    assert ellip < 0.35                          # round PSFs
    assert shape.trail_px < 1.0                   # a sidereal field is round
    assert shape.n >= len(truth.star_xy)


def test_detection_survives_nonfinite_pixels(frame):
    """A scatter of NaN/±inf pixels (a bad flat division, dead columns) must
    not suppress detection: they are neutralised to the background first, so
    the injected stars are still recovered and the peaks stay finite. Without
    the guard the detection threshold goes non-finite and nothing is found."""
    data, truth = frame
    n_clean = len(detect_sources(data)[0])
    injected = np.vstack([truth.star_xy, truth.target_xy[0]])

    dirty = data.copy()
    rng = np.random.default_rng(7)
    fills = [np.nan, np.inf, -np.inf]
    placed = 0
    while placed < 600:                              # ~2% of the frame
        x = int(rng.integers(0, dirty.shape[1]))
        y = int(rng.integers(0, dirty.shape[0]))
        # keep clear of the stars: this tests robustness, not star erasure
        if np.hypot(injected[:, 0] - x, injected[:, 1] - y).min() < 4.0:
            continue
        dirty[y, x] = fills[placed % 3]
        placed += 1

    coords, peaks, _, _ = detect_sources(dirty)
    assert np.isfinite(peaks).all()
    assert len(coords) >= n_clean - 1                 # detection not suppressed
    for x, y in injected:
        assert np.hypot(coords[:, 0] - x, coords[:, 1] - y).min() < 1.0


def test_field_shape_flags_trailed_stars():
    """A field trailed along a known axis reads back as a coherent
    elongation of the right length and position angle (the tracking
    diagnostic); a round field does not."""
    yy, xx = np.mgrid[0:180, 0:180].astype(float)
    sig, dx, dy = 1.5, 8.0, 4.0                       # trail PA = atan2(4, 8)
    centres = [(40, 45), (90, 70), (130, 110), (55, 130), (120, 50)]

    def render(trailed):
        img = np.full((180, 180), 100.0)
        subs = (np.arange(21) + 0.5) / 21 - 0.5 if trailed else [0.0]
        for cx, cy in centres:
            for f in subs:
                img += 4e4 / len(subs) / (2 * np.pi * sig ** 2) * np.exp(
                    -(((xx - cx - dx * f) ** 2 + (yy - cy - dy * f) ** 2)
                      / (2 * sig ** 2)))
        return img + np.random.default_rng(0).normal(0, 3, (180, 180))

    _, _, _, trail = detect_sources(render(True))
    assert trail.trail_px > 4.0                        # elongated
    assert trail.coherence > 0.9                        # all the same way
    expected_pa = np.degrees(np.arctan2(dy, dx))
    assert abs((trail.pa_deg - expected_pa + 90) % 180 - 90) < 8.0

    # a round field: the primary discriminant is the LENGTH, not coherence -
    # pixel-grid undersampling gives even round stars a small elongation that
    # can be coherent (aligned with the axes), so Phase 2 must gate on
    # star_trail_px and only then use coherence to attribute it to tracking
    _, _, _, round_ = detect_sources(render(False))
    assert round_.trail_px < 1.0
    assert round_.trail_px < 0.25 * trail.trail_px


def test_fwhm_recovered(frame):
    data, truth = frame
    coords, _, _, _ = detect_sources(data)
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


def test_measure_sources_stadium_recovers_trailed_flux():
    """On a target-tracked night every field star trails the same way; the
    shared-vector stadium aperture recovers the full trailed flux where a
    circle of the same cap radius (measure_sources) misses the ends."""
    back, total, sigma, n_steps = 100.0, 6e4, 1.8, 40
    trail = np.array([20.0, 0.0])                    # 20 px along +x
    centres = np.array([[60.0, 55.0], [110.0, 80.0], [80.0, 115.0]])
    yy, xx = np.mgrid[0:170, 0:170]
    img = np.full((170, 170), back)
    for cx, cy in centres:
        for f in np.linspace(-0.5, 0.5, n_steps):
            img += (total / n_steps / (2 * np.pi * sigma ** 2)) * np.exp(
                -(((xx - cx - trail[0] * f) ** 2
                   + (yy - cy - trail[1] * f) ** 2) / (2 * sigma ** 2)))
    fwhm = 2.355 * sigma
    radii = np.array([4.0 * sigma])

    cap_flux, cap_sky, L = measure_sources_stadium(
        img, centres, radii, trail, 6.0, fwhm)
    assert L == pytest.approx(20.0)
    assert cap_sky == pytest.approx(np.full(3, back), rel=0.02)
    assert cap_flux[:, 0] == pytest.approx(np.full(3, total), rel=0.05)

    # a circle of the same cap radius at the centroid misses the trail flux
    circ_flux, _ = measure_sources(img, centres, radii, 6.0, fwhm)
    assert np.all(circ_flux[:, 0] < 0.8 * total)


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


def test_detection_silences_only_the_eloy_deprecation(frame, monkeypatch):
    """eloy's binary_opening notice (scikit-image >= 0.26) is silenced, any
    other warning from the detection still shows."""
    from mophot.phot.detect import detection

    real = detection.stars_detection

    def noisy(*args, **kwargs):
        warnings.warn("`binary_opening` is deprecated since version 0.26 and will "
                      "be removed in version 0.28.", FutureWarning, stacklevel=1)
        warnings.warn("something else", FutureWarning, stacklevel=1)
        return real(*args, **kwargs)

    monkeypatch.setattr(detection, "stars_detection", noisy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        coords, *_ = detect_sources(frame[0])
    assert len(coords)
    # nothing else either: no deprecated RegionProperties names of our own
    assert [str(w.message) for w in caught] == ["something else"]
