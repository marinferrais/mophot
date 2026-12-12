"""WCS offset checks (calib/wcs_check.py): frames vs catalog / reference."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.calib.wcs_check import (Offset, brightest_first, frame_offsets,
                                    measure_offset, summarize, tangent)

PIX = 0.65                    # arcsec/px
TOL = 2.5 * PIX               # calibrate's MATCH_PX tolerance
SEARCH = 300 * PIX
CENTER = (150.0, -20.0)
NX = NY = 2048


def _sky(rng, n):
    """n stars uniform over a NX x NY field around CENTER: (radec, flux)."""
    t = rng.uniform(-NX / 2 * PIX, NX / 2 * PIX, (n, 2))
    ra = CENTER[0] + t[:, 0] / 3600.0 / np.cos(np.radians(CENTER[1]))
    dec = CENTER[1] + t[:, 1] / 3600.0
    return np.column_stack([ra, dec]), rng.lognormal(8.0, 1.0, n)


def _frame(radec_true, flux, crpix_err=(0.0, 0.0), flip=False, center=CENTER):
    """A frame's persisted detections: true sky -> pixels with a TAN-like
    linear WCS (RA increasing to -x), then sky from a WCS whose CRPIX is
    too large by ``crpix_err`` (what a trim without a CRPIX shift leaves).
    ``flip`` rotates the camera 180 deg (the other pier side)."""
    s = -1.0 if flip else 1.0
    cd = s * np.array([[-PIX, 0.0], [0.0, PIX]])        # arcsec per px
    t_true = tangent(radec_true, center)
    xy = np.linalg.solve(cd, t_true.T).T + [NX / 2, NY / 2]
    t_wcs = (cd @ (xy - [NX / 2, NY / 2] - np.asarray(crpix_err)).T).T
    radec_wcs = np.column_stack([
        center[0] + t_wcs[:, 0] / 3600.0 / np.cos(np.radians(center[1])),
        center[1] + t_wcs[:, 1] / 3600.0])
    return {"radec": radec_wcs, "xy": xy, "flux": flux[:, None]}


def test_trim_offset_is_found_in_pixels_on_both_pier_sides():
    rng = np.random.default_rng(1)
    stars, flux = _sky(rng, 600)
    order = np.argsort(-flux)
    frames = [_frame(stars, flux, crpix_err=(16, 24), flip=f)
              for f in (False, False, True, True)]
    offs = frame_offsets(frames, stars[order], TOL, SEARCH)
    for o, flip in zip(offs, (False, False, True, True)):
        assert o.significant(TOL)
        assert o.n_zero <= 2 and o.n_shift >= 250
        # the catalog stars sit +CRPIX error px from the detections ...
        np.testing.assert_allclose(o.d_px, [16, 24], atol=0.3)
        # ... which is opposite sky offsets on the two pier sides
        sky = np.array([-16 * PIX, 24 * PIX]) * (-1 if flip else 1)
        np.testing.assert_allclose(o.d_arcsec, sky, atol=0.3)
    found = summarize(offs, TOL, 2461131.5 + np.arange(4) / 24.0)
    assert found["where"].startswith("in 4/4 frames (00:00-03:00 UT)")
    assert "as if CRPIX were off by (+16.0, +24.0) px" in found["by"]
    np.testing.assert_allclose(found["crpix"], [16, 24], atol=0.3)
    assert found["turn_ut"] == "02:00"


def test_a_good_wcs_is_left_alone():
    rng = np.random.default_rng(2)
    stars, flux = _sky(rng, 400)
    jitter = stars + rng.normal(0, 0.2 / 3600.0, stars.shape)   # 0.2" noise
    offs = frame_offsets([_frame(jitter, flux)] * 3,
                         brightest_first(stars, flux), TOL, SEARCH)
    assert all(o is not None and not o.significant(TOL) for o in offs)
    assert all(o.sep_arcsec < 0.2 and o.n_shift == o.n_zero for o in offs)
    assert summarize(offs, TOL, np.zeros(3)) is None


def test_unrelated_lists_do_not_produce_an_offset():
    rng = np.random.default_rng(3)
    for _ in range(20):
        a = rng.uniform(-600, 600, (300, 2))
        b = rng.uniform(-600, 600, (300, 2))
        d, n_shift, n_zero, min_matches = measure_offset(a, b, TOL, SEARCH)
        assert n_shift < min_matches
        off = Offset(d, d, n_shift, n_zero, min_matches)
        assert not off.significant(TOL)


def test_sub_tolerance_offset_is_not_reported():
    rng = np.random.default_rng(4)
    stars, flux = _sky(rng, 400)
    off = frame_offsets([_frame(stars, flux, crpix_err=(0.5, 0.5))],
                        brightest_first(stars, flux), TOL, SEARCH)[0]
    assert off.sep_arcsec == pytest.approx(0.5 * np.sqrt(2) * PIX, abs=0.1)
    assert not off.significant(TOL)


def test_too_few_stars_gives_none():
    rng = np.random.default_rng(5)
    stars, flux = _sky(rng, 5)
    assert frame_offsets([_frame(stars, flux)], stars, TOL, SEARCH) == [None]


def test_tangent_wraps_ra_at_zero():
    t = tangent(np.array([[359.999, 10.0], [0.001, 10.0]]), (0.0, 10.0))
    np.testing.assert_allclose(t[:, 0], np.array([-1, 1]) * 0.001 * 3600
                               * np.cos(np.radians(10.0)))
