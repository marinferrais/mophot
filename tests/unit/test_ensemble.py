"""Comparison-ensemble census helpers (calib/ensemble.py)."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.calib.ensemble import fill_gaps, frame_fraction


def test_frame_fraction_counts_present_frames():
    # (n_ap, n_star, n_time): star0 all 4, star1 3/4, star2 1/4
    m = np.array([[[1.0, 2.0, 3.0, 4.0],
                   [1.0, np.nan, 3.0, 4.0],
                   [1.0, np.nan, np.nan, np.nan]]])
    np.testing.assert_allclose(frame_fraction(m, 0), [1.0, 0.75, 0.25])
    # non-positive counts as missing
    m2 = np.array([[[1.0, 0.0, -2.0, 4.0]]])
    assert frame_fraction(m2, 0)[0] == pytest.approx(0.5)


def test_fill_gaps_recovers_a_separable_flux():
    """flux[star, frame] = base[star] * transparency[frame]. A gap filled
    with the star's median times the frame's transparency recovers the true
    value exactly, and present entries are untouched."""
    base = np.array([100.0, 200.0, 300.0, 400.0])
    transp = np.array([1.0, 0.5, 2.0, 1.0])
    flux = base[:, None] * transp[None, :]            # (star, frame)
    sky = np.full_like(flux, 30.0)

    gapped = flux.copy()
    gapped[3, 2] = np.nan                             # star3 missing in frame2
    sky_gapped = sky.copy()
    sky_gapped[3, 2] = np.nan

    filled, sky_filled = fill_gaps(gapped[None], sky_gapped[None], 0)
    # the frame-2 transparency (2.0) is recovered from the present stars
    assert filled[0, 3, 2] == pytest.approx(flux[3, 2])   # 800.0
    # present entries unchanged; input not mutated
    present = ~np.isnan(gapped)
    np.testing.assert_allclose(filled[0][present], flux[present])
    assert np.isnan(gapped[3, 2])
    assert sky_filled[0, 3, 2] == pytest.approx(30.0)


def test_fill_gaps_low_transparency_frame_is_not_overfilled():
    """A missing star in a dim frame is filled dim, not at its bright median
    - otherwise the ensemble would be biased in exactly the worst frames."""
    base = np.array([1000.0, 1500.0, 2000.0])
    transp = np.array([1.0, 1.0, 0.4, 1.0])
    flux = base[:, None] * transp[None, :]
    gapped = flux.copy()
    gapped[2, 2] = np.nan                             # missing in the dim frame
    filled, _ = fill_gaps(gapped[None], np.full_like(flux, 20.0)[None], 0)
    assert filled[0, 2, 2] == pytest.approx(2000.0 * 0.4, rel=1e-6)
    assert filled[0, 2, 2] < 0.5 * base[2]            # clearly dimmed


def test_fill_gaps_is_a_noop_without_gaps():
    rng = np.random.default_rng(0)
    m = rng.uniform(1e3, 1e5, (5, 8, 6))
    sky = rng.uniform(50, 200, (8, 6))
    filled, sky_filled = fill_gaps(m, sky, 2)
    np.testing.assert_allclose(filled, m)
    np.testing.assert_allclose(sky_filled, sky)
