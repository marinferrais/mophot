"""Ubercal: detection chaining and the sparse M_star + ZP_frame solve."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.calib.ubercal import chain_detections, ubercal_fixed, ubercal_solve


def test_chain_detections_links_stars_and_isolates_movers():
    rng = np.random.default_rng(4)
    n_frames, n_stars = 6, 8
    ra0 = 150.0 + rng.uniform(0, 0.02, n_stars)
    dec0 = 20.0 + rng.uniform(0, 0.02, n_stars)
    jitter = 0.3 / 3600.0                      # 0.3 arcsec positional noise
    det_ra, det_dec = [], []
    for i in range(n_frames):
        ra = ra0 + rng.normal(0, jitter, n_stars)
        dec = dec0 + rng.normal(0, jitter, n_stars)
        # a mover: new sky position every frame (20 arcsec steps)
        det_ra.append(np.append(ra, 150.05 + i * 20 / 3600.0))
        det_dec.append(np.append(dec, 20.05))
    assign, n_glob, counts, gradec = chain_detections(det_ra, det_dec, 2.0)

    assert n_glob == n_stars + n_frames        # stars + one singleton per frame
    assert int((counts == n_frames).sum()) == n_stars
    assert int((counts == 1).sum()) == n_frames
    # per-frame ids of the real stars are consistent across frames
    star_ids = assign[0][:n_stars]
    for i in range(1, n_frames):
        assert list(assign[i][:n_stars]) == list(star_ids)


def test_ubercal_fixed_recovers_frame_terms():
    rng = np.random.default_rng(5)
    n_time, n_star = 15, 10
    M_true = rng.uniform(12.0, 16.0, n_star)
    zp_true = 0.1 * np.sin(np.linspace(0, 3, n_time))
    zp_true -= zp_true.mean()
    noise = 0.004
    m = M_true[None, :] + zp_true[:, None] + rng.normal(0, noise, (n_time, n_star))
    merr = np.full((n_time, n_star), noise)

    M, zp_frame, n_used = ubercal_fixed(m, merr, np.ones_like(m, bool))
    assert zp_frame == pytest.approx(zp_true, abs=4 * noise)
    # star magnitudes recovered up to the common offset
    assert M - M.mean() == pytest.approx(M_true - M_true.mean(), abs=4 * noise)
    assert np.all(n_used == n_star)


def test_ubercal_clips_outliers_and_handles_gaps():
    rng = np.random.default_rng(6)
    n_time, n_star = 12, 8
    M_true = rng.uniform(12.0, 15.0, n_star)
    zp_true = np.linspace(-0.05, 0.05, n_time)
    zp_true -= zp_true.mean()
    noise = 0.005
    m = M_true[None, :] + zp_true[:, None] + rng.normal(0, noise, (n_time, n_star))
    m[3, 2] += 1.5                              # target crossing / cosmic
    valid = np.ones_like(m, bool)
    valid[5, :4] = False                        # stars leaving the field

    ts, ss = np.where(valid)
    M, zp_frame, keep = ubercal_solve(
        ts, ss, m[ts, ss], np.full(ts.size, 1.0 / noise),
        n_star, n_time, kappa=4.0)
    assert zp_frame == pytest.approx(zp_true, abs=5 * noise)
    # the gross outlier was clipped, not absorbed
    bad = (ts == 3) & (ss == 2)
    assert not keep[bad].any()
