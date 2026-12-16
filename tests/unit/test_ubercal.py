"""Ubercal: detection chaining and the sparse M_star + ZP_frame solve."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.calib.ubercal import (chain_detections, keep_largest_piece, network_pieces,
                                 ubercal_fixed, ubercal_solve)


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


def _two_groups(rng, noise=0.004):
    """Frames 0-6 see stars 0-5 only, frames 7-11 stars 6-11 only: two
    pieces of the network with no star in common."""
    n_time, n_star = 12, 12
    M_true = rng.uniform(12.0, 15.0, n_star)
    zp_true = 0.08 * np.sin(np.linspace(0, 4, n_time))
    m = M_true[None, :] + zp_true[:, None] + rng.normal(0, noise, (n_time, n_star))
    valid = np.zeros((n_time, n_star), bool)
    valid[:7, :6] = True
    valid[7:, 6:] = True
    ts, ss = np.where(valid)
    return ts, ss, m[ts, ss], np.full(ts.size, 1.0 / noise), n_star, n_time, zp_true


def test_network_pieces_labels_frames_and_stars_largest_first():
    ts, ss, *_rest, n_star, n_time, _ = _two_groups(np.random.default_rng(7))
    frame_piece, star_piece = network_pieces(ts, ss, n_star, n_time)
    assert list(frame_piece) == [0] * 7 + [1] * 5
    assert list(star_piece) == [0] * 6 + [1] * 6
    # a frame without any observation belongs to no piece
    frame_piece, _ = network_pieces(ts[ts != 3], ss[ts != 3], n_star, n_time)
    assert frame_piece[3] == -1


def test_ubercal_fixes_each_piece_by_its_own_mean():
    """Two pieces sharing no star: the offset between them is unknown, so
    each gets mean zero point 0 instead of lsqr's arbitrary minimum-norm
    split; within a piece the frame terms are right."""
    ts, ss, mv, wv, n_star, n_time, zp_true = _two_groups(np.random.default_rng(8))
    M, zp_frame, keep, frame_piece, star_piece = ubercal_solve(
        ts, ss, mv, wv, n_star, n_time, return_pieces=True)
    # the star magnitudes follow the frames' offsets: still M + ZP = m_inst
    assert mv == pytest.approx(M[ss] + zp_frame[ts], abs=0.02)
    for k in (0, 1):
        sel = frame_piece == k
        assert np.mean(zp_frame[sel]) == pytest.approx(0.0, abs=1e-9)
        assert zp_frame[sel] == pytest.approx(zp_true[sel] - zp_true[sel].mean(), abs=0.02)
    kept, dropped = keep_largest_piece(zp_frame, frame_piece)
    assert np.isfinite(kept[:7]).all() and np.isnan(kept[7:]).all()
    assert [list(d) for d in dropped] == [list(range(7, 12))]


def _drifting_chain(rng, n_time=30, noise=0.002, transparency=0.05):
    """Stars entering a drifting field every frame and staying 3-7 frames,
    under a transparency that jumps from frame to frame."""
    zp_true = rng.normal(0, transparency, n_time)
    f, s, n_star = [], [], 0
    for t0 in range(-6, n_time):
        for _ in range(2):
            life = rng.integers(3, 8)
            for t in range(max(t0, 0), min(t0 + life, n_time)):
                f.append(t)
                s.append(n_star)
            n_star += 1
    f, s = np.array(f), np.array(s)
    M_true = rng.uniform(12.0, 15.0, n_star)
    m = M_true[s] + zp_true[f] + rng.normal(0, noise, f.size)
    return f, s, m, np.full(f.size, 1.0 / noise), n_star, n_time, zp_true


@pytest.mark.parametrize("seed", [2, 8, 10, 16])
def test_ubercal_keeps_a_drifting_chain_whole(seed):
    """A star's median over the frames it is in carries the transparency of
    that stretch, so the one-pass initialisation clipped good observations;
    where a frame shares two or three stars with the next, that cut the
    chain, and the offset across the cut came out arbitrary (47 mmag to
    1.5 mag on these seeds)."""
    f, s, m, w, n_star, n_time, zp_true = _drifting_chain(np.random.default_rng(seed))
    M, zp_frame, keep, frame_piece, _ = ubercal_solve(f, s, m, w, n_star, n_time,
                                                      return_pieces=True)
    assert keep.mean() > 0.95
    assert set(frame_piece) == {0}
    assert zp_frame == pytest.approx(zp_true - zp_true.mean(), abs=0.01)
