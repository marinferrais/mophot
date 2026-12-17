"""How the reported aperture is chosen (solvers.base.rank_apertures).

"p2p", the frame-to-frame scatter, was the only criterion: it misses errors
slower than the cadence (the seeing-driven light lost outside a small
aperture) and weighs one bad frame squared. "local", the robust scatter about
the curve's own local trend, sees the first and ignores the second; it hands
over to "p2p" when the curve varies faster than its window (a fast rotator)
or has too few points for it.
"""

from __future__ import annotations

import numpy as np
import pytest

from mophot.noise import local_residuals, local_scatter
from mophot.solvers.base import Bundle, rank_apertures
from mophot.solvers.broeg import broeg_diff
from mophot.solvers.zp import solve_zeropoint

CADENCE_D = 2.0 / 1440.0
N = 150                                   # 5 h at a 2 min cadence
JD = 2461000.5 + CADENCE_D * np.arange(N)
ALL = np.ones(N, dtype=bool)


def _slow_noise(rng, rms, corr_frames=3):
    """Noise correlated over ~corr_frames frames (seeing-driven): slower
    than the cadence, faster than the local trend's window."""
    k = np.exp(-0.5 * (np.arange(-4 * corr_frames, 4 * corr_frames + 1)
                       / corr_frames) ** 2)
    x = np.convolve(rng.normal(size=N + k.size), k / k.sum(), mode="same")
    x = x[k.size // 2: k.size // 2 + N]
    return rms * (x - x.mean()) / x.std()


def _rotation(period_h, amp=0.15):
    return amp * np.sin(2 * np.pi * (JD - JD[0]) * 24.0 / period_h)


def test_local_residuals_follow_a_slow_rotation():
    res = local_residuals(JD, 15.0 + _rotation(10.9), 45 / 1440)
    assert np.isfinite(res).all()
    assert np.abs(res).max() < 2e-3


def test_local_scatter_is_the_white_noise_on_a_slow_curve():
    rng = np.random.default_rng(1)
    mag = 15.0 + _rotation(10.9) + rng.normal(0, 0.02, N)
    # a leave-one-out residual also carries the trend's own error
    assert local_scatter(JD, mag, 45 / 1440) == pytest.approx(0.02, rel=0.2)


def test_local_sees_slow_errors_that_p2p_misses():
    rng = np.random.default_rng(2)
    signal = _rotation(10.9)
    small = signal + rng.normal(0, 0.006, N) + _slow_noise(rng, 0.04)
    large = signal + rng.normal(0, 0.0115, N)
    cal = np.vstack([small, large])
    ap_ok = np.ones(2, dtype=bool)
    assert rank_apertures(cal, ALL, ap_ok, JD, "p2p") == (0, "p2p")
    assert rank_apertures(cal, ALL, ap_ok, JD, "local") == (1, "local")


def test_local_ignores_a_single_bad_frame():
    rng = np.random.default_rng(3)
    signal = _rotation(10.9)
    a = signal + rng.normal(0, 0.010, N)
    a[60] += 1.0                                  # one frame 1 mag off
    b = signal + rng.normal(0, 0.015, N)
    cal = np.vstack([a, b])
    ap_ok = np.ones(2, dtype=bool)
    assert rank_apertures(cal, ALL, ap_ok, JD, "p2p")[0] == 1
    assert rank_apertures(cal, ALL, ap_ok, JD, "local") == (0, "local")


def test_local_hands_over_to_p2p_on_a_fast_rotator():
    # an 18 min period: the 45 min trend cannot follow it, the residuals are
    # the rotation itself in every aperture and the ranking is noise
    rng = np.random.default_rng(4)
    signal = _rotation(0.3, amp=0.1)
    cal = np.vstack([signal + rng.normal(0, 0.010, N),
                     signal + rng.normal(0, 0.020, N)])
    ap_ok = np.ones(2, dtype=bool)
    assert rank_apertures(cal, ALL, ap_ok, JD, "local") == (0, "p2p")


def test_local_hands_over_to_p2p_when_too_sparse():
    jd = JD[::30]                                 # one point an hour
    rng = np.random.default_rng(5)
    cal = np.vstack([rng.normal(0, 0.03, jd.size), rng.normal(0, 0.01, jd.size)])
    ok = np.ones(jd.size, dtype=bool)
    assert rank_apertures(cal, ok, np.ones(2, bool), jd, "local") == (1, "p2p")


def test_aperture_mask_and_floor_are_respected():
    rng = np.random.default_rng(6)
    cal = np.vstack([rng.normal(0, 0.005, N), rng.normal(0, 0.02, N),
                     rng.normal(0, 0.03, N)])
    ap_ok = np.array([False, True, True])
    for criterion in ("local", "p2p"):
        assert rank_apertures(cal, ALL, ap_ok, JD, criterion)[0] == 1


def test_unknown_criterion_is_refused():
    with pytest.raises(ValueError, match="aperture criterion"):
        rank_apertures(np.zeros((1, N)), ALL, np.ones(1, bool), JD, "bogus")


# --- through the solvers -------------------------------------------------

FRAC = np.array([0.45, 0.80, 0.95])          # light inside each aperture


def _bundle(rng, aperture_scatter):
    """A night where the smallest aperture is the least noisy frame to frame
    but loses a seeing-dependent share of the target's light that the zero
    point (measured on stars of another shape) does not follow."""
    ones = np.ones(N)
    signal = _rotation(10.9)
    flux = 10 ** (-0.4 * (16.0 - 25.0 + signal))
    tgt = FRAC[:, None] * flux[None, :]
    tgt[0] *= 10 ** (-0.4 * _slow_noise(rng, 0.04))
    white = np.array([0.006, 0.0115, 0.016])
    tgt *= 10 ** (-0.4 * rng.normal(0, 1, (3, N)) * white[:, None])
    zp = 25.0 + 2.5 * np.log10(FRAC)[:, None] * ones[None, :]
    n_comp = 6
    comp = (FRAC[:, None, None] * 10 ** (-0.4 * (np.linspace(12, 14, n_comp)
                                                 - 25.0))[None, :, None]
            * 10 ** (-0.4 * rng.normal(0, 0.003, (3, n_comp, N))))
    return Bundle(
        jd=JD, fwhm=3.0 * ones, airmass=1.2 * ones, exptime=60.0 * ones,
        radii_px=np.array([1.5, 3.0, 6.0])[:, None] * ones[None, :], ref_ap=2,
        comp_flux=comp, comp_sky=np.full((n_comp, N), 100.0),
        tgt_flux=tgt, tgt_err=1e-4 * tgt, tgt_sky=100.0 * ones,
        valid=ones.astype(bool), contaminated=np.zeros(N, dtype=bool),
        zp=zp, zp_err=np.full((3, N), 0.01), color_coeff=np.zeros(3),
        target_color=float("nan"), scint=np.zeros(N),
        params=None, aperture_scatter=aperture_scatter,
    )


def test_zeropoint_reports_the_aperture_and_the_criterion():
    rng = np.random.default_rng(7)
    old = solve_zeropoint(_bundle(rng, "p2p"))
    rng = np.random.default_rng(7)
    new = solve_zeropoint(_bundle(rng, "local"))
    assert (old.best_ap, old.extras["aperture_scatter"]) == (0, "p2p")
    assert (new.best_ap, new.extras["aperture_scatter"]) == (1, "local")


def test_broeg_p2p_is_eloys_choice_and_local_ranks_the_differential_curve():
    from eloy import flux as eloy_flux

    rng = np.random.default_rng(8)
    bundle = _bundle(rng, "p2p")
    diffs, _, best, _, chosen_by = broeg_diff(bundle)
    n_comp = bundle.comp_flux.shape[1]
    assert chosen_by == "p2p"
    assert best == eloy_flux.optimal_flux(diffs[:, n_comp], method="stddiff")
    bundle.aperture_scatter = "local"
    *_, best_local, _, chosen_by = broeg_diff(bundle)
    assert (best_local, chosen_by) == (1, "local")
