"""The control star gets the zero point of the aperture it was measured in.

Zero points are per aperture (catalog minus the comps' instrumental magnitude
in that aperture). A control measured in the reference aperture but given the
target's aperture's zero point is off by the aperture correction between the
two: up to -0.56 mag on the 2P TRAPPIST nights of 2026, where the target's
best aperture (3-6 px) was smaller than the reference one.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mophot.solvers.base import Bundle, control_on_zp, make_control
from mophot.solvers.selfcal import solve as solve_selfcal
from mophot.solvers.zp import solve_zeropoint

N_TIME = 20
REF_AP = 2
FRAC = np.array([0.50, 0.85, 1.00])     # flux captured per aperture (growth curve)
Z = 25.0                                # true zero point (total flux)
CAT_CONTROL = 15.0


def _ladder(m_total):
    """(n_ap, n_time) instrumental magnitudes of a star of total
    instrumental magnitude `m_total` (scalar or (n_time,))."""
    m = np.broadcast_to(np.asarray(m_total, dtype=float), (N_TIME,))
    return m[None, :] - 2.5 * np.log10(FRAC)[:, None]


def _zp():
    """Per-aperture zero points: catalog - m_inst(ap) of any star."""
    seeing = 0.02 * np.sin(np.arange(N_TIME))      # frame-to-frame wobble
    return Z + 2.5 * np.log10(FRAC)[:, None] + seeing[None, :]


def _control(with_ladder=True):
    seeing = 0.02 * np.sin(np.arange(N_TIME))
    ladder = _ladder(CAT_CONTROL - Z - seeing)      # same frames, same wobble
    out = {"m_inst": ladder[REF_AP].copy(), "catalog_mag": CAT_CONTROL,
           "kind": "catalog", "matrix_col": 0}
    if with_ladder:
        out["m_inst_ap"] = ladder
    return out


def _bundle(control, forced_ap):
    seeing = 0.02 * np.sin(np.arange(N_TIME))
    tgt_m = _ladder(16.0 - Z - seeing)
    flux = 10 ** (-0.4 * tgt_m)
    ones = np.ones(N_TIME)
    return Bundle(
        jd=2461000.5 + np.arange(N_TIME) / 100.0, fwhm=3.0 * ones,
        airmass=1.2 * ones, exptime=60.0 * ones,
        radii_px=np.array([2.0, 4.0, 8.0])[:, None] * ones[None, :],
        ref_ap=REF_AP,
        comp_flux=np.empty((3, 0, N_TIME)), comp_sky=np.empty((0, N_TIME)),
        tgt_flux=flux, tgt_err=0.001 * flux, tgt_sky=ones,
        valid=np.ones(N_TIME, bool), contaminated=np.zeros(N_TIME, bool),
        zp=_zp(), zp_err=np.full((3, N_TIME), 0.01),
        color_coeff=np.zeros(3), target_color=float("nan"),
        scint=np.zeros(N_TIME), params=None, forced_ap=forced_ap,
        control=control,
    )


@pytest.mark.parametrize("ap", [0, 1, 2])
def test_control_gets_its_own_aperture_zero_point(ap):
    b = SimpleNamespace(control=_control(), zp=_zp(), ref_ap=REF_AP)
    assert control_on_zp(b, ap) == pytest.approx(np.full(N_TIME, CAT_CONTROL))


@pytest.mark.parametrize("ap", [0, 1, 2])
def test_old_control_tables_pair_with_the_reference_aperture(ap):
    # calib/control.ecsv written before m_inst_ap: reference aperture only
    b = SimpleNamespace(control=_control(with_ladder=False), zp=_zp(),
                        ref_ap=REF_AP)
    assert control_on_zp(b, ap) == pytest.approx(np.full(N_TIME, CAT_CONTROL))


def test_no_control_series():
    assert control_on_zp(SimpleNamespace(control=None, zp=_zp(), ref_ap=0), 0) is None
    b = SimpleNamespace(control={"kind": "catalog"}, zp=_zp(), ref_ap=0)
    assert control_on_zp(b, 0) is None


@pytest.mark.parametrize("with_ladder", [True, False])
def test_zeropoint_control_residual_with_a_small_target_aperture(with_ladder):
    # target pinned to the 50% aperture, reference aperture at 100%: before
    # the fix the control read 2.5 log10(0.5) = -0.75 mag off its catalog value
    curve = solve_zeropoint(_bundle(_control(with_ladder), forced_ap=0))
    assert curve.best_ap == 0
    assert curve.mag[0] == pytest.approx(16.0)
    assert curve.control["kind"] == "catalog"
    assert curve.control["residual_median"] == pytest.approx(0.0, abs=1e-9)
    assert curve.control["rms"] == pytest.approx(0.0, abs=1e-9)


def test_selfcal_control_rms_not_inflated_by_the_aperture_correction():
    # a seeing-dependent aperture correction between the two apertures must
    # not show up as control scatter
    control = _control()
    wobble = 0.05 * np.cos(np.arange(N_TIME))
    control["m_inst_ap"] = control["m_inst_ap"].copy()
    control["m_inst_ap"][0] += wobble                # light lost in a small aperture
    b = _bundle(control, forced_ap=0)
    b.zp = b.zp.copy()
    b.zp[0] -= wobble                                # ... which the zero point absorbs
    curve = solve_selfcal(b)
    assert curve.best_ap == 0
    assert curve.control["rms"] == pytest.approx(0.0, abs=1e-9)


def test_control_robust_rms_is_not_set_by_one_bad_frame():
    # 1998 WT24, TRAPPIST-North 2026-12-15: one frame of the control star
    # 1.8 mag off made the plain rms 325 mmag where the robust one is 19 mmag
    rng = np.random.default_rng(3)
    mag = 16.25 + rng.normal(0.0, 0.020, 200)
    mag[57] += 1.8
    control = make_control(mag, np.ones(mag.size, bool),
                           {"catalog_mag": float("nan")})
    assert control["kind"] == "relative"
    assert control["rms"] > 0.1
    assert control["rms_robust"] == pytest.approx(0.020, rel=0.15)
