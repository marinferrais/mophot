"""The method matrix on a tracked field, against injected truth.

Steps 1-3 run once (broeg); each catalog method re-runs from `calibrate`
with the reference catalog stubbed to the scene's own star truth (known
zero point 25.0), so absolute recovery is asserted offline.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from astropy.table import Table

import mophot.steps.calibrate as calibrate_step
from mophot.cli import main
from scene import make_night, scene_catalog, write_positions_file

ZP_TRUE = 25.0


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("methods")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=12, n_stars=11, seed=11,
        target_amp=0.12, target_period_frames=5.0,
        variable_star=True, variable_amp=0.10,
        transparency_amp=0.06,
    )
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp / "night.toml"
    config.write_text(
        f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "work"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[photometry]
relative_radii = {{ start = 0.8, stop = 4.0, n = 10 }}

[calibrate]
method = "broeg"

[lightcurve]
rescale_errors = false

[report]
plots = false
video = false
""",
        encoding="utf-8",
    )
    assert main(["run", str(config)]) == 0        # steps 1-3 + broeg
    return config, tmp / "work", truth


def run_method(config, method, monkeypatch, truth):
    monkeypatch.setattr(calibrate_step, "_fetch_catalog",
                        lambda ctx, per_frame, band: scene_catalog(truth, ZP_TRUE))
    assert main(["run", str(config), "--set", f"calibrate.method={method}",
                 "--from", "calibrate"]) == 0


def read_curve(work, slug="1997_NC1"):
    lc = Table.read(work / f"lightcurves/{slug}.ecsv", format="ascii.ecsv")
    good = np.asarray(lc["flag_bits"], dtype=int) & 3 == 0   # INVALID|CONTAMINATED
    return lc, good


def test_zeropoint_recovers_absolute_magnitudes(night, monkeypatch):
    config, work, truth = night
    run_method(config, "zeropoint", monkeypatch, truth)
    lc, good = read_curve(work)
    assert lc.meta["method"] == "zeropoint"
    assert lc.meta["calibrated"] is True

    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_abs(ZP_TRUE)[good]
    assert recovered == pytest.approx(injected, abs=0.05)
    assert float(np.std(recovered - injected)) < 0.02
    # per-frame ZPs are real and small-errored
    zp_err = np.asarray(lc["zp_err"], dtype=float)[good]
    assert np.isfinite(zp_err).all()
    assert np.nanmedian(zp_err) < 0.05
    # zp_ref: the same frames' zero point in the reference aperture, as the
    # calibrate step tabulates it, whatever aperture is reported
    zps = Table.read(work / "calib/zeropoints.ecsv", format="ascii.ecsv")
    assert np.asarray(lc["zp_ref"], dtype=float) == pytest.approx(
        np.asarray(zps["zp"], dtype=float), nan_ok=True)
    assert isinstance(lc.meta["ref_aperture"], int)
    # the catalog control star closes the loop on the catalog system
    assert lc.meta["control_kind"] == "catalog"
    assert abs(lc.meta["control_residual_mmag"]) < 30
    assert lc.meta["control_rms_mmag"] < 40
    assert lc.meta["control_rms_robust_mmag"] < 40


def test_control_star_measured_in_the_target_aperture(night, monkeypatch):
    # target pinned to the smallest rung (0.8 FWHM), reference aperture at
    # 1.5 FWHM: the control must get the small aperture's zero point for the
    # small-aperture measurement, not the reference one's (before the fix it
    # read the aperture correction between the two)
    config, work, truth = night
    monkeypatch.setattr(calibrate_step, "_fetch_catalog",
                        lambda ctx, per_frame, band: scene_catalog(truth, ZP_TRUE))
    assert main(["run", str(config), "--set", "calibrate.method=zeropoint",
                 "--set", "lightcurve.aperture_arcsec=0.01",
                 "--from", "calibrate"]) == 0
    lc, _ = read_curve(work)
    assert lc.meta["best_aperture"] == 0
    assert lc.meta["control_kind"] == "catalog"
    assert abs(lc.meta["control_residual_mmag"]) < 30
    assert lc.meta["control_rms_mmag"] < 40
    # calibrate keeps the control in every aperture; m_inst is the reference one
    ctrl = Table.read(work / "calib/control.ecsv", format="ascii.ecsv")
    per_ap = np.asarray(ctrl["m_inst_ap"], dtype=float)
    with np.load(work / "calib/matrix.npz") as npz:
        ref_ap, n_ap = int(npz["ref_ap"]), npz["zp"].shape[0]
    assert per_ap.shape == (len(ctrl), n_ap)
    np.testing.assert_allclose(per_ap[:, ref_ap], np.asarray(ctrl["m_inst"], float))


def test_broeg_zp_anchors_the_differential_curve(night, monkeypatch):
    config, work, truth = night
    run_method(config, "broeg_zp", monkeypatch, truth)
    lc, good = read_curve(work)
    assert lc.meta["method"].startswith("broeg_zp")
    assert lc.meta["calibrated"] is True

    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_abs(ZP_TRUE)[good]
    # absolute level from the single anchor, shape from the Broeg curve
    assert float(np.median(recovered - injected)) == pytest.approx(0.0, abs=0.03)
    assert float(np.std(recovered - injected)) < 0.02
    err_abs = np.asarray(lc["err_abs"], dtype=float)[good]
    assert np.isfinite(err_abs).all()
    assert "zp_single" in lc.meta
    assert lc.meta["zp_single"] == pytest.approx(
        float(np.median(injected - (recovered - lc.meta["zp_single"]))), abs=0.05)


def test_selfcal_recovers_the_relative_curve(night, monkeypatch):
    config, work, truth = night
    run_method(config, "selfcal", monkeypatch, truth)
    lc, good = read_curve(work)
    assert lc.meta["method"] == "selfcal/ubercal"
    assert lc.meta["calibrated"] is False

    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_rel()[good]
    recovered -= np.median(recovered)
    injected -= np.median(injected)
    assert float(np.std(recovered - injected)) < 0.02
    # relative reduction: err_abs stays empty
    assert not np.isfinite(np.asarray(lc["err_abs"], dtype=float)).any()
    assert lc.meta["control_kind"] == "relative"
    assert lc.meta["control_rms_mmag"] < 40



def test_selfcal_zp_anchors_the_self_calibrated_curve(night, monkeypatch):
    config, work, truth = night
    run_method(config, "selfcal_zp", monkeypatch, truth)
    lc, good = read_curve(work)
    assert lc.meta["method"] == "selfcal_zp/ubercal"
    assert lc.meta["calibrated"] is True

    recovered = np.asarray(lc["mag"], dtype=float)[good]
    injected = truth.target_mag_abs(ZP_TRUE)[good]
    assert float(np.median(recovered - injected)) == pytest.approx(0.0, abs=0.03)
    assert float(np.std(recovered - injected)) < 0.02
    # one catalog level for the night, with its error as err_abs
    err_abs = np.asarray(lc["err_abs"], dtype=float)[good]
    assert np.isfinite(err_abs).all() and np.ptp(err_abs) == 0
    assert err_abs[0] == pytest.approx(lc.meta["zp_single_err"], abs=1e-4)
    # the per-frame catalog zero points agree with the self-calibrated ones
    check = np.asarray(lc["zp_check"], dtype=float)[good]
    assert np.isfinite(check).all()
    assert abs(lc.meta["zp_check_median_mmag"]) < 20
    assert lc.meta["zp_check_rms_mmag"] < 30
    assert lc.meta["zp_check_n_disagree"] == 0
    assert not (np.asarray(lc["flag_bits"], dtype=int) & 512).any()
    zp = Table.read(work / "calib/zeropoints.ecsv", format="ascii.ecsv")
    assert {"zp_anchor", "zp_catalog", "n_catalog"} <= set(zp.colnames)
    # the control star has a catalog magnitude, like zeropoint's
    assert lc.meta["control_kind"] == "catalog"
    assert abs(lc.meta["control_residual_mmag"]) < 30


def test_broeg_control_star_and_flags(night):
    config, work, truth = night
    # re-run broeg to leave the work dir in the broeg state
    assert main(["run", str(config), "--set", "calibrate.method=broeg",
                 "--from", "calibrate"]) == 0
    lc, good = read_curve(work)
    assert lc.meta["control_kind"] == "relative"
    assert lc.meta["control_rms_mmag"] < 40

    ctrl = Table.read(work / "lightcurves/1997_NC1.control.ecsv",
                      format="ascii.ecsv")
    assert len(ctrl) >= 10
    assert ctrl.meta["rms"] < 0.04
    assert ctrl.meta["rms_robust"] < 0.04

    manifest = json.loads((work / "manifest.json").read_text())
    assert "1997_NC1" in manifest["control"]

    flags = [str(f) for f in lc["flags"]]      # masked ("" in ECSV) -> "--"
    bits = np.asarray(lc["flag_bits"], dtype=int)
    empty = [f in ("", "--") for f in flags]
    assert all(e or ";" in f or f.isupper() for f, e in zip(flags, empty))
    assert (bits[np.array(empty)] == 0).all()


def test_the_aperture_criterion_is_recorded_and_checked(night, caplog):
    # 12 frames of a 15 min rotation: too fast for the 45 min local trend,
    # so the frame-to-frame scatter decides, and the metadata and log say so
    config, work, _ = night
    assert main(["run", str(config), "--set", "calibrate.method=broeg",
                 "--from", "calibrate"]) == 0
    lc, _ = read_curve(work)
    assert lc.meta["aperture_scatter"] == "p2p"
    assert "aperture_window_min" not in lc.meta
    assert "too fast or too sparse for the local window" in caplog.text
    assert main(["run", str(config), "--set", "calibrate.method=broeg",
                 "--set", "lightcurve.aperture_scatter=bogus",
                 "--from", "lightcurve"]) == 1


def test_the_errors_are_rescaled_by_the_recorded_noise_ratio(night, caplog):
    # this night's config leaves the errors alone (12 frames of a 15 min
    # rotation read as noise frame to frame), but still reports the ratio
    config, work, _ = night
    broeg = ["run", str(config), "--set", "calibrate.method=broeg"]
    assert main([*broeg, "--from", "calibrate"]) == 0
    lc, good = read_curve(work)
    assert lc.meta["rescaled"] is False
    ratio = lc.meta["noise_ratio"]
    assert ratio > 0
    assert lc.meta["scatter_robust_mmag"] > 0
    assert "(errors rescaled)" not in caplog.text
    err = np.asarray(lc["err_pho"], dtype=float)[good]

    assert main([*broeg, "--set", "lightcurve.rescale_errors=true",
                 "--from", "lightcurve"]) == 0
    scaled, _ = read_curve(work)
    assert scaled.meta["rescaled"] is True
    assert scaled.meta["noise_ratio"] == ratio
    assert "(errors rescaled)" in caplog.text
    assert np.asarray(scaled["err_pho"], dtype=float)[good] == \
        pytest.approx(err * ratio, rel=2e-3)
    # leave the night as the other tests expect it
    assert main([*broeg, "--from", "lightcurve"]) == 0


def test_exports_are_written_and_parse(night):
    config, work, truth = night
    lc, good = read_curve(work)

    def deliverable(pattern):
        hits = list((work / "lightcurves").glob(pattern))
        assert len(hits) == 1, (pattern, hits)
        return hits[0]

    rst = Table.read(deliverable("1997_NC1_*.rst"), format="ascii.rst")
    assert list(rst.colnames) == ["targetname", "epoch", "mag", "err_abs",
                                  "err_pho", "filter", "band", "texp",
                                  "observatory"]
    assert len(rst) == int(good.sum())
    assert set(rst["observatory"]) == {"I40"}

    alcdef = deliverable("1997_NC1_*_alcdef.txt").read_text()
    assert alcdef.startswith("STARTMETADATA")
    assert "ENDDATA" in alcdef
    assert alcdef.count("DATA=") == int(good.sum())
    assert "DIFFERMAGS=TRUE" in alcdef          # broeg is relative

    with np.load(deliverable("1997_NC1_*.npz")) as npz:
        assert npz["time"].shape == (12,)
        assert npz["binned_time"].size >= 1
        assert int(npz["best_aperture"]) >= 0


def test_wcs_offset_from_the_catalog_is_named(night, monkeypatch):
    # every frame's WCS 12" off the catalog (> the 2.5 px match tolerance):
    # calibrate must say so, in pixels, instead of "too few catalog matches?"
    config, work, truth = night

    def shifted(ctx, per_frame, band):
        cat = scene_catalog(truth, ZP_TRUE)
        cat["dec"] = cat["dec"] + 12.0 / 3600.0
        return cat

    monkeypatch.setattr(calibrate_step, "_fetch_catalog", shifted)
    assert main(["run", str(config), "--set", "calibrate.method=broeg_zp",
                 "--from", "calibrate"]) == 1
    log = (work / "mophot.log").read_text()
    run_log = log[log.rindex("==== calibrate"):]
    assert "The frames' WCS is off from the SyntheticTruth catalog in 12/12" in run_log
    assert "as if CRPIX were off by (+0.0, +12.0) px" in run_log
    assert re.search("zero-point fit failed on \\(almost\\) every frame: the "
                     "frames' WCS is off from the SyntheticTruth catalog by "
                     "1[12]\\.[0-9]", run_log)
    assert "too few catalog matches" not in run_log
