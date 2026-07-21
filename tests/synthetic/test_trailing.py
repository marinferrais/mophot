"""The trailing diagnostic in ingest (DESIGN.md §12.2, phase 1).

The pipeline records per-frame field-star elongation in `frames.ecsv`
(`star_trail_px`, `elong_pa`, `elong_coh`). It is the signal that tells
*who* is trailed: sidereal tracking leaves the stars round (the target
trails); non-sidereal tracking trails the stars along the target's motion
axis (the target is round). Phase 1 only exposes it; the aperture decision
still keys off the ephemeris.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.table import Table

from mophot.cli import main
from scene import make_night, write_positions_file

STEP = (10.0, 4.0)             # target sky motion; trail axis PA = atan2(4, 10)


def _config(data, work):
    return f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "{work}"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[photometry]
trail_min_stars = 8          # the test scenes are small (16 stars)

[calibrate]
method = "broeg"

[lightcurve]
rescale_errors = false

[report]
plots = false
video = false
"""


def _run(tmp, name, **scene_kw):
    data = tmp / f"{name}_data"
    truth = make_night(data, n_frames=8, shape=(220, 220), n_stars=16, seed=7,
                       target_start=(40.0, 45.0), target_step=STEP,
                       exptime=165.0, cadence_s=180.0, **scene_kw)
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp / f"{name}.toml"
    config.write_text(_config(data, name), encoding="utf-8")
    assert main(["run", str(config)]) == 0
    frames = Table.read(tmp / name / "frames.ecsv", format="ascii.ecsv")
    manifest = json.loads((tmp / name / "manifest.json").read_text())
    good = ~np.asarray(frames["rejected"])
    return config, tmp / name, frames[good], manifest


def _aperture_kinds(work, set_args=None):
    if set_args:                                   # re-photometer with an override
        assert main(["run", str(work[0]), "--from", "photometry",
                     *set_args]) == 0
        work = work[1]
    t = Table.read(work / "phot/targets.ecsv", format="ascii.ecsv")
    t = t[(np.asarray(t["target"]) == "1997_NC1") & np.asarray(t["valid"], bool)]
    return [str(k) for k in t["aperture_kind"]]


def test_nonsidereal_stars_are_flagged_trailed(tmp_path):
    _, _, frames, manifest = _run(tmp_path, "nonsid", star_trail_substeps=25)

    trail = np.asarray(frames["star_trail_px"], dtype=float)
    coh = np.asarray(frames["elong_coh"], dtype=float)
    pa = np.asarray(frames["elong_pa"], dtype=float)

    # the stars are visibly, coherently elongated
    open_shutter = 165.0 / 180.0
    expected_len = np.hypot(*STEP) * open_shutter          # ~10.5 px
    assert np.median(trail) > 0.4 * expected_len
    assert np.median(coh) > 0.85
    # along the target's motion axis (folded to [0, 180))
    expected_pa = np.degrees(np.arctan2(STEP[1], STEP[0]))
    dpa = (np.median(pa) - expected_pa + 90) % 180 - 90
    assert abs(dpa) < 12.0

    # surfaced in the ingest metrics for `mophot status`
    m = manifest["steps"]["ingest"]["metrics"]
    assert m["median_star_trail_px"] > 0.4 * expected_len
    assert m["median_elong_coh"] > 0.85


def test_sidereal_field_reads_round(tmp_path):
    _, _, frames, manifest = _run(tmp_path, "sid")      # round target, round stars
    trail = np.asarray(frames["star_trail_px"], dtype=float)
    # round stars: the LENGTH is the discriminant (coherence can be non-zero
    # from pixel-grid elongation, so we do not assert on it here)
    assert np.median(trail) < 1.5
    assert manifest["steps"]["ingest"]["metrics"]["median_star_trail_px"] < 1.5


def test_columns_present_and_finite(tmp_path):
    _, _, frames, _ = _run(tmp_path, "cols")
    for col in ("star_trail_px", "elong_pa", "elong_coh"):
        assert col in frames.colnames
        assert np.isfinite(np.asarray(frames[col], dtype=float)).all(), col


# -- phase 2: the aperture decision keys off who is trailed --------------------

def test_sidereal_trailed_target_gets_capsule(tmp_path):
    """Sidereal tracking: the target trails, the stars are round -> capsule."""
    config, work, _, manifest = _run(tmp_path, "sidcap", trail_substeps=25)
    assert manifest["tracking"]["1997_NC1"]["mode"] == "sidereal"
    assert manifest["steps"]["photometry"]["metrics"]["n_round_targets"] == 0
    kinds = _aperture_kinds(work)
    assert kinds.count("capsule") > 0.7 * len(kinds), kinds


def test_nonsidereal_round_target_gets_circle(tmp_path):
    """Target-tracked: the stars trail, the target is round -> circle, even
    though the ephemeris predicts a long trail (which blindly gave a capsule
    before). This is the phase-2 fix."""
    config, work, _, manifest = _run(tmp_path, "nscirc", star_trail_substeps=25)
    tr = manifest["tracking"]["1997_NC1"]
    assert tr["mode"] == "nonsidereal", tr
    assert manifest["steps"]["photometry"]["metrics"]["n_round_targets"] == 1
    # the ephemeris trail is genuinely long, so blind auto would have capsuled
    assert tr["ephem_trail_px"] > 3.0
    kinds = _aperture_kinds(work)
    assert set(kinds) == {"circle"}, kinds


def test_on_forces_capsule_over_the_shape(tmp_path):
    config, work, _, _ = _run(tmp_path, "onforce", star_trail_substeps=25)
    kinds = _aperture_kinds((config, work), set_args=["--set", "photometry.trail=on"])
    assert kinds.count("capsule") > 0.7 * len(kinds), kinds


def test_off_forces_circle(tmp_path):
    config, work, _, _ = _run(tmp_path, "offforce", trail_substeps=25)
    kinds = _aperture_kinds((config, work), set_args=["--set", "photometry.trail=off"])
    assert set(kinds) == {"circle"}, kinds


# -- comparison stars follow the field: capsules when the field is trailed -----

def _comp_trail(work):
    with np.load(work / "phot/sources.npz") as z:
        return np.array([float(z[k]) for k in z.files
                         if k.endswith("_comp_trail")])


def test_nonsidereal_comps_measured_as_capsules(tmp_path):
    """Target-tracked: the field stars trail, so the comparison stars are
    measured in stadium apertures (comp_trail_len > 0 in sources.npz) of the
    same length the mount imposed — the ephemeris trail."""
    _, work, _, manifest = _run(tmp_path, "nscomp", star_trail_substeps=25)
    assert manifest["tracking"]["1997_NC1"]["mode"] == "nonsidereal"
    ct = _comp_trail(work)
    assert (ct > 0).all(), ct
    assert np.median(ct) == pytest.approx(
        manifest["tracking"]["1997_NC1"]["ephem_trail_px"], rel=0.15)


def test_sidereal_comps_stay_circular(tmp_path):
    """Sidereal: the stars are round, so the comps keep circular apertures
    (comp_trail_len == 0) even though the target itself trails."""
    _, work, _, manifest = _run(tmp_path, "sidcomp", trail_substeps=25)
    assert manifest["tracking"]["1997_NC1"]["mode"] == "sidereal"
    assert (_comp_trail(work) == 0).all()
