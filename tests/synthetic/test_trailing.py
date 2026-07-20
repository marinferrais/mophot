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
    return frames[good], manifest


def test_nonsidereal_stars_are_flagged_trailed(tmp_path):
    frames, manifest = _run(tmp_path, "nonsid", star_trail_substeps=25)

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
    frames, manifest = _run(tmp_path, "sid")            # target trails, stars round
    trail = np.asarray(frames["star_trail_px"], dtype=float)
    # round stars: the LENGTH is the discriminant (coherence can be non-zero
    # from pixel-grid elongation, so we do not assert on it here)
    assert np.median(trail) < 1.5
    assert manifest["steps"]["ingest"]["metrics"]["median_star_trail_px"] < 1.5


def test_columns_present_and_finite(tmp_path):
    frames, _ = _run(tmp_path, "cols")
    for col in ("star_trail_px", "elong_pa", "elong_coh"):
        assert col in frames.colnames
        assert np.isfinite(np.asarray(frames[col], dtype=float)).all(), col
