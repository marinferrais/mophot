"""SkyBoT / VSX bonus-target discovery (§4.2), network stubbed to truth.

The scene carries a variable star and the moving primary. A fake VSX
answer points at the variable star; a fake SkyBoT answer names a second
mover whose Horizons track is stubbed from the injected truth. The
pipeline must measure both as bonus targets — lightcurves, control QC —
without exports (config targets only) and without polluting the ensemble.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from astropy.table import Table

import mophot.ephemeris as eph_mod
import mophot.steps.track as track_step
from mophot.cli import main
from scene import make_night, write_positions_file


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bonus")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=10, n_stars=11, seed=31,
        target_amp=0.10, target_period_frames=5.0,
        variable_star=True, variable_amp=0.12, variable_period_frames=4.0,
        transparency_amp=0.05,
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

[track]
skybot = true
vsx = true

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
    return config, tmp / "work", truth


def fake_discovery(truth, monkeypatch):
    """VSX finds the variable star; SkyBoT finds the primary again (a
    duplicate, must be skipped) plus nothing new — and one bogus faint
    mover above the magnitude limit that never survives the cut."""
    def fake_vsx(center, radius_deg, maglimit=17.0, cache_dir=None):
        return Table({
            "name": ["V0533 Her"],
            "ra": [truth.variable_radec[0]],
            "dec": [truth.variable_radec[1]],
            "mag": [12.5],
        })

    def fake_skybot(center, radius_deg, epoch_jd, observatory,
                    maglimit=20.0, cache_dir=None):
        mid = len(truth.jd_mid) // 2
        out = Table({
            # the configured primary re-discovered -> deduped by position
            "name": ["1997 NC1"],
            "ra": [truth.target_radec[mid, 0]],
            "dec": [truth.target_radec[mid, 1]],
            "mag": [16.0],
        })
        return out[np.asarray(out["mag"], dtype=float) <= maglimit]

    monkeypatch.setattr(track_step, "vsx_variables", fake_vsx)
    monkeypatch.setattr(track_step, "skybot_movers", fake_skybot)


def test_bonus_targets_measured(night, monkeypatch):
    config, work, truth = night
    fake_discovery(truth, monkeypatch)
    assert main(["run", str(config)]) == 0

    manifest = json.loads((work / "manifest.json").read_text())
    targets = manifest["targets"]
    assert targets["1997_NC1"] == {"origin": "config", "id": "1997 NC1"}
    assert targets["V0533_Her"] == {"origin": "vsx", "id": "V0533 Her"}
    assert len(targets) == 2                   # the SkyBoT duplicate was skipped
    assert manifest["steps"]["track"]["metrics"]["n_bonus"] == 1

    # the discovered variable is measured and recovered
    lc = Table.read(work / "lightcurves/V0533_Her.ecsv", format="ascii.ecsv")
    assert lc.meta["origin"] == "vsx"
    good = (np.asarray(lc["flag_bits"], dtype=int) & 3 == 0) \
        & np.isfinite(np.asarray(lc["mag"], dtype=float))
    recovered = np.asarray(lc["mag"], dtype=float)[good]
    recovered -= np.median(recovered)
    injected = truth.variable_mag_rel()[good]
    injected -= np.median(injected)
    assert float(np.std(recovered - injected)) < 0.02

    # bonus targets get no exports; the config target keeps them
    # (night-stem named: <id>_<IAU code>_<date>_<filter>.rst)
    assert not list((work / "lightcurves").glob("V0533_Her_*.rst"))
    assert list((work / "lightcurves").glob("1997_NC1_*.rst"))
    # and the discovered star cannot sit in the ensemble (near_target)
    comps = Table.read(work / "calib/comps.ecsv", format="ascii.ecsv")
    kept = comps[np.asarray(comps["kept"], dtype=bool)]
    d = np.hypot(np.asarray(kept["ra"], float) - truth.variable_radec[0],
                 np.asarray(kept["dec"], float) - truth.variable_radec[1])
    assert (d * 3600 > 5).all()


def test_discovery_disabled_leaves_config_targets_only(night, monkeypatch):
    config, work, truth = night
    fake_discovery(truth, monkeypatch)
    assert main(["run", str(config), "--set", "track.skybot=false",
                 "--set", "track.vsx=false", "--from", "track"]) == 0
    manifest = json.loads((work / "manifest.json").read_text())
    assert list(manifest["targets"]) == ["1997_NC1"]
