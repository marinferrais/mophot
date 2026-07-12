"""Census guards (§4.4): saturated and edge-vignetted comps are excluded.

A star at/above the detector full scale has clipped, non-linear flux — and
when it is saturated in *every* frame it reads as perfectly constant, so
the variability index cannot catch it. The census must drop it on its
night-max peak instead. Likewise a comp near a frame edge (in ANY frame it
is used) sits in vignetting / flat-field residual territory.
"""

from __future__ import annotations

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

from mophot.cli import main
from scene import make_night, write_positions_file

BRIGHT_FLUX = 1.5e6            # peak ~2.3e5 ADU >> 0.8 x 52000 full scale


def test_saturated_comp_is_dropped(tmp_path):
    data = tmp_path / "data"
    truth = make_night(data, n_frames=6, shape=(160, 160), n_stars=12,
                       seed=31, bright_flux=BRIGHT_FLUX)
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp_path / "night.toml"
    config.write_text(f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "work"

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
""", encoding="utf-8")
    assert main(["run", str(config)]) == 0
    work = tmp_path / "work"

    comps = Table.read(work / "calib/comps.ecsv", format="ascii.ecsv")
    bright = SkyCoord(truth.star_radec[0, 0], truth.star_radec[0, 1],
                      unit="deg")
    sep = bright.separation(SkyCoord(
        np.asarray(comps["ra"], dtype=float),
        np.asarray(comps["dec"], dtype=float), unit="deg")).arcsec
    j = int(np.argmin(sep))
    assert sep[j] < 2.0, "the bright star never made the master list"

    # dropped for saturation - not silently, and not as 'variable'
    assert not bool(comps["kept"][j])
    assert str(comps["drop_reason"][j]) == "saturated"
    assert float(comps["peak_max"][j]) > 0.8 * 65535.0     # 16-bit full scale

    # the ensemble carries on without it
    lc = Table.read(work / "lightcurves/1997_NC1.ecsv", format="ascii.ecsv")
    assert np.isfinite(np.asarray(lc["mag"], dtype=float)).sum() >= 5
    assert int(lc.meta["n_comps"]) >= 2


def test_edge_comps_are_dropped(tmp_path):
    """With a wide vignetting margin, comps whose night-min edge distance
    falls inside it are dropped with drop_reason='edge'; the rest survive."""
    data = tmp_path / "data"
    truth = make_night(data, n_frames=6, shape=(160, 160), n_stars=14,
                       seed=19)
    write_positions_file(truth, data / "positions.ecsv")
    config = tmp_path / "night.toml"
    config.write_text(f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "work"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[calibrate]
method = "broeg"
edge_margin_frac = 0.3

[lightcurve]
rescale_errors = false

[report]
plots = false
video = false
""", encoding="utf-8")
    assert main(["run", str(config)]) == 0
    work = tmp_path / "work"

    comps = Table.read(work / "calib/comps.ecsv", format="ascii.ecsv")
    reasons = [str(r) for r in comps["drop_reason"]]
    assert "edge" in reasons                       # the outer ring is culled
    kept = np.asarray(comps["kept"], bool)
    edge_min = np.asarray(comps["edge_min_px"], dtype=float)
    assert kept.any()
    # every kept comp stayed clear of the margin in EVERY frame
    assert np.nanmin(edge_min[kept]) >= 0.3 * 160
    # every 'edge' drop was genuinely inside it at least once
    inside = np.array([r == "edge" for r in reasons])
    assert np.nanmax(edge_min[inside]) < 0.3 * 160

    lc = Table.read(work / "lightcurves/1997_NC1.ecsv", format="ascii.ecsv")
    assert np.isfinite(np.asarray(lc["mag"], dtype=float)).sum() >= 5
