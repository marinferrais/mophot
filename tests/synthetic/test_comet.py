"""Comet aperture end-to-end (§12.2).

A comet's coma is an *extended* source: the flux inside an aperture depends on
the aperture radius, so an FWHM-scaled aperture that breathes with the seeing
measures a seeing-correlated magnitude. A fixed on-sky aperture (arcsec) holds
the physical radius constant frame to frame and takes that systematic out.

The night injects a broad coma under a strongly varying seeing and a flat
target lightcurve; the fixed-arcsec forced aperture must come back markedly
flatter than the default FWHM ladder, with a physically constant aperture.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from mophot.cli import main
from scene import make_night, write_positions_file

APERTURE_ARCSEC = 12.0         # pixscale is 1"/px -> a 12 px physical aperture


def _config(data, work, comet):
    ladder = ("fixed_aperture_arcsec = [6.0, 9.0, 12.0, 15.0, 18.0]"
              if comet else "")
    force = f"aperture_arcsec = {APERTURE_ARCSEC}" if comet else ""
    return f"""
[paths]
files = '{(data / "synt_*.fits").as_posix()}'
work_dir = "{work}"

[target]
id = "1997 NC1"
positions = '{(data / "positions.ecsv").as_posix()}'

[photometry]
trail = "off"
{ladder}

[calibrate]
method = "broeg"

[lightcurve]
rescale_errors = false
red_noise = false
{force}

[report]
plots = false
video = false
"""


@pytest.fixture(scope="module")
def night(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("comet")
    data = tmp / "data"
    truth = make_night(
        data, n_frames=14, shape=(200, 200), n_stars=14, seed=17,
        target_flux=2.2e5, target_start=(60.0, 70.0), target_step=(1.4, 0.8),
        seeing_amp=0.30, coma_sigma_px=5.0,     # strong seeing + a broad coma
    )
    write_positions_file(truth, data / "positions.ecsv")
    return tmp, data, truth


def _run(tmp, data, name, comet):
    config = tmp / f"{name}.toml"
    config.write_text(_config(data, name, comet), encoding="utf-8")
    assert main(["run", str(config)]) == 0
    return Table.read(tmp / name / "lightcurves/1997_NC1.ecsv",
                      format="ascii.ecsv")


def test_fixed_arcsec_beats_fwhm_ladder_on_a_coma(night):
    tmp, data, truth = night
    ast = _run(tmp, data, "ast", comet=False)     # default FWHM ladder
    com = _run(tmp, data, "comet", comet=True)    # forced fixed-arcsec aperture

    # the seeing genuinely varies (otherwise the test proves nothing)
    assert float(np.std(np.asarray(ast["fwhm"], dtype=float))) > 0.3

    # the FWHM aperture breathes on the sky; the comet aperture is fixed
    assert float(np.std(np.asarray(ast["aperture_arcsec"], dtype=float))) > 0.3
    assert float(np.std(np.asarray(com["aperture_arcsec"], dtype=float))) < 0.05

    # and that constancy flattens the extended-source lightcurve
    ast_scatter = ast.meta["scatter_mmag"]
    com_scatter = com.meta["scatter_mmag"]
    assert com_scatter < 0.6 * ast_scatter, (com_scatter, ast_scatter)

    assert com.meta["method"].startswith("broeg")
    assert com.meta["forced_aperture_arcsec"] == pytest.approx(APERTURE_ARCSEC)
    assert com.meta["best_aperture"] == 2         # the forced 12" rung
    # the forced aperture is honoured on every frame, no scatter search
    med_arcsec = float(np.median(np.asarray(com["aperture_arcsec"], dtype=float)))
    assert med_arcsec == pytest.approx(APERTURE_ARCSEC, abs=0.2)
