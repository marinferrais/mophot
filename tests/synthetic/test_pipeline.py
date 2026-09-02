"""Pipeline machinery on the synthetic night: run, resume, staleness, status.

Science recovery is asserted in test_endtoend.py; here the subject is the
step runner — products, manifest records, staleness cascades, the CLI.
"""

from __future__ import annotations

import json

from mophot.cli import main

ALL_STEPS = ("ingest", "track", "subtract", "photometry", "calibrate",
             "lightcurve", "report")

PRODUCTS = (
    "frames.ecsv",
    "track.ecsv",
    "phot/targets.ecsv",
    "phot/sources.npz",
    "calib/zeropoints.ecsv",
    "calib/comps.ecsv",
    "calib/catalog.ecsv",
    "calib/matrix.npz",
    "calib/control.ecsv",
    "lightcurves/1997_NC1.ecsv",
    "lightcurves/1997_NC1.control.ecsv",
    "report/summary.txt",
)


def read_manifest(work_dir):
    return json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))


def test_run_end_to_end(toy_night, work_dir):
    assert main(["run", str(toy_night)]) == 0

    manifest = read_manifest(work_dir)
    assert manifest["target"] == "1997 NC1"
    assert manifest["observatory"] == "I40"          # TELESCOP=TRAPPIST alias
    assert manifest["targets"] == {"1997_NC1": {"origin": "config",
                                                "id": "1997 NC1"}}
    assert manifest["instrument"]["gain"] == 1.1
    assert set(manifest["steps"]) == set(ALL_STEPS)
    for name in ALL_STEPS:
        record = manifest["steps"][name]
        assert record["status"] == "done"
        assert record["config_hash"]
        assert record["metrics"]

    for rel in PRODUCTS:
        assert (work_dir / rel).exists(), rel
    assert (work_dir / "mophot.log").exists()
    assert (work_dir / "night.toml.resolved").exists()

    # the terminal deliverables carry the night stem
    # <id>_<IAU code>_<YYYY-MM-DD>_<filter> (runtime-named, recorded in the
    # manifest); the date is the night's START even after-midnight UT
    import re
    stem = manifest["steps"]["lightcurve"]["metrics"]["1997_NC1_exports"]
    assert re.fullmatch(r"1997_NC1_I40_\d{4}-\d{2}-\d{2}_R", stem), stem
    for suffix in (".rst", "_alcdef.txt", ".npz"):
        assert (work_dir / "lightcurves" / f"{stem}{suffix}").exists(), suffix

    assert manifest["steps"]["ingest"]["metrics"]["n_frames"] == 5
    assert manifest["steps"]["ingest"]["metrics"]["n_rejected"] == 0
    assert manifest["steps"]["photometry"]["metrics"]["n_apertures"] == 8
    assert manifest["steps"]["calibrate"]["metrics"]["n_comps"] >= 5
    summary = (work_dir / "report/summary.txt").read_text(encoding="utf-8")
    assert "lightcurve" in summary


def test_rerun_skips_fresh_steps(toy_night, work_dir):
    assert main(["run", str(toy_night)]) == 0
    before = read_manifest(work_dir)["steps"]

    assert main(["run", str(toy_night)]) == 0
    after = read_manifest(work_dir)["steps"]
    # fresh steps are not re-executed: their records are byte-identical
    assert after == before


def test_config_change_reruns_downstream_only(toy_night, work_dir):
    assert main(["run", str(toy_night)]) == 0
    before = read_manifest(work_dir)["steps"]

    assert main(["run", str(toy_night),
                 "--set", "calibrate.reject_variable_comps=false"]) == 0
    after = read_manifest(work_dir)["steps"]

    for untouched in ("ingest", "track", "photometry"):
        assert after[untouched] == before[untouched]
    for rerun in ("calibrate", "lightcurve", "report"):
        assert after[rerun]["finished"] != before[rerun]["finished"]


def test_from_step_forces_and_cascades(toy_night, work_dir):
    assert main(["run", str(toy_night)]) == 0
    before = read_manifest(work_dir)["steps"]

    assert main(["run", str(toy_night), "--from", "lightcurve"]) == 0
    after = read_manifest(work_dir)["steps"]

    for untouched in ("ingest", "track", "photometry", "calibrate"):
        assert after[untouched] == before[untouched]
    for rerun in ("lightcurve", "report"):
        assert after[rerun]["finished"] != before[rerun]["finished"]


def test_single_step_subcommand(toy_night, work_dir):
    assert main(["ingest", str(toy_night)]) == 0
    manifest = read_manifest(work_dir)
    assert manifest["steps"]["ingest"]["status"] == "done"
    assert "track" not in manifest["steps"]


def test_step_without_upstream_fails_cleanly(toy_night, work_dir, capsys):
    assert main(["calibrate", str(toy_night)]) == 1
    err = capsys.readouterr().err
    assert "needs 'photometry'" in err
    assert not (work_dir / "calib").exists()


def test_failed_step_recorded(toy_night, work_dir):
    # break the input: no files match -> ingest raises StepError
    broken = toy_night.parent / "broken.toml"
    broken.write_text(
        toy_night.read_text(encoding="utf-8").replace("synt_*", "nope_*"),
        encoding="utf-8",
    )
    assert main(["run", str(broken)]) == 1
    manifest = read_manifest(work_dir)
    assert manifest["steps"]["ingest"]["status"] == "failed"
    assert "no files match" in manifest["steps"]["ingest"]["error"]


def test_all_rejected_still_writes_frames_table(toy_night, work_dir):
    """When every frame is rejected, ingest fails — but it must still write
    frames.ecsv, because the error tells the user to read its reject_reason
    column. An impossible min_stars rejects all five frames. The step still
    records status 'failed', so this write never marks ingest fresh."""
    from astropy.table import Table

    assert main(["ingest", str(toy_night),
                 "--set", "ingest.min_stars=100000"]) == 1

    manifest = read_manifest(work_dir)
    assert manifest["steps"]["ingest"]["status"] == "failed"
    assert "every frame was rejected" in manifest["steps"]["ingest"]["error"]

    frames_path = work_dir / "frames.ecsv"
    assert frames_path.exists()
    frames = Table.read(frames_path, format="ascii.ecsv")
    assert len(frames) == 5
    assert bool(frames["rejected"].all())
    assert set(frames["reject_reason"]) == {"too_few_stars"}


def test_unknown_method_fails_loudly(toy_night, work_dir):
    assert main(["run", str(toy_night), "--set", "calibrate.method=aij"]) == 1
    manifest = read_manifest(work_dir)
    assert manifest["steps"]["calibrate"]["status"] == "failed"
    assert "unknown calibrate method" in manifest["steps"]["calibrate"]["error"]


def test_status_command(toy_night, work_dir, capsys):
    assert main(["run", str(toy_night)]) == 0
    capsys.readouterr()

    assert main(["status", str(work_dir)]) == 0
    out = capsys.readouterr().out
    for name in ALL_STEPS:
        assert name in out
    assert "1997 NC1" in out

    # status also accepts the config file
    assert main(["status", str(toy_night)]) == 0
    assert "done" in capsys.readouterr().out


def test_status_before_any_run(tmp_path, capsys):
    assert main(["status", str(tmp_path)]) == 1
    assert "nothing has run yet" in capsys.readouterr().err


def test_init_config(tmp_path):
    target = tmp_path / "night.toml"
    assert main(["init-config", str(target)]) == 0
    assert target.exists()
    assert main(["init-config", str(target)]) == 1  # refuses to overwrite


def test_video_requires_pipeline_products(toy_night, capsys):
    # plots/video are the report step re-run; without upstream products
    # they fail with the usual missing-dependency message
    assert main(["video", str(toy_night)]) == 1
    assert "needs 'lightcurve'" in capsys.readouterr().err


def test_ingest_reads_platesolve_provenance(toy_scene, work_dir):
    """Frames stamped by phot_calib at solve time (PLTSOLVD / WCSRMS /
    WCSNMTCH) carry their astrometric QC into frames.ecsv and the ingest
    metrics — the phot_calib hand-off contract. Unstamped
    frames keep the 'unknown' defaults, so mixed nights work."""
    import numpy as np
    from astropy.io import fits
    from astropy.table import Table

    config, _ = toy_scene
    frame_files = sorted((config.parent / "data").glob("*.fits"))
    assert len(frame_files) == 5
    for f in frame_files[:3]:  # stamp only some: a mixed night must work
        fits.setval(f, "PLTSOLVD", value=True)
        fits.setval(f, "WCSRMS", value=0.21)
        fits.setval(f, "WCSNMTCH", value=17)

    assert main(["ingest", str(config)]) == 0

    frames = Table.read(work_dir / "frames.ecsv", format="ascii.ecsv")
    solved = np.asarray(frames["plate_solved"], dtype=bool)
    assert int(solved.sum()) == 3
    assert np.allclose(frames["wcs_rms_arcsec"][solved], 0.21)
    assert all(frames["wcs_nmatch"][solved] == 17)
    # unstamped frames say "unknown", not zero
    assert np.all(np.isnan(np.asarray(frames["wcs_rms_arcsec"][~solved], dtype=float)))
    assert all(frames["wcs_nmatch"][~solved] == -1)

    metrics = read_manifest(work_dir)["steps"]["ingest"]["metrics"]
    assert metrics["n_platesolved"] == 3
    assert metrics["median_wcs_rms_arcsec"] == 0.21
