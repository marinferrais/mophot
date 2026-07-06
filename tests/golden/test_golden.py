"""Golden-dataset regression (DESIGN.md §14): opt-in, real nights.

Point ``MOPHOT_GOLDEN`` at a directory of ``*.toml`` specs — one per night
(Nysa, 1997 NC1, 10P, Anteros, Sisyphus, Proserpina, ...):

    [run]
    config = "nysa_20230815/night.toml"   # relative to the golden dir
    # method = "zeropoint"                # optional calibrate.method override

    [expect]                              # all keys optional
    scatter_mmag_max = 8.0                # primary-target scatter ceiling
    n_points_min = 300                    # clean points floor
    n_comps_min = 10
    median_zp_err_max = 0.04              # mag (catalog methods)
    control_rms_mmag_max = 15.0

The pipeline runs for real (network allowed; caches make re-runs offline)
and the manifest's headline metrics are compared to the recorded values —
catching regressions the synthetic scenes cannot.
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import pytest

GOLDEN = os.environ.get("MOPHOT_GOLDEN")

pytestmark = pytest.mark.skipif(
    not GOLDEN, reason="set MOPHOT_GOLDEN to the golden-datasets directory")


def _specs():
    if not GOLDEN:
        return []
    return sorted(Path(GOLDEN).glob("*.toml"))


@pytest.mark.parametrize("spec_path", _specs(), ids=lambda p: p.stem)
def test_golden_night(spec_path):
    from mophot.cli import main
    from mophot.config import Config

    spec = tomllib.loads(spec_path.read_text(encoding="utf-8"))
    config_path = Path(GOLDEN) / spec["run"]["config"]
    args = ["run", str(config_path)]
    if spec["run"].get("method"):
        args += ["--set", f"calibrate.method={spec['run']['method']}"]
    assert main(args) == 0, f"{spec_path.stem}: pipeline failed"

    work = Config.from_toml(config_path).work_dir
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    steps = manifest["steps"]
    primary = next(iter(manifest.get("targets", {})), None)
    expect = spec.get("expect", {})

    lc_metrics = steps["lightcurve"]["metrics"]
    cal_metrics = steps["calibrate"]["metrics"]
    if "scatter_mmag_max" in expect:
        scatter = lc_metrics.get(f"{primary}_scatter_mmag")
        assert scatter is not None and scatter <= expect["scatter_mmag_max"], \
            f"scatter {scatter} mmag > {expect['scatter_mmag_max']}"
    if "n_points_min" in expect:
        assert lc_metrics.get(f"{primary}_n_points", 0) >= expect["n_points_min"]
    if "n_comps_min" in expect:
        assert cal_metrics.get("n_comps", 0) >= expect["n_comps_min"]
    if "median_zp_err_max" in expect:
        assert cal_metrics.get("median_zp_err", 9e9) <= expect["median_zp_err_max"]
    if "control_rms_mmag_max" in expect:
        rms = lc_metrics.get(f"{primary}_control_rms_mmag")
        assert rms is not None and rms <= expect["control_rms_mmag_max"]
