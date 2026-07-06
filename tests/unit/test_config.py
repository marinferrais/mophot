"""Config resolution: defaults, strictness, overrides, hashing, freezing."""

from __future__ import annotations

import tomllib

import pytest

from mophot.config import TEMPLATE, Config, config_hash, to_toml


def write_config(tmp_path, body: str):
    path = tmp_path / "night.toml"
    path.write_text(body, encoding="utf-8")
    return path


MINIMAL = """\
[paths]
files = 'data/*.fits'

[target]
id = "705"
"""


def test_minimal_config_gets_defaults(tmp_path):
    config = Config.from_toml(write_config(tmp_path, MINIMAL))
    assert config.calibrate.method == "zeropoint"
    assert config.photometry.relative_radii.n == 30
    assert config.photometry.fixed_aperture_px == []
    assert config.lightcurve.bin_size == 0.005
    assert config.report.video is True
    assert config.ingest.max_airmass == 0.0


def test_files_required(tmp_path):
    with pytest.raises(ValueError, match="files is required"):
        Config.from_toml(write_config(tmp_path, "[target]\nid = '705'\n"))


def test_unknown_section_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown section"):
        Config.from_toml(write_config(tmp_path, MINIMAL + "\n[typo]\nx = 1\n"))


def test_unknown_option_rejected(tmp_path):
    body = MINIMAL + "\n[calibrate]\nmehtod = 'broeg'\n"
    with pytest.raises(ValueError, match="mehtod"):
        Config.from_toml(write_config(tmp_path, body))


def test_set_overrides(tmp_path):
    config = Config.from_toml(
        write_config(tmp_path, MINIMAL),
        overrides=[
            "calibrate.method=broeg_zp",
            "calibrate.color_term=true",
            "lightcurve.bin_size=0.003",
            "photometry.relative_radii.n=12",
            "photometry.fixed_aperture_px=[3.0, 4.5]",
        ],
    )
    assert config.calibrate.method == "broeg_zp"
    assert config.calibrate.color_term is True
    assert config.lightcurve.bin_size == 0.003
    assert config.photometry.relative_radii.n == 12
    assert config.photometry.fixed_aperture_px == [3.0, 4.5]


def test_set_rejects_unknown_key(tmp_path):
    path = write_config(tmp_path, MINIMAL)
    with pytest.raises(ValueError, match="no key"):
        Config.from_toml(path, overrides=["calibrate.mehtod=broeg"])
    with pytest.raises(ValueError, match="section.key"):
        Config.from_toml(path, overrides=["method=broeg"])
    with pytest.raises(ValueError, match="boolean"):
        Config.from_toml(path, overrides=["calibrate.color_term=maybe"])


def test_paths_resolve_relative_to_config(tmp_path):
    config = Config.from_toml(write_config(tmp_path, MINIMAL))
    assert config.frames_pattern.startswith(str(tmp_path))
    assert config.data_dir == tmp_path / "data"
    # no explicit work_dir -> <data folder>/mophot_<target>
    assert config.work_dir == tmp_path / "data" / "mophot_705"


def test_explicit_work_dir(tmp_path):
    body = MINIMAL.replace("files = 'data/*.fits'",
                           "files = 'data/*.fits'\nwork_dir = 'w'")
    config = Config.from_toml(write_config(tmp_path, body))
    assert config.work_dir == tmp_path / "w"


def test_config_hash_stability_and_sensitivity(tmp_path):
    path = write_config(tmp_path, MINIMAL)
    a = Config.from_toml(path)
    b = Config.from_toml(path)
    sections = ("calibrate",)
    assert config_hash(a, sections) == config_hash(b, sections)

    c = Config.from_toml(path, overrides=["calibrate.method=selfcal"])
    assert config_hash(a, sections) != config_hash(c, sections)
    # untouched sections keep their hash
    assert config_hash(a, ("lightcurve",)) == config_hash(c, ("lightcurve",))


def test_resolved_toml_round_trip(tmp_path):
    original = Config.from_toml(
        write_config(tmp_path, MINIMAL),
        overrides=["photometry.relative_radii.n=7", "calibrate.zp_robust=true"],
    )
    frozen = write_config(tmp_path, to_toml(original))
    reloaded = Config.from_toml(frozen)
    for section in ("paths", "target", "ingest", "track", "photometry",
                    "calibrate", "lightcurve", "report"):
        assert getattr(reloaded, section) == getattr(original, section)


def test_template_parses_with_defaults(tmp_path):
    raw = tomllib.loads(TEMPLATE)
    assert set(raw) == {"paths", "target", "ingest", "track", "photometry",
                        "calibrate", "lightcurve", "report"}
    config = Config.from_toml(write_config(tmp_path, TEMPLATE))
    assert config.calibrate.method == "zeropoint"
