"""Registry: bundled load, alias resolution, override merging, resolution."""

from __future__ import annotations

import pytest

from mophot import registry as reg_mod
from mophot.registry import clear_cache, load_registry, resolve_observatory


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch, tmp_path):
    """No env vars, no ~/.config files (own or suite-wide), fresh cache."""
    monkeypatch.delenv("MOPHOT_OBSERVATORIES", raising=False)
    monkeypatch.delenv("PHOTSUITE_OBSERVATORIES", raising=False)
    monkeypatch.setattr(reg_mod, "_USER_HOME", tmp_path / "nonexistent.toml")
    monkeypatch.setattr(reg_mod, "SHARED_USER_CONFIG", tmp_path / "no-shared.toml")
    clear_cache()
    yield
    clear_cache()


def test_bundled_registry_loads():
    reg = load_registry()
    assert reg.source is None
    assert "I40" in reg.observatories
    assert reg.display_name("I40") == "TRAPPIST-South"
    assert reg.display_name("XXX") == "XXX"


def test_alias_resolution():
    reg = load_registry()
    assert reg.iau_for_name("TRAPPIST") == "I40"
    assert reg.iau_for_name("  TN ") == "Z53"
    assert reg.iau_for_name("I40") == "I40"       # a code maps to itself
    assert reg.iau_for_name("Atacama") is None
    assert reg.iau_for_name(None) is None


def test_instrument_defaults_inherit_generic():
    reg = load_registry()
    trappist = reg.instrument_defaults("I40")
    assert trappist["gain"] == 1.1
    assert trappist["diameter_cm"] == 60.0
    # Z25 sets no constants -> everything from [generic]
    artemis = reg.instrument_defaults("Z25")
    assert artemis["gain"] == 1.0
    assert artemis["read_noise"] == 10.0
    assert artemis["diameter_cm"] is None
    unknown = reg.instrument_defaults("XXX")
    assert unknown["gain"] == 1.0


def test_band_map_and_filter_resolution():
    reg = load_registry()
    assert reg.band_for_filter("RC") == "R"
    assert reg.band_for_filter(" clear ") == "V"
    assert reg.band_for_filter("R'") == "r"
    assert reg.band_for_filter("Q") == "Q"        # unknown single letter passes through


def test_keywords_lookup():
    reg = load_registry()
    assert reg.keywords("gain") == ["EGAIN", "GAIN", "CCD-GAIN"]
    assert reg.keywords("nope") == []


def test_user_override_merges_on_top(tmp_path):
    over = tmp_path / "observatories.toml"
    over.write_text(
        """
[observatory.I40]
gain = 2.5

[observatory.K99]
name = "MyScope"
aliases = ["MYSCOPE"]
gain = 0.5

[observatory.Z53.filters]
HA = "R"

[defaults.calibrate]
method = "broeg"

[observatory.K99.defaults.calibrate]
method = "selfcal"

[observatory.K99.defaults.lightcurve]
bin_size = 0.01
""",
        encoding="utf-8",
    )
    reg = load_registry(over)
    assert reg.source == str(over)
    # scalar replaced, siblings kept
    assert reg.instrument_defaults("I40")["gain"] == 2.5
    assert reg.instrument_defaults("I40")["diameter_cm"] == 60.0
    assert reg.iau_for_name("TRAPPIST") == "I40"  # bundled aliases intact
    # new observatory appended
    assert reg.iau_for_name("MYSCOPE") == "K99"
    assert reg.display_name("K99") == "MyScope"
    # per-observatory filter override on top of the global map
    assert reg.band_for_filter("HA", code="Z53") == "R"
    assert reg.band_for_filter("RC", code="Z53") == "R"
    # sectioned config defaults: global + per-observatory (latter wins)
    assert reg.config_defaults()["calibrate"]["method"] == "broeg"
    k99 = reg.config_defaults("K99")
    assert k99["calibrate"]["method"] == "selfcal"
    assert k99["lightcurve"]["bin_size"] == 0.01
    assert reg.config_defaults("I40")["calibrate"]["method"] == "broeg"


def test_env_var_override(tmp_path, monkeypatch):
    over = tmp_path / "env.toml"
    over.write_text("[observatory.E11]\nname = 'EnvScope'\n", encoding="utf-8")
    monkeypatch.setenv("MOPHOT_OBSERVATORIES", str(over))
    clear_cache()
    reg = load_registry()
    assert reg.display_name("E11") == "EnvScope"


def test_broken_override_warns_and_falls_back(tmp_path):
    over = tmp_path / "broken.toml"
    over.write_text("this is [not toml", encoding="utf-8")
    with pytest.warns(UserWarning, match="Ignoring observatory config"):
        reg = load_registry(over)
    assert "I40" in reg.observatories


def test_noise_params_precedence():
    reg = load_registry()
    # registry constants when the header has nothing
    p = reg.noise_params("I40", header={})
    assert p.gain == 1.1 and p.read_noise == 12.0
    assert p.diameter_cm == 60.0 and p.elevation_m == 2400.0
    # header wins; APTDIA is mm -> cm; non-positive header gain is ignored
    header = {"GAIN": 2.0, "APTDIA": 350.0, "SITEELEV": 123.0}
    p = reg.noise_params("I40", header=header, dark_current=0.5)
    assert p.gain == 2.0 and p.diameter_cm == 35.0 and p.elevation_m == 123.0
    assert p.dark_current == 0.5
    p = reg.noise_params("I40", header={"GAIN": -1.0})
    assert p.gain == 1.1
    # unknown observatory -> generic (diameter unknown)
    p = reg.noise_params("XXX", header={})
    assert p.gain == 1.0 and p.diameter_cm is None


def test_resolve_observatory():
    reg = load_registry()
    assert resolve_observatory(override="I40") == "I40"
    # explicit MPC code keyword is authoritative
    assert resolve_observatory({"MPCCODE": "Z53", "TELESCOP": "TRAPPIST"},
                               registry=reg) == "Z53"
    # instrument names map via aliases; descriptive names never leak through
    assert resolve_observatory({"TELESCOP": "TRAPPIST"}, registry=reg) == "I40"
    assert resolve_observatory({"OBSERVAT": "Oukaimeden"}, registry=reg) == "Z53"
    # a bare 3-char code in the name keywords passes through
    assert resolve_observatory({"TELESCOP": "691"}, registry=reg) == "691"
    with pytest.raises(ValueError, match="IAU observatory code"):
        resolve_observatory({"TELESCOP": "Mystery Palace"}, registry=reg)
    with pytest.raises(ValueError):
        resolve_observatory(None, registry=reg)
