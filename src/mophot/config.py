"""Run configuration: per-step dataclasses + TOML load/resolve.

One TOML per run (DESIGN.md §8); sections mirror per-step dataclasses and
every knob has a default, so the minimal config is ``[paths]`` + ``[target]``.
The CLI overrides any key with ``--set section.key=value`` (repeatable). The
*resolved* config is what gets hashed per section into the manifest (for
staleness) and frozen into ``work/night.toml.resolved``.

Phase 2 adds the observatory registry layer between built-in defaults and
explicit user values (precedence: user > per-observatory > global > built-in).
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class PathsConfig:
    files: str = ""      # glob of calibrated, plate-solved FITS frames
    work_dir: str = ""   # default: <data folder>/mophot_<target>


@dataclass
class TargetConfig:
    id: str = ""           # default: OBJECT header (resolved in ingest)
    observatory: str = ""  # default: header via registry aliases
    positions: str = ""    # optional track file -> provider = "file"


@dataclass
class IngestConfig:
    min_stars: int = 5
    fwhm_sanity_factor: float = 5.0
    max_airmass: float = 0.0      # 0 = no cut (flag only)
    max_fwhm_factor: float = 0.0  # 0 = no cut (flag only)


@dataclass
class TrackConfig:
    centroid: bool = False
    centroid_max_shift_fwhm: float = 0.7


@dataclass
class RelativeRadii:
    """FWHM-scaled aperture ladder: ``n`` radii from ``start`` to ``stop``."""

    start: float = 0.1
    stop: float = 5.0
    n: int = 30


@dataclass
class PhotometryConfig:
    relative_radii: RelativeRadii = field(default_factory=RelativeRadii)
    fixed_aperture_px: list[float] = field(default_factory=list)  # non-empty -> fixed-pixel ladder
    trail: str = "auto"  # auto | on | off
    n_jobs: int = 1


@dataclass
class CalibrateConfig:
    method: str = "zeropoint"  # broeg | broeg_zp | zeropoint | selfcal
    catalog: str = ""          # force one catalog (else hierarchy)
    color_term: bool = False
    solar_colors: bool = False
    zp_robust: bool = False
    reject_variable_comps: bool = True


@dataclass
class LightcurveConfig:
    bin_size: float = 0.005
    rescale_errors: bool = True
    red_noise: bool = True


@dataclass
class ReportConfig:
    video: bool = True
    video_step: int = 1


# TOML section name -> dataclass, in file order (also the order of the
# frozen resolved config).
SECTIONS: dict[str, type] = {
    "paths": PathsConfig,
    "target": TargetConfig,
    "ingest": IngestConfig,
    "track": TrackConfig,
    "photometry": PhotometryConfig,
    "calibrate": CalibrateConfig,
    "lightcurve": LightcurveConfig,
    "report": ReportConfig,
}

_GLOB_CHARS = "*?["


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    photometry: PhotometryConfig = field(default_factory=PhotometryConfig)
    calibrate: CalibrateConfig = field(default_factory=CalibrateConfig)
    lightcurve: LightcurveConfig = field(default_factory=LightcurveConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    # Set after construction (plain attributes, excluded from asdict/hash):
    #   base_dir  — folder of the config file, anchor for relative paths
    #   obs_config — registry override file from --obs-config (Phase 2)

    @classmethod
    def from_toml(
        cls,
        path: str | Path,
        overrides: list[str] | None = None,
        obs_config: Path | None = None,
    ) -> "Config":
        path = Path(path)
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)

        unknown = set(raw) - set(SECTIONS)
        if unknown:
            raise ValueError(
                f"{path}: unknown section(s) {sorted(unknown)}; "
                f"valid sections: {sorted(SECTIONS)}"
            )

        config = cls(**{
            name: _build(sec_cls, raw.get(name, {}), where=f"[{name}]")
            for name, sec_cls in SECTIONS.items()
        })
        config.base_dir = path.parent.resolve()
        config.obs_config = obs_config
        for item in overrides or []:
            config.apply_override(item)

        if not config.paths.files:
            raise ValueError(f"{path}: [paths] files is required")
        return config

    # -- overrides ---------------------------------------------------------

    def apply_override(self, item: str) -> None:
        """Apply one ``section.key[.subkey]=value`` CLI override in place."""
        if "=" not in item:
            raise ValueError(f"--set {item!r}: expected section.key=value")
        dotted, raw_value = item.split("=", 1)
        parts = dotted.strip().split(".")
        if len(parts) < 2 or parts[0] not in SECTIONS:
            raise ValueError(
                f"--set {item!r}: key must be section.key with section in "
                f"{sorted(SECTIONS)}"
            )
        obj: Any = getattr(self, parts[0])
        for part in parts[1:-1]:
            if not _has_field(obj, part):
                raise ValueError(f"--set {item!r}: [{parts[0]}] has no key {part!r}")
            obj = getattr(obj, part)
        leaf = parts[-1]
        if not _has_field(obj, leaf):
            raise ValueError(f"--set {item!r}: no key {leaf!r} in {dotted!r}")
        current = getattr(obj, leaf)
        setattr(obj, leaf, _coerce(raw_value.strip(), current, where=dotted))

    # -- derived paths -----------------------------------------------------

    @property
    def frames_pattern(self) -> str:
        """The [paths] files glob, absolute (relative to the config file)."""
        pattern = Path(self.paths.files)
        if not pattern.is_absolute():
            pattern = Path(getattr(self, "base_dir", Path.cwd())) / pattern
        return str(pattern)

    @property
    def data_dir(self) -> Path:
        """Folder of the data: the non-wildcard prefix of the files glob."""
        parts: list[str] = []
        for part in Path(self.frames_pattern).parts:
            if any(c in part for c in _GLOB_CHARS):
                break
            parts.append(part)
        folder = Path(*parts) if parts else Path(getattr(self, "base_dir", Path.cwd()))
        if folder.is_file():
            folder = folder.parent
        return folder

    @property
    def work_dir(self) -> Path:
        """Resolved work directory.

        Explicit [paths] work_dir (relative to the config file), else
        ``<data folder>/mophot_<target>`` (the date lands in the name once
        ingest parses headers, Phase 3).
        """
        if self.paths.work_dir:
            wd = Path(self.paths.work_dir)
            if not wd.is_absolute():
                wd = Path(getattr(self, "base_dir", Path.cwd())) / wd
            return wd
        return self.data_dir / f"mophot_{_safe(self.target.id) or 'run'}"


def config_hash(config: Config, sections: tuple[str, ...]) -> str:
    """Short stable hash of the resolved values of the given sections.

    This is what the manifest stores per step; a step re-runs when the hash
    of the sections it consumes changes (DESIGN.md §9).
    """
    payload = {name: asdict(getattr(config, name)) for name in sections}
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest[:6]


def to_toml(config: Config) -> str:
    """Serialize the resolved config back to TOML (for night.toml.resolved)."""
    lines: list[str] = []
    for name in SECTIONS:
        lines.append(f"[{name}]")
        for key, value in asdict(getattr(config, name)).items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    return "\n".join(lines)


# -- helpers ---------------------------------------------------------------


def _build(cls: type, mapping: dict[str, Any], where: str):
    """Instantiate a dataclass from a TOML table, rejecting unknown keys and
    recursing into nested dataclass fields (e.g. photometry.relative_radii)."""
    by_name = {f.name: f for f in fields(cls)}
    unknown = set(mapping) - set(by_name)
    if unknown:
        raise ValueError(
            f"unknown option(s) {sorted(unknown)} in {where}; "
            f"valid options: {sorted(by_name)}"
        )
    defaults = cls()
    kwargs: dict[str, Any] = {}
    for key, value in mapping.items():
        default = getattr(defaults, key)
        if is_dataclass(default):
            if not isinstance(value, dict):
                raise ValueError(f"{where}.{key} must be a table")
            kwargs[key] = _build(type(default), value, where=f"{where}.{key}")
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _has_field(obj: Any, name: str) -> bool:
    return is_dataclass(obj) and name in {f.name for f in fields(obj)}


def _coerce(raw: str, current: Any, where: str) -> Any:
    """Parse a --set string value to the type of the current (default) value."""
    if isinstance(current, bool):  # before int: bool is an int subclass
        low = raw.lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"--set {where}: expected a boolean, got {raw!r}")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, str):
        return raw.strip("\"'")
    if isinstance(current, list):
        return _toml_parse(raw, where)
    if is_dataclass(current):
        value = _toml_parse(raw, where)
        if not isinstance(value, dict):
            raise ValueError(f"--set {where}: expected an inline table {{...}}")
        return _build(type(current), value, where=where)
    raise ValueError(f"--set {where}: unsupported value type {type(current).__name__}")


def _toml_parse(raw: str, where: str) -> Any:
    """Parse one value (list / inline table / scalar) using TOML syntax."""
    try:
        return tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"--set {where}: cannot parse {raw!r} ({exc})") from exc


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(f"{k} = {_toml_value(v)}" for k, v in value.items())
        return "{ " + inner + " }"
    raise TypeError(f"cannot serialize {type(value).__name__} to TOML")


def _safe(text: str, max_len: int = 40) -> str:
    """Filesystem-safe token (for the default work dir name)."""
    keep = [c if (c.isalnum() or c in "-_") else "_" for c in str(text)]
    return "".join(keep).strip("_")[:max_len]


TEMPLATE = """\
# mophot night configuration — one file per run (one target + night + instrument).
# Every knob has a default; the minimal config is [paths] + [target].
# Any key can be overridden per invocation with --set section.key=value.

[paths]
files = 'C:/data/TRAPPIST-S/20260625/TRAP*.fits'  # calibrated, plate-solved frames
# work_dir = "work"        # default: <data folder>/mophot_<target>

[target]
id = ""                    # default: OBJECT header
# observatory = ""         # default: header via registry aliases
# positions = ""           # optional track file -> provider = "file"

[ingest]
# min_stars = 5
# fwhm_sanity_factor = 5.0
# max_airmass = 0.0        # 0 = no cut (flag only)
# max_fwhm_factor = 0.0    # 0 = no cut (flag only)

[track]
# centroid = false
# centroid_max_shift_fwhm = 0.7

[photometry]
# relative_radii = { start = 0.1, stop = 5.0, n = 30 }
# fixed_aperture_px = []   # non-empty -> fixed-pixel ladder
# trail = "auto"           # auto | on | off
# n_jobs = 1

[calibrate]
# method = "zeropoint"     # broeg | broeg_zp | zeropoint | selfcal
# catalog = ""             # force one catalog (else hierarchy)
# color_term = false
# solar_colors = false
# zp_robust = false
# reject_variable_comps = true

[lightcurve]
# bin_size = 0.005
# rescale_errors = true
# red_noise = true

[report]
# video = true
# video_step = 1
"""
