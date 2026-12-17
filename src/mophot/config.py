"""Run configuration: per-step dataclasses + TOML load/resolve.

One TOML per run; sections mirror per-step dataclasses and
every knob has a default, so the minimal config is ``[paths]`` + ``[target]``.
The CLI overrides any key with ``--set section.key=value`` (repeatable). The
*resolved* config is what gets hashed per section into the manifest (for
staleness) and frozen into ``work/night.toml.resolved``.

The observatory registry layer sits between built-in defaults and explicit
user values (precedence: user > per-observatory > global > built-in).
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
    """One measured object; a run carries a list of these (first = primary)."""

    id: str = ""           # designation; primary defaults to the OBJECT header
    positions: str = ""    # optional track file (jd, ra, dec) -> provider "file"
    ra: float = float("nan")   # deg; ra+dec set -> provider "fixed"
    dec: float = float("nan")  # (variable stars, ephemeris-free targets)

    @property
    def provider(self) -> str:
        if self.positions:
            return "file"
        if self.ra == self.ra and self.dec == self.dec:  # both set (non-NaN)
            return "fixed"
        return "horizons"


@dataclass
class IngestConfig:
    observatory: str = ""         # IAU code; default: header via registry aliases
    min_stars: int = 5
    fwhm_sanity_factor: float = 5.0
    max_airmass: float = 0.0      # 0 = no cut (flag only)
    max_fwhm_factor: float = 0.0  # 0 = no cut (flag only)


@dataclass
class TrackConfig:
    centroid: bool = False
    centroid_max_shift_fwhm: float = 0.7
    skybot: bool = False          # add known FOV movers (SkyBoT) as bonus targets
    skybot_maglimit: float = 20.0
    vsx: bool = False             # add known variable stars (AAVSO VSX) as targets
    vsx_maglimit: float = 17.0


@dataclass
class SubtractConfig:
    """Optional star subtraction between track and photometry.

    Builds a target-masked template from all frames (starsub port), PSF-matches
    it to each frame and subtracts, so targets passing over field stars stay
    measurable. Works in both field regimes: a tracked field stacks onto the
    reference frame's grid; a drifting field gets the strip-mosaic template
    (union-footprint grid, chained flux scaling); ``min_dwell`` guards the
    per-sky-pixel template depth either way.
    """

    enabled: bool = False
    backend: str = "alard"         # "alard" (PSF matching) or "naive" (scale only)
    mask_radius_fwhm: float = 3.0  # target mask radius in the stack (x FWHM)
    sigma: float = 3.0             # sigma-clipping of the template stack
    scale_frames: bool = True      # flux-scale frames (ref-anchored / chained)
    min_scale_stars: int = 5       # fewer matched stars -> scale 1.0 + warning
    match_radius_px: float = 2.0   # star matching radius on the common grid
    max_stack_gb: float = 2.0      # larger cubes stack in row-bands (bounds RAM)
    kernel_size: int = 21          # matching kernel side, px (odd)
    gauss_sigmas: list[float] = field(default_factory=lambda: [0.7, 1.5, 3.0])
    gauss_orders: list[int] = field(default_factory=lambda: [4, 3, 2])
    bkg_order: int = 1             # differential background polynomial order
    spatial_order: int = 1         # kernel spatial variation across the field
    n_stamps: int = 40             # kernel-fit stars
    min_stamps: int = 5
    min_dwell: int = 10            # frames overlapping each frame's footprint
    n_jobs: int = 1                # processes for register + subtract (per frame)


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
    # non-empty -> fixed on-sky ladder (radii in arcsec, converted to px per
    # frame via the WCS): comet coma photometry, whose physical aperture must
    # not breathe with the seeing the way an FWHM-scaled one does
    fixed_aperture_arcsec: list[float] = field(default_factory=list)
    # "auto": capsule only when the target is genuinely trailed - the
    # ephemeris predicts a trail AND the field stars are NOT trailed the
    # same way (i.e. sidereal tracking, not target-tracked). "on": force a
    # capsule at the ephemeris trail (you tracked sidereally; overrides the
    # star-shape test, e.g. a sparse field). "off": force a circle (you
    # tracked the target; it is round).
    trail: str = "auto"  # auto | on | off
    # the star-shape test behind "auto" (per target, one regime for the
    # night): the field is target-tracked (-> round target -> circle) when
    # the star elongation is coherent (>= trail_coh_min), aligned with the
    # target's motion (within trail_align_deg), significant (median
    # star_trail_px >= trail_star_frac x the ephemeris trail), and measured
    # on enough stars (>= trail_min_stars); otherwise it falls back to the
    # ephemeris (the safe default: a capsule cannot miss flux).
    trail_coh_min: float = 0.6
    trail_align_deg: float = 20.0
    trail_star_frac: float = 0.3
    trail_min_stars: int = 30
    n_jobs: int = 1


@dataclass
class CalibrateConfig:
    method: str = "zeropoint"  # broeg | broeg_zp | zeropoint | selfcal | selfcal_zp
    catalog: str = ""          # force one catalog (else hierarchy)
    color_term: bool = False
    solar_colors: bool = False
    zp_robust: bool = False
    reject_variable_comps: bool = True
    # comps within this fraction of the (smaller) frame dimension of any
    # edge - in ANY frame they are used, so field drift counts - are
    # excluded: vignetting and flat-field residuals live there (0 = off)
    edge_margin_frac: float = 0.05
    # a comparison star must be measured in at least this fraction of frames
    # (1.0 = every frame). Below 1.0 the gaps are filled transparency-
    # consistently; relaxing it rescues crowded fields where the only stars
    # in every frame are the saturated ones.
    min_comp_frames_frac: float = 0.9
    # detector full scale (ADU); stars peaking above 80% of it are excluded
    # from comps/ZP stars (clipped flux is non-linear - and a star saturated
    # all night looks constant, so the variability index cannot catch it).
    # 0 = the 16-bit default (65535); set your real full well per instrument
    # via the registry's [observatory.<CODE>.defaults.calibrate] override.
    saturation: float = 0.0


@dataclass
class LightcurveConfig:
    bin_size: float = 0.005
    # scale err_pho by the robust observed/predicted frame-to-frame noise
    # ratio (noise.noise_ratio); never for zeropoint, whose scatter holds
    # the per-frame zero-point noise that err_abs already carries
    rescale_errors: bool = True
    red_noise: bool = True
    # "aperture" (the ladder, default) or "trail_psf": the matched-filter
    # trail-model flux, tied to the ladder system by the per-frame
    # aperture corrections and fed to the solvers as a virtual ladder.
    # Highest SNR on long faint trails; frames without a model fit fall
    # back to the aperture value (same system by construction).
    flux_model: str = "aperture"
    min_aperture_px: float = 0.0   # optimal-aperture floor (0 = off)
    # how the reported aperture is chosen when not forced: "local" = the
    # robust scatter about a local quadratic trend over aperture_window_min
    # minutes (sees slow, seeing-driven errors; ignores outliers and the
    # jumps across gaps), "p2p" = the std of consecutive differences (and
    # Eloy's stddiff for broeg), the choice before this option existed
    aperture_scatter: str = "local"
    aperture_window_min: float = 45.0
    # > 0 -> force the reported aperture nearest this radius (arcsec) instead
    # of minimising scatter: comets report at a fixed physical aperture, and
    # scatter-minimisation would pick the highest-SNR (smallest) rung and drop
    # coma flux inconsistently
    aperture_arcsec: float = 0.0
    snr_min: float = 5.0           # LOW_SNR flag below this
    max_zp_err: float = 0.05       # POOR_ZP flag above this (mag)


@dataclass
class MetadataConfig:
    """Observer metadata for the ALCDEF export (all optional)."""

    observers: str = ""
    contact_name: str = ""
    contact_info: str = ""
    telescope: str = ""


@dataclass
class ReportConfig:
    plots: bool = True
    video: bool = True
    video_step: int = 1
    video_fps: int = 5


# TOML section name -> dataclass, in file order (also the order of the
# frozen resolved config). The targets list ([[targets]] / [target] sugar)
# is handled separately from these scalar sections.
SECTIONS: dict[str, type] = {
    "paths": PathsConfig,
    "ingest": IngestConfig,
    "track": TrackConfig,
    "subtract": SubtractConfig,
    "photometry": PhotometryConfig,
    "calibrate": CalibrateConfig,
    "lightcurve": LightcurveConfig,
    "metadata": MetadataConfig,
    "report": ReportConfig,
}

_GLOB_CHARS = "*?["


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    targets: list[TargetConfig] = field(default_factory=lambda: [TargetConfig()])
    ingest: IngestConfig = field(default_factory=IngestConfig)
    track: TrackConfig = field(default_factory=TrackConfig)
    subtract: SubtractConfig = field(default_factory=SubtractConfig)
    photometry: PhotometryConfig = field(default_factory=PhotometryConfig)
    calibrate: CalibrateConfig = field(default_factory=CalibrateConfig)
    lightcurve: LightcurveConfig = field(default_factory=LightcurveConfig)
    metadata: MetadataConfig = field(default_factory=MetadataConfig)
    report: ReportConfig = field(default_factory=ReportConfig)

    # Set after construction (plain attributes, excluded from asdict/hash):
    #   base_dir  — folder of the config file, anchor for relative paths
    #   obs_config — registry override file from --obs-config

    @property
    def primary(self) -> TargetConfig:
        """The first target: names the work dir and the manifest header."""
        return self.targets[0]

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

        unknown = set(raw) - set(SECTIONS) - {"target", "targets"}
        if unknown:
            raise ValueError(
                f"{path}: unknown section(s) {sorted(unknown)}; "
                f"valid sections: {sorted(SECTIONS) + ['target', 'targets']}"
            )

        # [target] is single-target sugar for a one-entry [[targets]] list
        if "target" in raw and "targets" in raw:
            raise ValueError(f"{path}: use either [target] or [[targets]], not both")
        raw_targets = raw.get("targets", [])
        if "target" in raw:
            raw_targets = [raw["target"]]
        if not isinstance(raw_targets, list):
            raise ValueError(f"{path}: targets must be an array of tables ([[targets]])")
        targets = [_build(TargetConfig, t, where=f"[[targets]] #{i}")
                   for i, t in enumerate(raw_targets)] or [TargetConfig()]

        config = cls(targets=targets, **{
            name: _build(sec_cls, raw.get(name, {}), where=f"[{name}]")
            for name, sec_cls in SECTIONS.items()
        })
        config.base_dir = path.parent.resolve()
        config.obs_config = obs_config
        for item in overrides or []:
            config.apply_override(item)

        if not config.paths.files:
            raise ValueError(f"{path}: [paths] files is required")
        slugs = [target_slug(t.id) for t in config.targets]
        if len(set(slugs)) != len(slugs):
            raise ValueError(f"{path}: duplicate target ids/slugs: {slugs}")
        for i, t in enumerate(config.targets):
            # ra XOR dec set (NaN check, same idiom as TargetConfig.provider):
            # half a fixed position would otherwise silently fall back to the
            # horizons provider and query an ephemeris for a fixed star
            if (t.ra == t.ra) != (t.dec == t.dec):
                raise ValueError(
                    f"{path}: [[targets]] #{i} ({t.id or 'unnamed'}) sets only "
                    f"one of ra/dec; a fixed target needs both, an ephemeris "
                    f"target neither"
                )
        return config

    # -- overrides ---------------------------------------------------------

    def apply_override(self, item: str) -> None:
        """Apply one ``section.key[.subkey]=value`` CLI override in place.

        ``target.key`` addresses the primary target; ``targets.N.key`` the
        N-th entry of the targets list.
        """
        if "=" not in item:
            raise ValueError(f"--set {item!r}: expected section.key=value")
        dotted, raw_value = item.split("=", 1)
        parts = dotted.strip().split(".")
        if len(parts) >= 2 and parts[0] == "target":
            obj: Any = self.targets[0]
            parts = parts[1:]
        elif len(parts) >= 3 and parts[0] == "targets" and parts[1].isdigit():
            index = int(parts[1])
            if index >= len(self.targets):
                raise ValueError(f"--set {item!r}: only {len(self.targets)} targets")
            obj = self.targets[index]
            parts = parts[2:]
        elif len(parts) >= 2 and parts[0] in SECTIONS:
            obj = getattr(self, parts[0])
            parts = parts[1:]
        else:
            raise ValueError(
                f"--set {item!r}: key must be section.key with section in "
                f"{sorted(SECTIONS) + ['target', 'targets.N']}"
            )
        for part in parts[:-1]:
            if not _has_field(obj, part):
                raise ValueError(f"--set {item!r}: no key {part!r} in {dotted!r}")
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
        ``<data folder>/mophot_<primary target>`` (the date lands in the
        name once ingest parses headers).
        """
        if self.paths.work_dir:
            wd = Path(self.paths.work_dir)
            if not wd.is_absolute():
                wd = Path(getattr(self, "base_dir", Path.cwd())) / wd
            return wd
        return self.data_dir / f"mophot_{target_slug(self.primary.id)}"


def target_slug(target_id: str) -> str:
    """Filesystem-safe token naming a target's per-target products."""
    return _safe(target_id) or "target"


def config_hash(config: Config, sections: tuple[str, ...]) -> str:
    """Short stable hash of the resolved values of the given sections.

    ``sections`` may include ``"targets"`` (the target list). This is what
    the manifest stores per step; a step re-runs when the hash of the
    sections it consumes changes.
    """
    payload = {}
    for name in sections:
        value = getattr(config, name)
        payload[name] = ([asdict(t) for t in value] if isinstance(value, list)
                         else asdict(value))
    digest = hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return digest[:6]


def to_toml(config: Config) -> str:
    """Serialize the resolved config back to TOML (for night.toml.resolved)."""
    lines: list[str] = []
    lines.append("[paths]")
    for key, value in asdict(config.paths).items():
        lines.append(f"{key} = {_toml_value(value)}")
    lines.append("")
    for t in config.targets:
        lines.append("[[targets]]")
        for key, value in asdict(t).items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    for name in SECTIONS:
        if name == "paths":
            continue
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

[target]                   # single target (== one [[targets]] entry)
id = ""                    # default: OBJECT header
# positions = ""           # optional track file (jd, ra, dec) -> provider "file"
# ra = 0.0                 # deg; ra+dec set -> provider "fixed" (variable stars)
# dec = 0.0

# For several measured objects use [[targets]] blocks instead (first = primary):
# [[targets]]
# id = "1997 NC1"
# [[targets]]
# id = "V0533 Her"
# ra = 271.8
# dec = 28.9

[ingest]
# observatory = ""         # IAU code; default: header via registry aliases
# min_stars = 5
# fwhm_sanity_factor = 5.0
# max_airmass = 0.0        # 0 = no cut (flag only)
# max_fwhm_factor = 0.0    # 0 = no cut (flag only)

[track]
# centroid = false
# centroid_max_shift_fwhm = 0.7
# skybot = false           # add known FOV movers (SkyBoT) as bonus targets
# skybot_maglimit = 20.0
# vsx = false              # add known variable stars (AAVSO VSX) as targets
# vsx_maglimit = 17.0

[subtract]                 # optional star subtraction (targets crossing stars)
# enabled = false
# backend = "alard"        # "alard" (PSF matching) or "naive" (scale only)
# mask_radius_fwhm = 3.0   # target mask radius in the template stack (x FWHM)
# kernel_size = 21         # matching kernel side, px (odd)
# spatial_order = 1        # kernel variation across the field (0 = constant)
# n_stamps = 40            # kernel-fit stars
# n_jobs = 1               # parallel processes (register + subtract per frame)

[photometry]
# relative_radii = { start = 0.1, stop = 5.0, n = 30 }
# fixed_aperture_px = []       # non-empty -> fixed-pixel ladder
# fixed_aperture_arcsec = []   # non-empty -> fixed on-sky ladder (comet coma)
# trail = "auto"           # auto (capsule only if genuinely trailed) | on (force capsule) | off (force circle)
# trail_coh_min = 0.6      # star-elongation coherence to call the field target-tracked
# trail_align_deg = 20.0   # ...its PA must align with the target's motion within this
# trail_star_frac = 0.3    # ...and the star trail be >= this fraction of the ephemeris trail
# trail_min_stars = 30     # ...measured on at least this many stars (else assume sidereal)
# n_jobs = 1

[calibrate]
# method = "zeropoint"     # broeg | broeg_zp | zeropoint | selfcal | selfcal_zp
# catalog = ""             # force one catalog (else hierarchy)
# color_term = false
# solar_colors = false
# zp_robust = false
# reject_variable_comps = true
# edge_margin_frac = 0.05   # drop comps this close to the frame edge (vignetting)
# min_comp_frames_frac = 0.9  # comp must be seen in this fraction of frames (1 = all)
# saturation = 0.0          # ADU full scale; comps peaking > 80% are dropped (0 = 65535)

[lightcurve]
# bin_size = 0.005
# rescale_errors = true    # err_pho x robust observed/predicted noise (not zeropoint)
# red_noise = true
# flux_model = "aperture"   # or "trail_psf": matched-filter flux for trailed movers
# min_aperture_px = 0.0     # optimal-aperture floor (0 = off)
# aperture_scatter = "local"  # aperture choice: "local" (robust, about a local trend) | "p2p"
# aperture_window_min = 45.0  # "local" trend window; shorter for periods under ~1.5 h
# aperture_arcsec = 0.0     # > 0 -> force reported aperture at this radius (comet)
# snr_min = 5.0             # LOW_SNR flag below this
# max_zp_err = 0.05         # POOR_ZP flag above this (mag)

[metadata]                  # observer info for the ALCDEF export (all optional)
# observers = "J. Observer"
# contact_name = "J. Observer"
# contact_info = "observer@example.com"
# telescope = "0.6m f/8 + CCD"

[report]
# plots = true
# video = true                # ffmpeg -> .mp4, else falls back to .gif
# video_step = 1              # render every N-th frame
# video_fps = 5
"""
