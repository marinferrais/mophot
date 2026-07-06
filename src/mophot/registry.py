"""Observatory / instrument registry loaded from TOML.

Port of ``phot_diff.observatories`` (DESIGN.md §2). Centralises everything
that is per-telescope: detector constants, telescope-name -> IAU code
aliases, FITS header keyword lookups, the filter -> band map, and run-config
default overrides targeting the sectioned night config (DESIGN.md §8). The
bundled ``data/observatories.toml`` ships sensible defaults; a user override
file is merged ON TOP of it so future telescopes can be added without
touching the package. The override file is the first found of:

    1. an explicit path (``--obs-config``)
    2. the ``$MOPHOT_OBSERVATORIES`` environment variable
    3. ``~/.config/mophot/observatories.toml``

Merge semantics: tables are merged key-by-key (recursively), so an override
only needs the keys it changes; scalars and lists are replaced wholesale
(e.g. restating ``aliases`` replaces the list, while setting only ``gain``
leaves the bundled ``aliases`` intact). Adding a brand-new
``[observatory.<CODE>]`` block just extends the registry.

Observatory resolution from a FITS header (``resolve_observatory``) lives
here rather than in ``ephemeris``: it is pure registry + header logic and
belongs to the ingest step (DESIGN.md §4.1).
"""

from __future__ import annotations

import functools
import os
import re
import tomllib
from pathlib import Path

from .noise import NoiseParams

_BUNDLED = Path(__file__).with_name("data") / "observatories.toml"
_ENV_VAR = "MOPHOT_OBSERVATORIES"
_USER_HOME = Path.home() / ".config" / "mophot" / "observatories.toml"

# ultimate fallback if even the bundled file is missing/unreadable
_GENERIC_FALLBACK = {"gain": 1.0, "read_noise": 10.0, "elevation_m": 0.0}


def user_config_path(explicit=None):
    """Return the override-file path actually in effect (or None), following the
    documented precedence: explicit path > ``$MOPHOT_OBSERVATORIES`` > the
    per-user ``~/.config`` file. Only existing files are considered."""
    for cand in (explicit, os.environ.get(_ENV_VAR), _USER_HOME):
        if cand and Path(cand).is_file():
            return str(Path(cand))
    return None


def _deep_merge(base, over):
    """Recursively merge ``over`` into ``base`` (in place). Nested tables merge
    key-wise; scalars and lists from ``over`` replace those in ``base``."""
    for key, val in over.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def _read_toml(path):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


@functools.lru_cache(maxsize=16)
def _build(bundled_str, user_str):
    """Cached registry build keyed by the (bundled, user) file paths."""
    try:
        data = _read_toml(bundled_str) if bundled_str and Path(bundled_str).is_file() else {}
    except (OSError, tomllib.TOMLDecodeError):
        data = {}
    if user_str:
        try:
            _deep_merge(data, _read_toml(user_str))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            # a broken user file must not kill a run; fall back to bundled defaults
            import warnings
            warnings.warn(f"Ignoring observatory config {user_str!r}: {exc}")
    return Registry(data, source=user_str)


def load_registry(path=None):
    """Load the merged observatory registry (bundled defaults + user override).

    ``path`` is an explicit override file; when None the env var / home file are
    used (see module docstring). The result is cached per resolved path pair —
    call :func:`clear_cache` in tests after writing a new override file."""
    return _build(str(_BUNDLED), user_config_path(path))


def clear_cache():
    """Drop the registry cache (needed when an override file changes on disk)."""
    _build.cache_clear()


class Registry:
    """Parsed observatory/instrument registry with typed accessors."""

    def __init__(self, data, source=None):
        self._data = data or {}
        self.source = source                       # user override path in effect, or None
        self.observatories = self._data.get("observatory", {})
        self._generic = self._data.get("generic", dict(_GENERIC_FALLBACK))
        self._bands = self._data.get("bands", {})
        self._keywords = self._data.get("keywords", {})
        self._defaults = self._data.get("defaults", {})
        # name/alias/code -> IAU code (code maps to itself)
        self._name_to_iau = {}
        for code, blk in self.observatories.items():
            self._name_to_iau[str(code)] = str(code)
            for alias in blk.get("aliases", []) or []:
                self._name_to_iau[str(alias)] = str(code)

    # -- detector / site constants -------------------------------------------
    def instrument_defaults(self, code):
        """``dict(gain, read_noise, diameter_cm, elevation_m)`` for ``code``,
        the ``[generic]`` fallback overlaid with the observatory's own values.
        ``diameter_cm`` is always present (None when unknown)."""
        out = dict(self._generic)
        blk = self.observatories.get(str(code), {})
        for key in ("gain", "read_noise", "diameter_cm", "elevation_m"):
            if key in blk:
                out[key] = blk[key]
        out.setdefault("diameter_cm", None)
        out.setdefault("elevation_m", 0.0)
        return out

    def noise_params(self, code, header=None, dark_current=0.0):
        """Resolved :class:`~mophot.noise.NoiseParams` for an instrument.

        Precedence per constant: FITS header value (via the ``[keywords]``
        lookup lists) > ``[observatory.<code>]`` block > ``[generic]``. The
        header gain is accepted only when positive; FITS ``APTDIA`` is in mm.
        """
        defaults = self.instrument_defaults(code)

        def from_header(group):
            if header is None:
                return None
            for key in self.keywords(group, code):
                value = header.get(key)
                if value is None:
                    continue
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
            return None

        gain = from_header("gain")
        if gain is not None and gain <= 0:
            gain = None
        if gain is None:
            gain = defaults.get("gain") or _GENERIC_FALLBACK["gain"]

        diameter_mm = from_header("diameter_mm")
        diameter = diameter_mm / 10.0 if diameter_mm else defaults.get("diameter_cm")

        elevation = from_header("elevation")
        if elevation is None:
            elevation = defaults.get("elevation_m", 0.0)

        return NoiseParams(
            gain=float(gain),
            read_noise=float(defaults.get("read_noise", _GENERIC_FALLBACK["read_noise"])),
            diameter_cm=(float(diameter) if diameter else None),
            elevation_m=float(elevation),
            dark_current=float(dark_current),
        )

    # -- observatory name resolution -----------------------------------------
    def iau_for_name(self, name):
        """IAU code for a telescope/site/alias name (or None)."""
        if name is None:
            return None
        return self._name_to_iau.get(str(name).strip())

    def name_to_iau(self):
        """Copy of the full alias/name -> IAU code map."""
        return dict(self._name_to_iau)

    def display_name(self, code):
        """Human label for a code (falls back to the code itself)."""
        return self.observatories.get(str(code), {}).get("name", str(code))

    # -- FITS header keyword lookups -----------------------------------------
    def keywords(self, group, code=None):
        """Ordered header keywords for ``group`` (e.g. 'gain', 'time_jd'),
        overridden by ``[observatory.<code>.keywords]`` when present."""
        if code:
            override = self.observatories.get(str(code), {}).get("keywords", {})
            if group in override:
                return list(override[group])
        return list(self._keywords.get(group, []))

    # -- filter -> band map ---------------------------------------------------
    def band_map(self, code=None):
        """Global filter->band map, overlaid with the instrument's own
        ``[observatory.<code>.filters]`` overrides."""
        out = dict(self._bands)
        if code:
            out.update(self.observatories.get(str(code), {}).get("filters", {}))
        return out

    def band_for_filter(self, filter_name, code=None):
        """Canonical band ('R', 'V', 'g', ...) for a FITS FILTER value.

        Case-insensitive on the primary pass; an unknown single-letter filter
        passes through as itself (was ``canonical_band`` in phot_diff)."""
        aliases = self.band_map(code)
        f = str(filter_name).strip()
        return aliases.get(f.upper(), f if len(f) == 1 else aliases.get(f, f))

    # -- run-config default overrides ----------------------------------------
    def config_defaults(self, code=None):
        """Sectioned run-config defaults (DESIGN.md §8): the global
        ``[defaults]`` tables deep-merged with the instrument's own
        ``[observatory.<code>.defaults]`` (the latter wins). Returns
        ``{section: {key: value}}``; precedence against explicit user values
        is applied by the config resolver, not here."""
        out = {sec: dict(vals) for sec, vals in self._defaults.items()
               if isinstance(vals, dict)}
        if code:
            per_obs = self.observatories.get(str(code), {}).get("defaults", {})
            _deep_merge(out, {sec: dict(vals) for sec, vals in per_obs.items()
                              if isinstance(vals, dict)})
        return out


def _looks_like_mpc_code(value: str) -> bool:
    """True for a plausible 3-character IAU/MPC observatory code (e.g. I40, Z53, 691)."""
    return bool(re.fullmatch(r"[A-Za-z0-9]{3}", value))


def resolve_observatory(header=None, override=None, registry=None):
    """Return an IAU observatory code from an explicit override or a FITS header.

    A header value is only passed through if it is already a known
    instrument/site name (mapped via the registry aliases) or looks like a
    3-character MPC code — so a descriptive ``OBSERVAT`` like 'Oukaimeden'
    never leaks through as-is.
    """
    if override:
        return override
    if header is not None:
        reg = registry if registry is not None else load_registry()
        # an explicit MPC code is authoritative
        for key in reg.keywords("mpc_code"):
            code = header.get(key)
            if code is not None and _looks_like_mpc_code(str(code).strip()):
                return str(code).strip()
        # otherwise map instrument/site names via the registry aliases
        for key in reg.keywords("observatory_name"):
            value = header.get(key)
            if value is None:
                continue
            value = str(value).strip()
            mapped = reg.iau_for_name(value)
            if mapped is not None:
                return mapped
            if _looks_like_mpc_code(value):
                return value
    raise ValueError(
        "Could not determine an IAU observatory code from the header; "
        "set [target] observatory = '<IAU code>' explicitly."
    )
