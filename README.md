# mophot

Moving-object photometry: a step-based, resumable, fully logged lightcurve
pipeline for asteroids, comets and (as a by-product) fixed targets. Successor
of `phot_diff`; the full design is in [DESIGN.md](DESIGN.md).

**Status: Phase 3** (DESIGN.md §17). Steps 1–3 (ingest, track, photometry)
are real and multi-target — several objects per night: the configured
asteroid(s), plus fixed targets such as variable stars — and the `broeg`
method runs end-to-end, validated by a synthetic injected-target regression
test. The science libraries are ported from `phot_diff` with unit tests
(registry, noise model, capsule apertures, ZP fits, catalogs, cached
Horizons ephemeris). Phase 4 brings the full method matrix
(broeg_zp / zeropoint / selfcal) and exports; Phase 5 plots, video and the
SkyBoT / AAVSO-VSX bonus targets.

## Installation

Requires Python ≥ 3.11.

```
pip install git+https://github.com/marinferrais/mophot.git
```

or, from a clone (editable, for development):

```
git clone https://github.com/marinferrais/mophot.git
cd mophot
pip install -e ".[test]"        # or: uv venv && uv pip install -e ".[test]"
```

Either way the `mophot` command ends up on your PATH.

## Usage

```
mophot init-config night.toml        # write a template config, then edit [paths]/[target]
mophot run night.toml                # all steps (skips fresh ones)
mophot run night.toml --from calibrate
mophot run night.toml --force        # ignore staleness, redo everything
mophot ingest|track|photometry|calibrate|lightcurve|report night.toml
mophot status work/                  # step states + key metrics
```

Common flags: `-v`/`-vv` (console log level), `--set section.key=value`
(repeatable config override), `--obs-config FILE`, `--no-log`.

The iteration loop the design optimises for — steps 1–3 (the slow ones)
never re-run unless their inputs changed:

```
mophot run night.toml
mophot run night.toml --set calibrate.method=broeg_zp --from calibrate
mophot run night.toml --set lightcurve.bin_size=0.003 --from lightcurve
```

## Development

```
uv venv && uv pip install -e ".[test]"
pytest
```
