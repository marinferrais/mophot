# mophot

Moving-object photometry: a step-based, resumable, fully logged lightcurve
pipeline for asteroids, comets and (as a by-product) fixed targets. Successor
of `phot_diff`; the full design is in [DESIGN.md](DESIGN.md).

**Status: Phase 5 complete** (DESIGN.md §17). The single-night pipeline is
feature-complete: multi-target runs, the full §5 method matrix — `broeg`,
`broeg_zp`, `zeropoint`, `selfcal` — on tracked and drifting fields,
catalog calibration with on-disk query caches, control-star QC, the full
flag set, per-target exports (`.rst`, ALCDEF v2, `.npz`), per-target
diagnostic plots and the frame-by-frame movie, and automatic bonus targets
(known movers via SkyBoT, variable stars via AAVSO VSX). §17.6 has begun:
the optional `subtract` step (the `phot_starsub` port) removes the field
stars under a target that crosses them — template stacking + Alard–Lupton
PSF matching, in both field regimes (a drifting field gets a strip-mosaic
template over the union footprint, with chained flux scaling). Everything
is validated against synthetic injected truth; an env-gated golden-dataset
harness guards real nights. Comets are supported through a fixed-arcsec
aperture ladder (`[photometry] fixed_aperture_arcsec`) that holds the
physical coma aperture steady as the seeing varies, with a forced reported
aperture (`[lightcurve] aperture_arcsec`). See
**[docs/pipeline.md](docs/pipeline.md)** for the user guide. Later (§17.6):
trail-PSF photometry, non-sidereal star trails.

## Installation

Requires Python ≥ 3.11.

```
pip install git+https://github.com/marinferrais/mophot.git
```

or, from a clone (editable, for development — installs the dev tools too):

```
git clone https://github.com/marinferrais/mophot.git
cd mophot
uv sync                          # or: pip install -e . --group dev  (pip >= 25.1)
```

Either way the `mophot` command ends up on your PATH.

## Usage

```
mophot init-config night.toml        # write a template config, then edit [paths]/[target]
mophot run night.toml                # all steps (skips fresh ones)
mophot run night.toml --from calibrate
mophot run night.toml --force        # ignore staleness, redo everything
mophot ingest|track|subtract|photometry|calibrate|lightcurve|report night.toml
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
uv sync
uv run pytest
```
