# mophot

Moving-object photometry: a step-based, resumable, fully logged lightcurve
pipeline for asteroids, comets and (as a by-product) fixed targets. Successor
of `phot_diff`; the full design is in [DESIGN.md](DESIGN.md).

**Status: Phase 2** (DESIGN.md §17). The six steps are wired end-to-end —
work directory, per-step ECSV products, `manifest.json` with config-hash
staleness, run log — and the science libraries are ported from `phot_diff`
with unit tests (observatory registry, noise model, capsule apertures,
zero-point fits, reference catalogs, Horizons ephemeris with an on-disk
cache). The steps themselves still write placeholder tables; they come
alive in Phases 3–5.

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
