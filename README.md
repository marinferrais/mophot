# mophot

Moving-object photometry: a step-based, resumable, fully logged lightcurve
pipeline for asteroids, comets and (as a by-product) fixed targets such as
variable stars.

The single-night pipeline is feature-complete: multi-target runs; four
calibration methods — `broeg`, `broeg_zp`, `zeropoint`, `selfcal` — on both
tracked and drifting fields; catalog calibration with on-disk query caches;
control-star QC and a full per-point flag set; per-target exports (`.rst`,
ALCDEF v2, `.npz`), diagnostic plots and a frame-by-frame movie; automatic
bonus targets (known movers via SkyBoT, variable stars via AAVSO VSX); an
optional star-subtraction step that removes the field stars under a target
that crosses them (template stacking + Alard–Lupton PSF matching, in both
field regimes); comet photometry through a fixed-arcsec aperture ladder that
holds the physical coma aperture steady as the seeing varies; and
matched-filter photometry for faint trailed targets. Everything is validated
against synthetic injected truth, with an opt-in golden-dataset harness for
real nights.

## Documentation

- **[docs/guide.md](docs/guide.md)** — the user guide: the steps,
  choosing a method, comets, trailed targets, star subtraction,
  troubleshooting;
- **[docs/outputs.md](docs/outputs.md)** — every file in the work directory,
  its columns, and how to interpret them;
- **[docs/methods.md](docs/methods.md)** — how the numbers are computed:
  detection, apertures, ensembles, zero points, the noise model.

## Installation

Requires Python ≥ 3.11. The recommended way is [uv](https://docs.astral.sh/uv/):
it installs mophot with its optional extra as an isolated tool, in an
environment of its own, so it cannot change the packages of an existing Python
install (Anaconda, a project venv), and puts the `mophot` command on your PATH.

```bash
# once, if uv is missing (Windows: https://docs.astral.sh/uv/getting-started/installation/);
# then open a new shell
curl -LsSf https://astral.sh/uv/install.sh | sh

uv tool install --no-sources "mophot[rocks] @ git+https://github.com/marinferrais/mophot.git"
mophot --version
```

`--no-sources` tells uv to ignore the repo's dev-only `[tool.uv.sources]`
override and pull the shared suite core (`photsuite-core`) from GitHub. The
`rocks` extra gives nicer asteroid-name resolution in the track step.

### Updating

```bash
uv tool upgrade mophot       # or: uv tool upgrade --all
```

uv remembers the URL, the extra and `--no-sources`: it fetches the latest
`main` and updates the dependencies with it (photsuite-core included), or
prints "Nothing to upgrade". To stay on a release, install from its tag
(`...mophot.git@v0.2.0`): `uv tool upgrade` then keeps that tag, and running
`uv tool install` again with another tag switches to it. `uv tool list` shows
what is installed.

### With pip

To use mophot inside an existing environment instead:

```bash
pip install "mophot[rocks] @ git+https://github.com/marinferrais/mophot.git"
```

pip upgrades what mophot needs in that environment (numpy 2, …) but keeps the
packages that still meet the requirements. In an Anaconda base with astropy
older than 7.2 this breaks astropy's import (`module 'numpy' has no attribute
'in1d'`); `pip install "astropy>=7.2,<8"` repairs it. Install mophot one way
only: a pip copy in Anaconda's `bin`, usually first in PATH, hides the uv tool
(`which -a mophot` lists both).

### Development

Clone the repo and sync. `uv sync` resolves `photsuite-core` from
`../photsuite_core` as an editable checkout, so clone it alongside; or use
`pip install -e .` to pull the shared core from GitHub instead.

```bash
git clone https://github.com/marinferrais/mophot.git
cd mophot
uv sync
uv run pytest
```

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
