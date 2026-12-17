# The mophot pipeline — user guide

`mophot` measures lightcurves of moving targets (asteroids, comets) and —
as a by-product — fixed targets such as variable stars, from FITS frames
that are already bias/dark/flat-calibrated and plate-solved. It is
step-based, resumable and fully logged: each step reads and writes files in
a *work directory*, so a run can go end-to-end, one step at a time, or
restart from any step, and every action and number is recorded.

This guide is the day-to-day reference; [outputs.md](outputs.md) documents
every file the pipeline writes, and [methods.md](methods.md) how the numbers
are computed.

## Quickstart

```
mophot init-config night.toml     # write a template, edit [paths] + [target]
mophot run night.toml             # everything: ingest ... report
mophot status work/               # step states + headline metrics
```

The iteration loop the pipeline optimises for — the expensive steps (1–3)
never re-run unless their inputs changed:

```
mophot run night.toml                                          # first pass
mophot run night.toml --set calibrate.method=broeg_zp --from calibrate
mophot run night.toml --set lightcurve.bin_size=0.003 --from lightcurve
```

Common flags: `-v`/`-vv` (console log level; warnings always shown),
`--set section.key=value` (repeatable config override), `--force` (ignore
staleness), `--no-plots` / `--no-video`, `--obs-config FILE`, `--no-log`.

mophot's own warnings always reach the console, but the non-actionable
`warnings.warn` noise its dependencies emit on real data — chiefly astropy's
per-frame WCS header "fixups" (`FITSFixedWarning`) when a telescope writes
non-standard or deprecated keywords — is filtered so it does not drown them,
in the worker processes too. Genuinely informative astropy warnings
(`AstropyUserWarning`) are left visible.

## The six steps and their products

| step | reads | writes | re-run cost |
|---|---|---|---|
| 1 `ingest` | FITS headers + pixels | `frames.ecsv` (times, band, airmass, WCS validity + phot_calib's solve provenance when stamped, FWHM, background, QC rejects + quality weights) | cheap |
| 2 `track` | headers, Horizons/positions | `track.ecsv` (frame × target: RA/Dec, x/y, rates, trail endpoints, in-FOV) | cheap (cached queries) |
| 2b `subtract` *(optional, off by default)* | pixels, `track.ecsv` | `subtract/template.fits`, per-frame difference images + `file_sub` in `frames.ecsv` | expensive (image work) |
| 3 `photometry` | pixels | `phot/sources.npz` (every detection × full aperture ladder), `phot/targets.ecsv` (forced target photometry) | **expensive** (`[photometry] n_jobs` parallelises) |
| 4 `calibrate` | tables only | `calib/`: comps census, catalog, per-frame zero points, comp matrix, control stars | seconds |
| 5 `lightcurve` | tables only | `lightcurves/<slug>.ecsv` + control QC + exports | seconds |
| 6 `report` | tables (+ pixels for the video) | `report/`: summary, per-target diagnostics PNG, movie (frame + target/difference cutouts + all diagnostic panels with a time cursor + per-frame star counts) | render time |

Everything in the work dir is plain ECSV (open it in anything) except the
bulky per-frame detection matrices (`.npz`). Every table's metadata records
the pipeline version, writing step, config hash and inputs.

`manifest.json` is the machine-readable twin of `mophot.log`: per-step
status, timings, config hashes, key metrics and warnings. `mophot run`
uses it for **staleness**: a step re-runs iff it is missing, failed, its
config section changed, or an upstream step re-ran.

## Choosing a method

`[calibrate] method` picks how the comparison light is modelled and whether
the curve is tied to a catalog (see [methods.md](methods.md) for how each
one computes its numbers):

| method | comparison model | absolute anchor | use when |
|---|---|---|---|
| `broeg` | common-star ensemble, Broeg weights | none (relative) | best pure lightcurve shape; rotation periods |
| `broeg_zp` | common-star ensemble | one global catalog ZP | shape of `broeg` + a calibrated level |
| `zeropoint` | catalog stars, per frame | per-frame catalog ZP | absolute photometry; sparse/variable comps |
| `selfcal` | all persistent stars (ubercal) | none (relative) | drifting fields without catalog coverage |
| `selfcal_zp` | all persistent stars (ubercal) | one catalog level per night, checked frame by frame | drifting or sparse fields: the `selfcal` shape on a catalog level |

The **field regime** is detected automatically from the WCS drift: on a
*tracked* field a fixed star list is matched through every frame; on a
*drifting* field (non-sidereal tracking) `zeropoint` matches each frame's
detections to the catalog directly and `selfcal`/`selfcal_zp` chain
detections into a star network. `broeg`/`broeg_zp` need common stars and
refuse a drifting field loudly.

**`selfcal_zp`** ties every frame to the others through all the stars they
share (often ten times more than the catalog has), then sets the night's
level with one median over the network's catalog stars: the curve has the
`selfcal` shape and a calibrated level, with that level's error in
`err_abs`. It also fits the per-frame catalog zero points, exactly as
`zeropoint` does, as a check: the lightcurve gets `zp_catalog` and
`zp_check` (catalog minus the zero point used) columns, points where the
two disagree beyond their noise are flagged `ZP_DISAGREE`, and the
metadata gives the check's median, rms, trend over the night and
correlation with the target's curve. A check that follows the curve means
one of the two calibrations puts a zero-point error into it. The check is
as good as the catalog: with a handful of catalog stars per frame its
noise is theirs, and it catches clouds and odd frames rather than slow
drifts of a few mmag. `color_term` does not apply to `selfcal_zp`.

Catalog knobs (`[calibrate]`): `catalog` forces one provider (`refcat2`,
`gaia`, `gaia4`, `apass`, `ps1`, `sdss`); `solar_colors` keeps only solar-colour
calibrators (asteroids reflect sunlight); `color_term` fits a zero-point
colour coefficient; `zp_robust` uses a per-frame median instead of the
weighted mean (kills single-star "sawtooth"); `reject_variable_comps`
drops ensemble stars with a high variability index; `saturation` is the
detector full scale in ADU (default 65535, i.e. 16-bit) — any comparison or
ZP star whose **night-max** peak exceeds 80% of it is excluded (`drop_reason
= "saturated"` in `calib/comps.ecsv`, `peak_max` records the value). Clipped
flux is non-linear, and a star saturated in every frame looks perfectly
constant, so the variability index alone cannot catch it. Set the true
level per instrument via `[observatory.<CODE>.defaults.calibrate]` in the
registry override.

**Gaia synthetic photometry.** `gaia` is the Gaia DR3 Synthetic Photometry
Catalogue (Cousins BVRI and SDSS griz measured directly from the BP/RP
spectra, G ≲ 17.65). Only stars whose `*Flag` is 1 (G and BP−RP inside the
validated standardisation range) are used. It is read from Vizier (I/360)
and, when no Vizier server answers, from the Gaia archives over TAP: the
ESA archive, then Gaia@AIP (`mophot.tap`). An archive that is down, rate
limited or has a full job queue (anonymous users share one queue) is
skipped like an unreachable Vizier server. `gaia4` (`gaiadr4-synth`) is the
Gaia DR4 catalogue (566 million stars, from 2026-12-02), served by the ESA
archive only and therefore opt-in: set `catalog = "gaia4"` to use it (a new
config value, so calibrate re-runs). Its positions are at J2017.5 (DR3:
J2016.0), without proper-motion propagation, as for every catalog; its
Johnson B is incomplete in DR4 (a known issue), its R, V, I and SDSS bands
are not affected.

**Gaia archive accounts.** Each Gaia archive gives anonymous users one
shared job queue, which can stay full for days (it did after DR4's
release); an account gets you a queue of your own. mophot logs in when it
finds credentials, in `~/.netrc` (keep it private: `chmod 600 ~/.netrc`):

```
machine gea.esac.esa.int login <user name> password <password>
machine gaia.aip.de password <API token>
```

The first line is your ESA Gaia archive account (register on
https://gea.esac.esa.int/archive/), the second the API token of your
Gaia@AIP account (https://gaia.aip.de). The environment variables
`MOPHOT_GAIA_ESA_USER` + `MOPHOT_GAIA_ESA_PASSWORD` and
`MOPHOT_GAIA_AIP_TOKEN` take precedence, and `NETRC` points at another
netrc file. Credentials are sent to their own archive only, never written
to the night config or the logs, and do not change any config hash. A
refused login or token is warned about and the query runs anonymously.
When calibrate cannot reach any catalog server it says which archives it
asked anonymously.

**Vizier servers.** All catalog (and VSX) queries go through
`mophot.vizier`, which falls back across mirrors when a server cannot be
reached or is not serving Vizier (DNS failure, timeout, HTTP 5xx, outage
404): astroquery's configured server first (`[vizier] server` in
`~/.astropy/config/astroquery.cfg`), then the CDS master
`vizier.cds.unistra.fr` and the mirrors CDS lists on its home page:
`vizier.idia.ac.za`, `vizier.cfa.harvard.edu`, `vizier.nao.ac.jp`,
`vizier.china-vo.org`. Set `MOPHOT_VIZIER_SERVERS` (comma-separated hosts)
to replace the list. Mirrors do not carry every catalog (CfA has no
RefCat2), so an empty mirror answer is re-checked on the next server; "no
rows" is final only from the CDS master or when every server answered
empty. Empty mirror answers while other servers are down count as
*unreachable*, not as "no stars here". When no server answers, calibrate
fails with "Vizier could not be reached (...)" naming each server and the
reason, instead of "no reference catalog with >= 3 stars". When one catalog
is unreachable but another can be used, calibrate proceeds with a warning
and does **not** cache that stop-gap catalog in `calib/cache`, so
re-running calibrate once Vizier is back chooses among all catalogs again.
The list is deliberately not a night-config key: which server answers does
not change the result, so it does not touch config hashes.

`edge_margin_frac` (default 0.05) drops comps that come within that fraction
of the (smaller) frame dimension of any edge — in **any** frame they are
used, so field drift counts — since vignetting and flat-field residuals
live there (`drop_reason = "edge"`, `edge_min_px` records each comp's
night-min edge distance). Set `0` to disable.

`min_comp_frames_frac` (default 0.9) is how often a comparison star must be
measured to join the ensemble — `1.0` means *every* frame. Requiring every
frame is brittle in a crowded field: the only stars detected in all frames
are the brightest, which are exactly the ones that saturate, so the census
can end up with *no* usable comps. Keeping stars seen in ≥90% of frames and
filling the few gaps (each with the star's median flux scaled by that
frame's transparency, so the ensemble is not biased) rescues those fields.
Stars below the fraction are dropped with `drop_reason = "few_frames"`.

Calibrate matches stars by RA/Dec within 2.5 px, across frames and to the
catalog, so it also checks the frames' WCS: every pair of bright stars
within ~15% of the field votes for its position difference, and a
coherent offset shows up far above chance. The log always gives the
median offset to the catalog (`WCS vs catalog: median offset 0.25"`, also
the `wcs_catalog_offset_arcsec` metric; a few tenths of an arcsecond is
normal). Frames off by more than the tolerance get a warning with the
offset in arcseconds and in pixels, which is the CRPIX error that would
produce it, and the calibrate errors then name it instead of blaming the
field or the catalog.

## Choosing the aperture

Unless it is forced (comets, below), the reported aperture is the rung whose
curve scatters least about its own local trend over `aperture_window_min`
minutes, outliers aside ([methods](methods.md#aperture-photometry)). This sees the
slow errors that the frame-to-frame scatter misses, which mostly favours
somewhat larger apertures than before. Two cases call for a setting:

```toml
[lightcurve]
aperture_scatter = "local"   # or "p2p": the frame-to-frame scatter, as before
aperture_window_min = 45.0   # the local trend's window
```

- **Fast rotators.** The local trend must follow the rotation: with a
  period under about 1.5 h, shorten the window (15–20 min). When the curve
  varies much faster than the window, the frame-to-frame scatter decides on
  its own, and the log and the metadata (`aperture_scatter`) say so.
- **No outlier clipping downstream, or an older reduction to reproduce.**
  The local criterion ignores outliers, so it can choose an aperture with
  more of them; `"p2p"` keeps the whole curve's scatter lowest and gives
  the earlier choice (Eloy's for `broeg`/`broeg_zp`).

## Comet and extended-source photometry

A star (or a bare asteroid nucleus) is a point source, so the default
aperture ladder scales with the seeing — radii in multiples of each frame's
FWHM. A **comet coma is extended**: the flux inside an aperture depends on
the aperture radius, so an FWHM-scaled aperture that breathes with the
seeing measures a seeing-correlated magnitude. Comet photometry instead
fixes the aperture to a **physical on-sky size**:

```toml
[photometry]
fixed_aperture_arcsec = [4, 6, 8, 10, 12, 15]  # ladder in arcsec, not FWHM

[lightcurve]
aperture_arcsec = 10.0     # report at this radius (nearest rung), no scatter search
```

`fixed_aperture_arcsec` measures the ladder at fixed on-sky radii (converted
to pixels with each frame's WCS pixel scale — independent of the seeing),
and `aperture_arcsec` **forces** the reported aperture to the nearest rung
instead of minimising scatter. Forcing matters because
scatter-minimisation would pick the highest-SNR (smallest) aperture and drop
coma flux inconsistently; a comet magnitude is only meaningful at a stated
aperture. The lightcurve gains an `aperture_arcsec` column and the chosen
aperture is recorded in the table metadata (`forced_aperture_arcsec`). All
four methods honour the forced aperture. (`fixed_aperture_px` still exists
for a fixed *pixel* ladder; set only one of the two.)

## Trailed targets and matched-filter photometry

A fast mover trails during the exposure — *if* the mount tracked sidereally.
Track it on the target instead and the target is round while the **stars**
trail. `[photometry] trail` decides the aperture accordingly:

- `auto` (default): a **capsule** (trail geometry from the ephemeris rates,
  nothing fitted) only when the target is genuinely trailed. The photometry
  step checks the field-star elongation recorded by ingest
  (`star_trail_px`/`elong_pa`/`elong_coh`): if the stars are trailed *the
  same way the target moves* — coherent, aligned with the target's motion,
  significant, over enough stars (`trail_coh_min`, `trail_align_deg`,
  `trail_star_frac`, `trail_min_stars`) — the field is target-tracked, the
  target is round, and it gets a **circle**. One regime is fixed per target
  for the night (so its aperture kind never flips mid-curve), recorded under
  `tracking` in the manifest; it falls back to a capsule whenever the star
  shape is unreliable (sparse field), since a capsule cannot miss flux.
- `on`: force a capsule at the ephemeris trail (you tracked sidereally;
  overrides the star-shape test — use on a sparse field).
- `off`: force a circle (you tracked the target).

When the field is target-tracked (the target got a circle) the **comparison
stars trail too**, so they are measured in matching capsules — the ephemeris
trail length along the field's elongation axis — instead of circles, and the
ensemble noise model uses the stadium aperture area. The whole field then
sits on one consistent aperture shape (the diagnostic movie draws the comps
as capsules to match). `on` keeps the comps circular (you asserted the stars
are round).

For
*faint* trailed targets there is a higher-SNR option: **matched-filter
trail photometry**. The photometry step always fits the trail model
(a Gaussian PSF from the frame's measured FWHM, convolved with the known
trail line) to every capsule-measured target and records `flux_mf`,
`flux_mf_err`, `mf_chi` (~1 = clean fit), `mf_dalong` and `mf_dcross` (px
offsets of the best fit along/across the trail — ephemeris-timing and
astrometry diagnostics) in `phot/targets.ecsv`. To *use* it:

```toml
[lightcurve]
flux_model = "trail_psf"
```

The model fluxes are tied to the comparison stars' aperture system by
per-frame point-source fits on bright field stars (recorded in
`sources.npz`), so every calibration method works unchanged; frames without
a usable fit fall back to the aperture value. The gain grows with trail
length — negligible under ~2 FWHM, ~×1.4 at 7 FWHM, ~×1.7 at 15 FWHM of
trail (half a magnitude of effective depth) — so it is the right tool for
fast faint NEAs and pointless for slow bright targets. Switching costs one
`--from lightcurve` re-run.

## Errors and flags

Two error columns, kept separate end to end: `err_pho` is the
per-point photometric error (CCD model + scintillation, rescaled to the
observed frame-to-frame noise, robustly: a few bad frames stay outliers
instead of inflating every error of the night; `rescale_errors = false`
keeps the model's errors); `err_abs` is the calibration error (ZP fit or
single-anchor uncertainty) — empty for relative methods. The red-noise
`beta` (Pont 2006) is recorded in the table metadata and inflates binned
errors.

Nothing is silently dropped: points carry `flags` (strings) and
`flag_bits` (bitmask): `INVALID` 1, `CONTAMINATED` 2, `LOW_SNR` 4,
`HIGH_AIRMASS` 8, `BAD_FWHM` 16, `POOR_ZP` 32, `TRAILED` 64,
`REFINED_CENTROID` 128, `SUBTRACTED` 256 (a would-be-contaminated point
rescued by star subtraction — see below), `ZP_DISAGREE` 512 (`selfcal_zp`:
the frame's catalog zero point is more than 4 sigma off the self-calibrated
one, after removing the night's median difference). `HIGH_AIRMASS`/`BAD_FWHM`
thresholds come from `[ingest] max_airmass` / `max_fwhm_factor` (0 = off);
`LOW_SNR`/`POOR_ZP` from `[lightcurve] snr_min` / `max_zp_err`.

Each target also gets a **control star** — a comparison of similar
brightness reduced exactly like the target (`lightcurves/<slug>.control.ecsv`):
measured in the target's aperture and given that aperture's zero point.
For catalog methods its residual vs the catalog magnitude reports accuracy;
for relative methods its rms reports repeatability. The rms comes twice: the
std, and the biweight scale ("robust"), which a single bad frame does not
set. When the two differ by much, look at the control curve before
doubting the night.

## Multiple targets and bonus discovery

One run = one field + night + instrument, any number of targets. List them
as `[[targets]]` blocks (the first is the *primary*: it names the work
dir); `[target]` is shorthand for a single entry. Providers are inferred:
a Horizons designation, a `positions` file (`jd, ra, dec` columns,
interpolated), or fixed `ra`/`dec` (variable stars).

Known objects can be discovered automatically (`[track]`):

```toml
[track]
skybot = true            # known movers in the FOV (IMCCE SkyBoT cone search)
skybot_maglimit = 20.0
vsx = true               # known variable stars (AAVSO VSX)
vsx_maglimit = 17.0
```

Discovered objects become bonus targets (`origin` `skybot`/`vsx` in
`track.ecsv` and the manifest): full lightcurves and control QC, but no
`.rst`/ALCDEF exports and only the lightcurve panel in the report.
Duplicates of configured targets are skipped. Discovery of *unknown*
movers is out of scope. Every target's track is excluded from ensembles by
construction (`near_target`), so a variable star can never contaminate its
own calibration.

## Star subtraction (optional)

When a target crosses field stars during the night, its aperture photometry
is poisoned for those frames (`CONTAMINATED`). Enable the `subtract` step to
remove the stars instead of just flagging:

```toml
[subtract]
enabled = true
```

The step builds one deep, **target-masked**, background-free template of the
field from all good frames (flux-scaled, sigma-clipped, quality-weighted),
PSF-matches it to each frame (Alard–Lupton; `backend = "naive"` for
scale-only) and subtracts. Moving targets are then force-photometered on the
difference images — where the crossed star is gone — while detections,
comparison stars and zero points keep coming from the original frames. The
template is reprojected onto each frame's own pixel grid, so the target's
pixels are never resampled.

Details worth knowing:

- **Both field regimes work.** A tracked field stacks onto the reference
  frame's own grid. A drifting field (the mount repoints on the target
  between exposures) gets the **strip-mosaic template**: the grid is the
  union footprint of all frames — a thin strip, since drift is nearly
  linear — and flux scaling is *chained* through frame-to-frame overlaps
  (no single frame covers the strip). What bounds template quality there is
  per-sky-pixel **dwell** (frames covering each sky position ≈ FOV / drift
  per frame), not total drift: a night drifting 5 FOV over 400 frames still
  stacks ~80 frames per pixel. `min_dwell` is the guardrail — below it (a
  fast mover crossing the field in a handful of frames) the step declines
  loudly and photometry falls back to forced apertures + `CONTAMINATED`
  flags.
- A target that barely moves on the sky (a fixed variable star) would punch
  a permanent hole in the template — it stays in the template and keeps its
  original-frame photometry automatically.
- Rescued points are flagged `SUBTRACTED` instead of `CONTAMINATED` and
  count as clean; `phot/targets.ecsv` keeps the contaminated original
  measurement in `flux_orig` for comparison.
- Per-frame diagnostics land in `frames.ecsv`: `kernel_sum` (photometric
  scale template→frame, a transparency proxy), `diff_rms`, `sub_chi`
  (~1 = stars subtracted to the noise).
- Knobs: `mask_radius_fwhm`, `kernel_size`, `spatial_order` (kernel
  variation across wide detectors), `n_stamps`, `max_stack_gb` (larger
  nights stack in row bands to bound RAM), and **`n_jobs`** — the step is
  the slowest one on full-frame data, so set `n_jobs` to your core count
  to register and subtract frames in parallel (near-linear speedup; ~4× on
  4 cores).

## Exports

The pipeline's *products of record* keep stable machine names
(`lightcurves/<slug>.ecsv`, `<slug>.control.ecsv`) — they are the files-as-API
the steps read. The *deliverables* you take away carry an informative
**night stem**: `<id>_<IAU code>_<night date>_<filter>` — e.g.
`15624_I40_2026-07-09_R.rst`. The date is the **start of the night**
(anything between one UT noon and the next gets the evening's date), so an
after-midnight-UT start still carries the previous day, matching the usual
night-folder convention. Next to each configured target's `.ecsv`:

- `<stem>.rst` — `targetname epoch mag err_abs err_pho filter band texp
  observatory`, the format `phot_lightcurves` reads. Relative methods leave
  `err_abs`/`band` empty on purpose (no photometric calibration).
- `<stem>_alcdef.txt` — one ALCDEF v2 session (`[metadata]` fills observer,
  contact and telescope fields; `DIFFERMAGS` reflects the method).
- `<stem>.npz` — arrays incl. the beta-inflated binned curve.

The diagnostics figure (`report/<stem>.png`) and the movie
(`report/<stem>.mp4`) use the same stem; the manifest records each target's
stem under the lightcurve step's metrics.

## Caches and offline re-runs

Horizons ephemerides, catalog cones, SkyBoT and VSX queries are all cached
under `work/calib/cache/`. A re-run with unchanged inputs touches no
network — iterate on a plane.

## Observatory registry

Instrument constants (gain, read noise, aperture, elevation), telescope
aliases, header-keyword lists and the filter→band map live in a bundled
TOML registry. Add your telescope in an override file (first found wins):
`--obs-config PATH` → `$MOPHOT_OBSERVATORIES` →
`~/.config/mophot/observatories.toml`. Your file only needs the keys you
change; `[observatory.<CODE>.defaults.<section>]` blocks can even change
run-config defaults per instrument.

## Troubleshooting

- *"Could not determine an IAU observatory code"* — set
  `[ingest] observatory = "<code>"` or add your telescope's aliases to the
  registry override.
- *"no reference catalog with >= 3 stars"* — check the band (filter→band
  mapping), force a denser catalog, or use a relative method.
- *"the frames' WCS is off from the … catalog by 18.8-19.0", as if CRPIX
  were off by (+16.1, +23.9) px"* or *"the frames' WCS disagree"* — the
  frames' astrometry is wrong, so stars cannot be matched (and the target
  aperture misses the target too). Re-plate-solve the frames. A pixel
  offset equal to the overscan trim means the frames were trimmed without
  shifting CRPIX, as phot_calib did before 2026-07-12: re-reduce them with
  a current phot_calib. When the sky offset turns around during the night,
  a meridian flip turned that one pixel error into opposite sky offsets.
- *"method 'broeg' needs a common-star ensemble but the field drifts"* —
  non-sidereal night: use `zeropoint`, `selfcal` or `selfcal_zp`.
- *"The self-calibration network falls apart into N pieces that share no
  star"* — on a drifting night with `selfcal`, a gap (clouds, a meridian
  flip) lasted longer than the field takes to cross the detector, so the
  frames before and after share no star and nothing ties their levels
  together. The largest piece is kept and the others are blanked (their
  points have no magnitude); `selfcal_zp` puts each piece on the catalog
  level instead, and `zeropoint` calibrates every frame against the
  catalog.
- *"median footprint overlap is N frame(s) < [subtract] min_dwell"* — the
  field drifts too fast for a clean template (a fast NEO crossing the FOV
  in a handful of frames): disable `[subtract]` and rely on the
  `CONTAMINATED` flags, or lower `min_dwell` if you accept a shallower
  template.
- *"only N usable kernel stamps"* — the field is too sparse for the kernel
  fit: lower `[subtract] spatial_order` (0 = one kernel for the whole
  frame) or `min_stamps`.
- *"every frame was rejected"* — read `frames.ecsv`'s `reject_reason`
  column (bad WCS, too few stars, insane FWHM).
- A step keeps re-running? `mophot status work/` shows each step's config
  hash; any `--set` touching its sections marks it stale — that is the
  design working.

## Golden-dataset regression

Recorded real nights guard against regressions the synthetic tests cannot
see. Point `MOPHOT_GOLDEN` at a directory of spec files (see
`tests/golden/test_golden.py` for the format) and run `pytest tests/golden`.
