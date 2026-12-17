# The work directory: every file and how to read it

One run = one field/pointing + one night + one instrument, with one or more
targets. Everything the pipeline knows ends up in the *work directory* —
plain [ECSV](https://docs.astropy.org/en/stable/io/ascii/ecsv.html) tables
you can open in anything, except the bulky per-frame detection matrices
(`.npz`). Every table's metadata records the pipeline version, the step that
wrote it, its config hash and its input files, so any product can be traced.

```
work/
├── night.toml            # your config (and night.toml.resolved: with defaults)
├── manifest.json         # per-step status, hashes, metrics, warnings
├── mophot.log            # the full human-readable run log
├── frames.ecsv           # one row per frame (QC, times, conditions)
├── track.ecsv            # one row per frame × target (positions, rates)
├── subtract/             # (optional step) template + difference images
├── phot/
│   ├── targets.ecsv      # forced target photometry, all apertures
│   └── sources.npz       # per-frame detection lists + fluxes
├── calib/
│   ├── zeropoints.ecsv   # per-frame zero points (or ubercal terms)
│   ├── comps.ecsv        # comparison/calibrator star census
│   ├── catalog.ecsv      # the reference catalog actually used
│   ├── control.ecsv      # control star per target and frame, every aperture
│   └── cache/            # Horizons / catalog / SkyBoT / VSX query caches
├── lightcurves/
│   ├── <slug>.ecsv       # THE product of record, one per target
│   ├── <slug>.control.ecsv          # its control star
│   └── <stem>.rst / _alcdef.txt / .npz   # deliverable exports
└── report/
    ├── summary.txt
    ├── <stem>.png        # per-target diagnostics figure
    └── <stem>.mp4        # the movie
```

`<slug>` is the filesystem-safe target name (stable machine name, the
files-as-API the steps read); `<stem>` is the informative night stem
`<id>_<IAU code>_<night date>_<filter>` used for deliverables and report
files.

## `frames.ecsv` — one row per frame

Written by ingest; later steps append columns.

| column | meaning |
|---|---|
| `file` | the FITS frame |
| `jd_mid`, `exptime`, `filter`, `band`, `airmass` | as observed (`band` via the registry's filter→band map) |
| `fwhm_px`, `ellipticity`, `bkg_median`, `bkg_rms`, `nstars`, `sat_frac` | measured image quality |
| `star_trail_px`, `elong_pa`, `elong_coh` | field-star elongation — the trailing diagnostic. `star_trail_px` is the median `major − minor` axis length (≈0 for round stars, ≈ the trail length when the field is trailed); `elong_pa` its position angle (deg, `[0, 180)`, same convention as the ephemeris trail); `elong_coh` in `[0, 1]` how aligned the per-star elongations are (high only when a common cause — non-sidereal tracking — stretches every star the same way). Round sidereal field → small `star_trail_px`, low `elong_coh`; target-tracked field → large coherent trail along the target's motion axis |
| `wcs_ok` | the header WCS parsed and is non-degenerate |
| `plate_solved`, `wcs_rms_arcsec`, `wcs_nmatch` | the astrometric provenance stamped by phot_calib (`PLTSOLVD`/`WCSRMS`/`WCSNMTCH` keywords); frames solved elsewhere carry False/NaN/−1 |
| `quality_weight` | continuous 0–1 weight used downstream |
| `rejected`, `reject_reason` | hard rejects, with the reason (`wcs`, too few stars, insane FWHM) |
| `n_detected` | appended by photometry |
| `zp`, `zp_err`, `n_zp_stars` | appended by calibrate (catalog methods) |
| `file_sub`, `kernel_sum`, `diff_rms`, `sub_chi` | appended by the optional subtract step |

This is the first table to read when something looks wrong: the
`reject_reason` column tells you *why* frames dropped out.

## `track.ecsv` — one row per frame × target

`target` (slug), `origin` (`config`/`skybot`/`vsx`), `file`, `ra`, `dec`,
`x`, `y`, sky-motion rates, `trail_px`, `predicted_v`, phase angle `alpha`,
helio/topocentric ranges `r`/`delta`, `in_fov`, and — when centroid
refinement is on — `x_refined`/`y_refined`/`refined` (predictions are never
overwritten).

## `phot/targets.ecsv` — forced photometry

Per frame × target: the full flux ladder (one column block per aperture),
`flux_err`, `sky`, `aperture_kind` (`circle`/`capsule`), the radii actually
used, `valid`, `contaminated`, and the position measured. Trailed targets
additionally carry the matched-filter block: `flux_mf`, `flux_mf_err`,
`mf_chi` (~1 = clean fit), `mf_dalong`, `mf_dcross` (best-fit offsets
along/across the trail — ephemeris-timing and astrometry diagnostics).
When the subtract step rescued a contaminated point, `flux_orig` keeps the
original (contaminated) measurement for comparison.

## `calib/` — the calibration products

**`zeropoints.ecsv`**: per frame — `zp`, `zp_err`, `n_used`, method. A
healthy catalog-calibrated night has a smooth `zp` vs time (transparency)
and small `zp_err`; single-frame spikes usually mean few catalog stars or
clouds. `selfcal_zp` adds `zp_anchor` (the frame's catalog level),
`zp_catalog`, `zp_catalog_err` and `n_catalog` (the per-frame catalog fit it
is checked against), all at the reference aperture.

**`comps.ecsv`**: every candidate comparison/calibrator star — position,
catalog magnitude/colour, variability index, weight, and `kept` with a
`drop_reason` when not: `saturated` (night-max peak above 80% of the
saturation level; `peak_max` records it), `edge` (`edge_min_px` records the
night-min edge distance), `few_frames`, `variable`, `near_target` (on any
target's track — excluded by construction so a target can never calibrate
itself). If your ensemble came out small, this table says exactly where the
stars went.

**`catalog.ecsv`**: the reference catalog rows actually used, after
provider selection and band transforms — check it when a zero point looks
anchored to the wrong photometric system.

## `lightcurves/<slug>.ecsv` — the product of record

One row per usable point:

| column | meaning |
|---|---|
| `epoch_jd` | mid-exposure epoch (JD) |
| `mag` | calibrated (catalog methods, `selfcal_zp`) or relative (broeg/selfcal) magnitude |
| `err_pho` | per-point photometric error (CCD model + scintillation, rescaled by `noise_ratio` unless `rescaled` is false) |
| `err_abs` | calibration error (ZP uncertainty) — empty for relative methods, on purpose |
| `flux_rel`, `snr` | the underlying flux and its signal-to-noise |
| `zp`, `zp_err` | the per-frame zero point applied (catalog methods) |
| `zp_ref` | the frame's zero point in the reference aperture (nearest 1.5 FWHM, `ref_aperture` in the metadata), the same rung every night: a transparency measure for cloud cuts, which `zp` is not, since it depends on the reported aperture |
| `zp_catalog`, `zp_check` | `selfcal_zp` only: the per-frame catalog zero point in the reported aperture, and it minus `zp` |
| `airmass`, `fwhm`, `exptime`, `filter`, `band` | per-point context |
| `flags`, `flag_bits` | per-point quality flags — see the [user guide](guide.md#errors-and-flags) for the bit values |
| `aperture_fwhm` / `aperture_px` / `aperture_arcsec` | the aperture the point was measured with |

Table metadata records the target, origin, observatory, method, catalog,
band, the night's frame-to-frame scatter in mmag (`scatter_mmag`, the
std of the consecutive differences over √2, and `scatter_robust_mmag`, the
same with the biweight scale, which a few bad frames do not set), the
observed over predicted noise `noise_ratio` and whether the errors were
rescaled by it (`rescaled`), the red-noise `beta`, the reported and
reference apertures (`best_aperture`, `ref_aperture`, rung indices), and
how the aperture was chosen (`aperture_scatter`, with `aperture_window_min` when
`"local"` decided, or `forced_aperture_arcsec`); `selfcal_zp`
adds the catalog level (`zp_single`, `zp_single_err`) and the check's
`zp_check_median_mmag`, `zp_check_rms_mmag`, `zp_check_trend_mmag_per_h`,
`zp_check_corr` (with the target's curve) and `zp_check_n_disagree`. The control
star's curve sits next to it (`<slug>.control.ecsv`), measured in the
target's aperture with that aperture's zero point: for catalog methods
its residual against the catalog magnitude measures *accuracy*; for
relative methods its rms measures *repeatability*. The lightcurve's
metadata carries both (`control_residual_mmag`, `control_rms_mmag`, the
std, and `control_rms_robust_mmag`, the biweight scale, which a single bad
frame does not set), as does the control file's (`residual_median`,
`rms`, `rms_robust`, in mag).

**Deliverables** next to it, per configured target: `<stem>.rst`
(`targetname epoch mag err_abs err_pho filter band texp observatory` — the
format phot_lightcurves reads; relative methods leave `err_abs`/`band`
empty), `<stem>_alcdef.txt` (one ALCDEF v2 session), and `<stem>.npz`
(arrays including the beta-inflated binned curve).

## `manifest.json` — the machine-readable run record

The twin of `mophot.log`; `mophot status work/` pretty-prints it. One record
per step:

```json
{
  "pipeline": "mophot 0.1.0",
  "target": "1997 NC1", "observatory": "I40",
  "targets": {"1997_NC1": "config", "2005_GN59": "skybot"},
  "steps": {
    "photometry": {
      "status": "done",
      "started": "2026-07-05T21:14:02", "duration_s": 214.6,
      "config_hash": "a1b2c3", "upstream_hash": "9f31d0",
      "inputs": ["frames.ecsv", "track.ecsv"],
      "outputs": ["phot/targets.ecsv", "phot/sources.npz"],
      "metrics": {"n_frames": 412, "n_contaminated": 37,
                   "median_fwhm_px": 3.4},
      "warnings": ["frame 353: FWHM spike 9.8 px"]
    }
  }
}
```

The hashes are what drives resuming: a step re-runs iff it is missing,
failed, its config section changed (`config_hash`), or an upstream step
re-ran (`upstream_hash`). Warnings collected per step are replayed in the
end-of-run summary, so nothing scrolls away.

Alongside `steps`, top-level keys record per-run facts: `tracking`
(`{slug: {mode: "sidereal"|"nonsidereal", star_trail_px, elong_coh,
align_deg, ephem_trail_px, n_stars}}`) — the aperture regime the photometry
step chose for each target from the field-star elongation (sidereal → the
target trails → capsule; non-sidereal/target-tracked → the target is round →
circle); `subtract`, `control` similarly. On a target-tracked night the
field stars trail the same way, so the **comparison stars are measured in
matching capsules** too (length = the ephemeris trail; recorded per frame in
`sources.npz` as `comp_trail`), and the calibration noise model uses the
stadium aperture area accordingly.
