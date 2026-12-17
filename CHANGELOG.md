# Changelog

Notable changes, newest first; the [docs/](docs/) pages describe the
pipeline as it is. Releases get a version heading when one is cut.

## Unreleased — calibrate names a wrong WCS; scikit-image notices; selfcal network and apertures; selfcal_zp; aperture choice; robust error rescale; zp_ref; robust control rms

- **The control star's rms has a robust twin.** The control rms is the
  std of the star's magnitudes, so one bad frame can make a good night
  look broken: on 1998 WT24 (TRAPPIST-North 2026-12-15, `selfcal_zp`) a
  single frame 1.8 mag off made it 325 mmag. `control_rms_robust_mmag`
  (lightcurve metadata and metrics; `rms_robust` in the control file) is
  the biweight scale of the same magnitudes, 19 mmag there; the log line
  and the report's control panel show both.

- **New lightcurve column `zp_ref`: the zero point in the reference
  aperture.** `zp` is the zero point in the reported aperture, so a smaller
  aperture lowers it by the light it loses, and a cloud cut on `zp` across
  nights flags apertures instead of clouds: on TRAPPIST-North 2026-11-29
  for 2P/Encke the chosen 0.44 FWHM aperture put `zp` 1.06 mag below the
  clear-sky level, and a 1 mag cut flagged 21 of the 27 frames. `zp_ref`
  is the same zero point in the reference aperture (nearest 1.5 FWHM,
  metadata `ref_aperture`), the same rung every night.

- **The reported aperture is chosen by its scatter about the curve's local
  trend.** Every method used to pick the aperture with the lowest
  frame-to-frame scatter (Eloy's for `broeg`/`broeg_zp`), which misses the
  errors slower than the cadence (the seeing-driven light lost outside a
  small aperture, stars drifting through a large one) and weighs a single
  bad frame or a jump across a gap squared. The new default
  (`[lightcurve] aperture_scatter = "local"`) scores each aperture by the
  biweight scale of leave-one-out residuals about a local quadratic over
  `aperture_window_min` = 45 minutes. On the 19 2P/Encke TRAPPIST nights
  of 2026, scored by the residual rms about a per-night rotation fit after
  clipping outliers, the chosen aperture is on average 3.1% above the best
  one (at worst 15%) instead of 10.6% (57%), and the best on 9 nights
  instead of 6; on TRAPPIST-North 2026-11-13 `zeropoint` and `selfcal`
  move from 1.9 and 1.5 px to 2.35 px, the best aperture for both. Two
  limits: it ignores outliers, so without clipping the whole curve's rms
  is higher (15% against 7% above the best); and a rotation of the order
  of the window
  cannot be told from noise, so when the best aperture's local scatter
  exceeds 1.5 times its frame-to-frame scatter the old criterion decides.
  The lightcurve metadata `aperture_scatter` names the criterion that
  decided; `aperture_scatter = "p2p"` restores the previous choice.

- **The photometric errors are rescaled by a robust noise ratio.**
  `rescale_errors` multiplied `err_pho` by the whole night's std of
  consecutive differences over the median predicted error, so a few bad
  frames (a cloud, a star crossing) or a jump across a gap inflated the
  errors of every other frame of the night. With the new aperture choice,
  which no longer avoids the apertures with a few bad frames, that factor
  is 2.0–2.2 on four of the 17 rescaled 2P/Encke nights, and 3.7 on
  TRAPPIST-North 2026-11-13 with `selfcal_zp`. It is now the biweight
  scale of the consecutive differences, each divided by its predicted
  sigma: 0.77–1.79 on the 17 nights, 1.17 on 2026-11-13. The bad frames
  stay outliers for the flags and the downstream clipping. The metadata
  records the factor as `noise_ratio` (also for `zeropoint`, whose errors
  are not rescaled) and adds `scatter_robust_mmag`, the robust
  counterpart of `scatter_mmag` (26.0 against 73.5 mmag on 2026-11-13);
  the log line and the plot title show both.

- **New method `selfcal_zp`: the `selfcal` shape on a catalog level, and
  a frame-by-frame check against the catalog.** `selfcal` ties the frames
  together through all the stars they share; `selfcal_zp` then sets each
  piece of that network on the catalog system with one median over its
  catalog stars (`err_abs` is that median's error), so the curve is
  calibrated like `zeropoint`'s without taking on the noise of a per-frame
  fit to a few catalog stars, and a gap no longer drops frames. The
  per-frame catalog zero points are still fitted, as a check: new
  lightcurve columns `zp_catalog` and `zp_check`, a `ZP_DISAGREE` flag
  (bit 512) where the two disagree by more than 4 sigma, and metadata on
  the check's level, scatter, trend and correlation with the curve (a
  zero-point error one of the two calibrations would put into it). The
  diagnostics figure plots the catalog zero points over the
  self-calibrated ones. On 2P/Encke TRAPPIST-North 2026-11-13 (14 of the
  415 chained stars in Gaia DR3 synthetic photometry): level ±8 mmag, the
  check flags 6 frames under the clouds that end the night; elsewhere its
  half-hour medians wander between -14 and +40 mmag, most likely as the 5
  or so catalog stars per frame come and go. `color_term` does not apply
  to `selfcal_zp`.
- **`selfcal` reports the target in its best aperture.** The ubercal ties
  the frames together at the reference aperture, and only that aperture
  had a zero point, so `selfcal` always reported there. Every aperture now
  gets one: the reference aperture's plus the frame's aperture correction,
  measured on the network's own stars (the median of `m_ref − m_a` over
  the brighter half of each frame's stars). The reported aperture is the
  one with the lowest point-to-point scatter, as for `zeropoint`, and the
  correction's error adds to each point's `err_pho`. On 2P/Encke
  TRAPPIST-North 2026-11-13 the scatter drops from 94 mmag (3.6 px) to
  33 mmag (1.5 px); before the clouds that end the night, the
  self-calibrated curve is less noisy than `zeropoint`'s (per-frame
  catalog zero points, 9–14 Gaia stars) in every aperture up to 8 px:
  25.9 against 28.3 mmag at each method's best aperture. This also
  fixes `selfcal` in comet mode: with `aperture_arcsec` or
  `min_aperture_px` ruling out the reference aperture, the lightcurve step
  crashed ("max() iterable argument is empty").
- **`selfcal` no longer puts arbitrary jumps into drifting nights.** The
  frames of a drifting night are tied together only through the stars
  they share, and two things could cut that chain, after which the
  offset across the cut was whatever the least-squares solver's
  minimum-norm solution happened to give:
  - *The outlier clipping.* It started from each star's median magnitude
    over the frames it is in, which carries the transparency of that
    stretch of the night, so good observations were clipped; where a frame
    shared two or three stars with the next, that cut the chain. On
    simulated drifting chains with frame-to-frame transparency changes
    of 5%, 4 runs in 20 came out 47 mmag to 1.5 mag off. The start is now
    a median polish (star and frame medians alternated until they settle),
    and the clipping keeps any observation that is the last link between
    two parts of the network: 0 runs in 20, within 3 mmag.
  - *A real gap* (clouds, a meridian flip) longer than the field takes to
    cross the detector: the frames before and after share no star, and
    no relative method can tell their offset. Each piece is now fixed by
    its own mean zero point, `selfcal` keeps the largest and blanks the
    others (their points have no magnitude, so the exports skip them),
    and a warning names the pieces with their UT ranges. New calibrate
    metrics `network_pieces` and `frames_dropped`.
- **The `selfcal` control star on a drifting field matches the target's
  brightness.** It is the chained star whose magnitude is closest to the
  target's, but the star magnitudes carried an arbitrary offset (the zero
  points were shifted to mean 0, the magnitudes not). On 2P/Encke
  TRAPPIST-North 2026-11-13 the control was 3.4 mag brighter than the
  comet and seen in 25 of 123 frames; it is now within 0.1 mag and seen in
  66, so its rms (88 mmag) says what a star as faint as the target gives.
- **Calibrate checks the frames' WCS and says when it is wrong.** Stars
  are matched by RA/Dec within 2.5 px, so frames whose WCS is off by more
  than that lose their comparison stars and catalog magnitudes, and the
  target aperture, placed through the same WCS, misses the target.
  Calibrate then failed with "zero-point fit failed on (almost) every
  frame — too few catalog matches?" or "only N usable comparison stars —
  field too sparse", which pointed elsewhere. A new `calib/wcs_check.py`
  measures each frame's offset to the catalog and to the reference frame
  (pairs of bright stars vote for their position difference). The log
  always gives the median catalog offset (and the metric
  `wcs_catalog_offset_arcsec`). An offset beyond the tolerance gets a
  warning in arcseconds and pixels (the equivalent CRPIX error), with a
  note when it turns around on the sky (a meridian flip), and the errors
  name it. The case that prompted this: a TRAPPIST-South night reduced
  with phot_calib before 2026-07-12, which trimmed the overscan without
  shifting PinPoint's CRPIX. Every frame was 19" off Gaia,
  as if CRPIX were off by (+16.1, +23.9) px for a trim of (16, 24), and the
  meridian flip put the two halves of the night 38" apart.
- **No more scikit-image 0.26 deprecation notices on the console.** mophot
  read three detection properties by their old names (`major_axis_length`,
  `minor_axis_length`, `max_intensity`) and now uses the current ones; the
  values are the same. eloy's own `binary_opening is deprecated` is silenced
  around its detection call, that message only.
- **scikit-image is capped below 0.28**, the release that removes
  `binary_opening`: eloy 0.0.11b0 (the latest) imports it, so mophot would
  stop starting. Lift the cap once eloy has moved off it.

## 2026-12-11 — astropy ≥ 7.2

- **astropy 7.2 or newer is required (was 6.0).** numpy 2.4 removed
  `np.in1d`, which every astropy before 7.2 uses at import. A `pip install`
  of mophot into an environment with numpy 1.x and astropy 7.0/7.1 (an
  Anaconda base) upgraded numpy to the latest 2.x for photutils & co. but
  kept astropy, so `mophot --version` died with `module 'numpy' has no
  attribute 'in1d'`. pip now upgrades astropy too; an environment already
  in that state is repaired by `pip install "astropy>=7.2,<8"` (twirl, via
  eloy, wants astropy < 8). The lock file already had 7.2.2.

## v0.2.0 (2026-12-03) — Vizier mirror fallback, Gaia archives, control-star fix

- **photsuite-core 0.2.0.** The git dependency is pinned to `v0.2.0` (site
  coordinates in the registry), the release phot_lightcurves needs: both
  packages in one environment must name the same tag.
- **The control star's residual mixed two apertures (fix; QC only).**
  Calibrate stored the control star's series in the reference aperture
  (nearest 1.5 FWHM), and the `zeropoint` / `broeg_zp` solvers gave it the
  zero point of the *target's* best aperture. Zero points are per aperture,
  so `control_residual_mmag` read the aperture correction between the two:
  up to -0.56 mag on the 19 2P TRAPPIST nights of 2026-10/12 (target
  aperture 3-6 px), where 17 nights are within 60 mmag with matching
  apertures; the rms picked up its seeing dependence (153 mmag on TN
  2026-11-13), and `selfcal`'s rms likewise. `calib/control.ecsv` now carries the control
  in every aperture (`m_inst_ap`; `m_inst` stays the reference one) and
  every solver measures it in the target's aperture. Target lightcurves are
  unchanged. Re-running `lightcurve` on an older run gives the
  reference-aperture residual (paired with its own zero point); `--from
  calibrate` gives the target-aperture one.

- **Gaia-synth kept the wrong stars (fix; changes calibrations).** The
  Gaia DR3 synthetic photometry `*Flag` is 1 when a star's G and BP-RP lie
  in the validated standardisation range and 0 when its magnitude is an
  extrapolation (Montegriffo et al. 2023, Sect. 6.2; Vizier I/360 copies
  the archive values). `_gaia_synth_band` kept only flag 0, i.e. the ~6%
  extrapolated stars, and dropped the 94% validated ones, so Gaia-synth
  looked sparse and lost the direct-band choice to RefCat2/APASS9 (every 2P
  TRAPPIST night of 2026-10/11 was calibrated on APASS9; TS 2026-11-29 got
  a 4-star Gaia-synth table). Validated stars are now kept. The catalog
  cache key is bumped (`catalog-v6`), so a re-run of calibrate re-queries
  instead of reusing a table chosen by the old rule; finished nights are
  not re-run by themselves (the night config hash is unchanged).
- **Gaia synthetic photometry from the Gaia archives when Vizier is down.**
  New `mophot.tap` runs asynchronous TAP jobs on the ESA Gaia archive, then
  Gaia@AIP, with the same honest-failure rules as `mophot.vizier`: network
  errors, HTTP 5xx/404/408/429 (the ESA archive rate-limited everything on
  2026-12-02) and job time-outs move on to the next service and are
  remembered for 10 min; a rejected query is raised, not taken for an
  outage. `GaiaDR3-synth` is still read from Vizier I/360 first and falls
  back to `gaiadr3.synthetic_photometry_gspc` (joined with `gaia_source`
  for positions, nearest rows first) only when no Vizier server answers;
  the rows are renamed to the Vizier columns so both paths share one
  extractor. An unreachable everything raises `VizierUnreachable` naming
  every Vizier server and TAP service tried.
- **A full Gaia archive job queue is "busy", not "bad query".** Both
  archives give anonymous users one shared job queue, and after DR4's
  release other people's jobs kept them full (2026-12-03). The ESA archive
  says so with HTTP 429, Gaia@AIP with an HTTP 400 "Too many active jobs",
  which `mophot.tap` took for a rejected query: the catalog was skipped and
  calibrate failed with "no reference catalog with >= 3 stars". A queue-full
  answer (any status) now counts as a busy service: the next one is asked,
  and with all busy calibrate reports the catalog unreachable, e.g.
  `gaia.aip.de: HTTP 400 (job queue full)`. Other HTTP 400s are still
  rejected queries.
- **Gaia DR4 synthetic photometry, opt-in.** New catalog `gaia4_synth`
  (`GaiaDR4-synth`; `catalog = "gaia4"`), read from the ESA archive's
  `gaiadr4.synthetic_photometry_gspc` (566 million stars vs 219 million in
  DR3; released 2026-12-02). Not in the default hierarchy. DR4 known issue:
  its Johnson B is incomplete; R, V, I and SDSS are not affected.
- **Gaia archive logins.** Anonymous users share one job queue per Gaia
  archive, and after DR4's release it stayed full for days (2026-12-03:
  ESA "maximum number of jobs ... in the queue (50)", Gaia@AIP "Too many
  active jobs"). `mophot.tap` now logs in when credentials are found, from
  `MOPHOT_GAIA_ESA_USER`/`MOPHOT_GAIA_ESA_PASSWORD`/`MOPHOT_GAIA_AIP_TOKEN`
  or `~/.netrc` by host name: the ESA archive through its form login
  (session cookie, as `astroquery.gaia`), Gaia@AIP with an API token. One
  login per process; a refused login or token is warned about and the query
  runs anonymously. Credentials go to their own archive only and stay out
  of the config and logs (no config hash change). Calibrate's "unreachable"
  error now names the archives it asked anonymously and points to the guide.
  Tests never see the developer's credentials (`NETRC` and the variables are
  masked in `conftest.py`).
- **An unreachable Vizier is no longer reported as "no stars".**
  `catalogs._query_one` swallowed every exception and returned `None`, so a
  DNS failure read as `no reference catalog with >= 3 stars in band 'R'`
  (2P, TRAPPIST-South 2026-11-05/12, during a CDS Vizier outage). Network
  failures now raise `mophot.vizier.VizierUnreachable`; `query_catalog`
  re-raises it when no catalog could be used, and calibrate turns it into a
  `StepError` naming every server tried and why it failed. Other query
  failures (malformed answer, missing column) are logged as warnings
  instead of silently skipped.
- **Automatic mirror fallback.** New `mophot.vizier.query_region` tries
  astroquery's configured server, then `vizier.cds.unistra.fr`,
  `vizier.cfa.harvard.edu`, `vizier.iucaa.in` (override with
  `MOPHOT_VIZIER_SERVERS`). DNS/connect/timeout errors, HTTP 5xx and
  outage-page 404/408/429 move on to the next server; a failed server is
  skipped for 10 min. An empty answer from a mirror is re-checked on the
  next server (CfA lacks ATLAS RefCat2); only the CDS master's empty answer
  is final. The VSX lookup in `track` uses the same path and fails with a
  clear `StepError` when Vizier is unreachable. No config key, so config
  hashes and finished runs are unaffected.
- **Mirror list follows CDS.** The built-in list is now the CDS master
  followed by the mirrors CDS lists on https://vizier.cds.unistra.fr/:
  `vizier.idia.ac.za`, `vizier.cfa.harvard.edu`, `vizier.nao.ac.jp`,
  `vizier.china-vo.org`. `vizier.iucaa.in`, not listed by CDS, is dropped
  (add it back via `MOPHOT_VIZIER_SERVERS`). IDIA comes first: it served
  APASS9 during the 2026-11/12 CDS outage, when the old list offered only
  CfA and IUCAA.
- **An empty mirror answer no longer passes for "no stars" while other
  servers are down.** On 2026-12-02 (2P TS 2026-11-29) CDS answered 404,
  IUCAA timed out and CfA, which carries neither RefCat2 nor APASS9, said
  "no rows": both catalogs were dropped as starless and a 4-star Gaia-synth
  table was chosen and cached. "No rows" is now trusted only from the CDS
  master or when every server answered; otherwise the catalog is reported
  unreachable.
- **A catalog chosen while another was unreachable is not cached.**
  `query_catalog` / `query_catalog_track` record the catalogs left out in
  `meta['unreachable']`; calibrate warns and skips `calib/cache` for such a
  stop-gap choice, so a re-run once Vizier is back chooses among all
  catalogs again.

## v0.1.1 (2026-08-06) — ingest robustness on non-finite frames

- **Non-finite pixels no longer suppress detection.** A scatter of NaN/±inf
  pixels (a bad flat division, dead columns) made `detect.detect_sources`
  compute a non-finite threshold and return *zero* sources, so an otherwise
  usable frame was hard-rejected as `too_few_stars`. Detection now neutralises
  non-finite pixels to the background median first (via `detect._finite`),
  matching what `frame_stats` already did; a no-op on clean frames, and it
  protects every caller (ingest, star-subtraction, re-detection).
- **`frames.ecsv` is written even when every frame is rejected.** The ingest
  error tells you to consult the table's `reject_reason` column, but on an
  all-rejected night the table was never written (the `StepError` was raised
  before the write). Ingest now persists `frames.ecsv` before failing; the
  step still records status `failed`, so a later re-run is never wrongly
  skipped.

## 2026-07-21 — comparison stars follow the field trail

- **Trailed comparison stars get capsule apertures.** On a target-tracked
  (non-sidereal) night the field stars trail the same way the mount moved,
  so the comparison ensemble is now measured in stadium (capsule) apertures
  matching the target's ephemeris trail instead of circles that clip the
  trailed flux. New `detect.measure_sources_stadium` (one supersampled
  template reused at every source — no per-star integration);
  `photometry` records the per-frame `comp_trail` in `sources.npz`, and the
  calibration noise model (`calibrate._m_err`) uses the stadium aperture and
  annulus areas so capsule comps are not under-weighted. Comps get the
  opposite aperture kind of the target (target round → comps capsule; target
  trailed → comps circle); `trail=on` keeps them circular.
- **Diagnostic movie cutouts** now draw the target's sky annulus (a stadium
  annulus when trailed) and the apertures of the comparison/control stars
  that fall in the window — comps as capsules to match the measurement. The
  annulus is drawn dashed and opaque so it survives video compression.

## 2026-07-16 — suite review batches A–E

- **Ingest reads phot_calib's plate-solve provenance** (the suite
  hand-off): `frames.ecsv` gains `plate_solved` / `wcs_rms_arcsec` /
  `wcs_nmatch` from the PLTSOLVD/WCSRMS/WCSNMTCH header keywords, and
  the ingest metrics gain `n_platesolved` / `median_wcs_rms_arcsec`.
  Frames solved elsewhere carry "unknown" defaults; no new rejection
  policy.
- **photsuite-core adoption.** The observatory registry data + merge
  mechanics, target naming (`is_comet`/`resolve_target`/
  `format_target_name`, now Jupyter-asyncio-guarded) and the logging
  building blocks come from the shared core; the bundled
  `observatories.toml` copy is deleted (the unified file finally gives
  W39/Robinson ONE set of constants) and the suite-wide override hook
  joins the precedence chain.
- **Operational safety net**: CI on {ubuntu, windows} × {3.11, 3.12}
  (the package had 150+ tests and nothing running them), pinned ruff
  config, LICENSE file (MIT), committed lockfile.
- **Packaging conventions**: dev tooling in a PEP 735 dependency group
  (the published `test` extra is gone; `rocks` stays — a real feature),
  version single-sourced in `__init__.py` (hatch dynamic version).
- **Config validation**: a target setting only one of `ra`/`dec` is now
  an error instead of silently becoming a Horizons target.

Earlier history: the initial build-out and the subtract / comet-aperture /
trail-PSF extensions (2026-07-05…13) are recorded in the git log.
