# Changelog

Notable changes, newest first; the [docs/](docs/) pages describe the
pipeline as it is. Releases get a version heading when one is cut.

## Unreleased — Vizier mirror fallback, honest network errors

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
