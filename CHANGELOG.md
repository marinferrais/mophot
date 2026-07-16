# Changelog

Notable changes, newest first. Convention: landed work is recorded here;
`DESIGN.md` describes the pipeline as it is (its historical "(landed …)"
notes predate this file). Releases get a version heading when one is cut.

## 2026-07-16 — suite review batches A–E

- **Ingest reads phot_calib's plate-solve provenance** (the DESIGN §16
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

Earlier history: the Phase 1–5 build-out and the §17.6 extensions
(subtract, comet apertures, trail-PSF; 2026-07-05…13) are recorded in
DESIGN.md §17's landed notes and the git log.
