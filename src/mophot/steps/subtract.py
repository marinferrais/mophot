"""Step 2b — subtract (optional): remove the stars, keep the targets.

DESIGN.md §12.5, the ``phot_starsub`` port. Off by default; when
``[subtract] enabled`` the step builds one deep, target-masked, background-
free template of the field from all good frames, PSF-matches it to each
frame and subtracts, and records a ``file_sub`` column in ``frames.ecsv``.
Step 3 then force-photometers moving targets on the difference images —
where a target crossing a field star is (ideally) the only source left —
while detections and comparison stars keep coming from the original frames.

The template lives on a common grid (the WCS of the highest-weight frame),
but subtraction happens in each frame's *native* pixel grid: the template is
reprojected onto the frame, never the frame onto the grid, so the target's
own pixels are never resampled (see :mod:`mophot.phot.subtract`).

Tracked fields only: a drifting field (non-sidereal tracking) needs the
strip-mosaic template designed in §12.5 and declines loudly for now.

Products: ``subtract/template.fits`` (grid WCS + NFRAMES/HOLES extensions),
``subtract/sub_<frame>.fits`` per frame (native WCS + MASK extension), plus
``file_sub``, ``tmpl_scale``, ``kernel_sum``, ``diff_rms``, ``sub_chi``
columns in ``frames.ecsv`` and the ``subtract`` manifest key (which targets
are measured on the difference images).
"""

from __future__ import annotations

import shutil

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation

from astropy.coordinates import SkyCoord

from ..config import config_hash
from ..logs import logger
from ..phot import subtract as lib
from ..phot.apertures import trail_endpoints
from .base import Context, StepError
from .calibrate import DRIFT_FOV_FRAC
from .ingest import sanitize_wcs_header

NAME = "subtract"
NEEDS = ("ingest", "track")
SECTIONS = ("subtract",)

log = logger.getChild(NAME)

TEMPLATE_NAME = "subtract/template.fits"
CACHE_DIR = "subtract/_cache"

# frames.ecsv columns this step owns (dropped again when disabled)
_COLUMNS = ("file_sub", "tmpl_scale", "kernel_sum", "diff_rms", "sub_chi")


def PRODUCTS(config):
    return (TEMPLATE_NAME,) if config.subtract.enabled else ()


def run(ctx: Context) -> dict:
    cfg = ctx.config.subtract
    if not cfg.enabled:
        return _disable(ctx)

    all_frames = ctx.store.read_table("frames.ecsv")
    good = np.flatnonzero(~np.asarray(all_frames["rejected"]))
    if len(good) < 2:
        raise StepError(f"only {len(good)} usable frame(s); need >= 2 for a template")
    track = ctx.store.read_table("track.ecsv")
    manifest = ctx.store.load_manifest()

    fov = manifest.get("fov_px", [0, 0])
    drift = float(manifest.get("field_drift_px", 0.0))
    if min(fov) and drift > DRIFT_FOV_FRAC * min(fov):
        raise StepError(
            f"the field drifts {drift:.0f} px (> {DRIFT_FOV_FRAC:.2f} x FOV): "
            "star subtraction currently supports tracked fields only - the "
            "strip-mosaic template for drifting fields is designed "
            "(DESIGN.md 12.5) but not implemented yet; set "
            "[subtract] enabled = false")
    dwell = int(manifest.get("dwell_median", len(good)))
    if dwell < cfg.min_dwell:
        raise StepError(
            f"median footprint overlap is {dwell} frame(s) < [subtract] "
            f"min_dwell = {cfg.min_dwell}: too shallow for a clean template")

    fwhm = np.asarray(all_frames["fwhm_px"], dtype=float)
    fwhm_med = float(np.nanmedian(fwhm[good]))
    weight = np.asarray(all_frames["quality_weight"], dtype=float)
    inst = manifest.get("instrument", {})
    gain = float(inst.get("gain", 1.0) or 1.0)

    # common grid = the highest-weight usable frame
    ref = int(good[np.argmax(weight[good])])
    ref_header = sanitize_wcs_header(fits.getheader(all_frames["file"][ref]))
    grid_wcs = WCS(ref_header)
    shape = (int(ref_header["NAXIS2"]), int(ref_header["NAXIS1"]))
    log.info("common grid: %s (weight %.3f)", all_frames["file"][ref], weight[ref])

    # which targets move enough on the grid to be masked out of the stack and
    # measured on the difference images; the rest (fixed targets: variable
    # stars) would punch a permanent hole and stay on the original frames
    mask_radius = cfg.mask_radius_fwhm * fwhm_med
    grid_tracks, subtractable = _grid_tracks(track, grid_wcs, mask_radius)
    for slug, ok in subtractable.items():
        if not ok:
            log.info("target %s barely moves on the sky - it stays in the "
                     "template and is measured on the original frames", slug)
    if not any(subtractable.values()):
        log.warning("no target moves enough for star subtraction to help; "
                    "building the template anyway")

    template, nframes, holes, scales, stamps_world, n_stack = _build_template(
        ctx, all_frames, good, ref, grid_wcs, shape, fwhm_med,
        grid_tracks, subtractable, gain)

    # per-frame subtraction in the native grid
    backend = lib.get_backend(cfg.backend, cfg)
    tmpl_filled = np.where(np.isfinite(template), template,
                           float(np.nanmedian(template)))
    khw = cfg.kernel_size // 2

    from reproject import reproject_interp

    n = len(all_frames)
    cols = {
        "file_sub": np.array([""] * n, dtype=object),
        "tmpl_scale": np.full(n, np.nan),
        "kernel_sum": np.full(n, np.nan),
        "diff_rms": np.full(n, np.nan),
        "sub_chi": np.full(n, np.nan),
    }
    n_sub = 0
    for i in good:
        path = str(all_frames["file"][i])
        with fits.open(path, memmap=False) as hdul:
            data = np.asarray(hdul[0].data, dtype=float)
            header = sanitize_wcs_header(hdul[0].header)
        wcs = WCS(header)
        data_nosky = data - lib.grid_background(data)

        tmpl_f, footprint = reproject_interp(
            (tmpl_filled, grid_wcs), wcs, shape_out=data.shape,
            order="bilinear")
        holes_f, _ = reproject_interp(
            (holes.astype(float), grid_wcs), wcs, shape_out=data.shape,
            order="nearest-neighbor")
        bad_f = (footprint < 0.5) | ~np.isfinite(tmpl_f) | (holes_f > 0.5)
        # convolving the template smears its bad pixels over the kernel
        bad_dilated = (binary_dilation(
            bad_f, structure=np.ones((2 * khw + 1, 2 * khw + 1), dtype=bool))
            if bad_f.any() else bad_f)
        tmpl_f = np.where(np.isfinite(tmpl_f), tmpl_f,
                          float(np.nanmedian(tmpl_f)))

        sx, sy = wcs.world_to_pixel(stamps_world)
        stamps_f = np.column_stack([sx, sy])
        f = float(fwhm[i]) if np.isfinite(fwhm[i]) else fwhm_med
        meta = lib.FrameMeta(
            gain=gain, bkg_rms=float(all_frames["bkg_rms"][i]),
            fwhm=f, tmpl_scale=float(scales[i]))
        try:
            result = backend.subtract(data_nosky, tmpl_f, stamps_f, meta)
        except (ValueError, np.linalg.LinAlgError) as exc:
            log.warning("%s: subtraction failed (%s) - this frame keeps its "
                        "original photometry", path, exc)
            continue

        diff = result.diff
        invalid = ~np.isfinite(data) | bad_dilated
        diff[invalid] = np.nan
        diff_rms = float(_mad_std(diff))
        sub_chi = lib.star_chi(diff, data_nosky, stamps_f, meta)

        rel = f"subtract/sub_{_stem(path)}.fits"
        _write_diff(ctx.store.prepare(rel), diff, invalid, result, header,
                    diff_rms, sub_chi, backend.name)
        cols["file_sub"][i] = str(ctx.store.path(rel))
        cols["kernel_sum"][i] = round(result.kernel_sum, 5)
        cols["diff_rms"][i] = round(diff_rms, 3)
        cols["sub_chi"][i] = round(sub_chi, 3)
        n_sub += 1
    cols["tmpl_scale"] = np.round(scales, 5)

    cfg_hash = config_hash(ctx.config, SECTIONS)
    for name, values in cols.items():
        all_frames[name] = (values.astype(str) if values.dtype == object
                            else values)
    ctx.store.write_table(all_frames, "frames.ecsv", step=NAME,
                          config_hash=cfg_hash, inputs=["frames.ecsv"])
    ctx.store.set_manifest_key("subtract", {
        "enabled": True, "backend": cfg.backend, "targets": subtractable,
    })

    chi = float(np.nanmedian(np.asarray(cols["sub_chi"], dtype=float)))
    metrics = {
        "n_subtracted": n_sub,
        "n_stack": n_stack,
        "template_depth": int(np.median(nframes)),
        "n_stamps": len(stamps_world),
        "median_sub_chi": round(chi, 3) if np.isfinite(chi) else None,
        "n_targets_subtracted": int(sum(subtractable.values())),
    }
    if n_sub == 0:
        raise StepError("no frame could be subtracted - see the warnings above")
    return metrics


def _disable(ctx: Context) -> dict:
    """[subtract] enabled = false: make sure nothing downstream still sees
    difference images from an earlier enabled run."""
    frames = ctx.store.read_table("frames.ecsv")
    stale = [c for c in _COLUMNS if c in frames.colnames]
    if stale:
        frames.remove_columns(stale)
        ctx.store.write_table(frames, "frames.ecsv", step=NAME,
                              config_hash=config_hash(ctx.config, SECTIONS),
                              inputs=["frames.ecsv"])
        log.info("dropped stale columns from frames.ecsv: %s", ", ".join(stale))
    ctx.store.set_manifest_key("subtract", {"enabled": False})
    return {"enabled": False}


def _grid_tracks(track, grid_wcs, mask_radius: float):
    """Each target's per-frame grid pixels (+ capsule endpoints), and whether
    it moves enough (> 2 x the mask radius) to be masked and subtracted."""
    grid_tracks: dict[str, dict] = {}
    subtractable: dict[str, bool] = {}
    for slug in sorted(set(str(s) for s in track["target"])):
        rows = track[np.asarray(track["target"]) == slug]
        x, y = grid_wcs.wcs_world2pix(
            np.asarray(rows["ra"], dtype=float),
            np.asarray(rows["dec"], dtype=float), 0)
        span = float(np.hypot(x.max() - x.min(), y.max() - y.min()))
        subtractable[slug] = span > 2.0 * mask_radius
        grid_tracks[slug] = {
            "file": [str(f) for f in rows["file"]], "x": x, "y": y,
            "ra": np.asarray(rows["ra"], dtype=float),
            "dec": np.asarray(rows["dec"], dtype=float),
            "ra_rate": np.asarray(rows["ra_rate"], dtype=float),
            "dec_rate": np.asarray(rows["dec_rate"], dtype=float),
        }
    return grid_tracks, subtractable


def _build_template(ctx, all_frames, good, ref, grid_wcs, shape, fwhm_med,
                    grid_tracks, subtractable, gain):
    """Register (in memory or a memmap cache), flux-scale, mask, stack."""
    from reproject import reproject_interp

    cfg = ctx.config.subtract
    fwhm = np.asarray(all_frames["fwhm_px"], dtype=float)
    exptime = np.asarray(all_frames["exptime"], dtype=float)
    weight = np.asarray(all_frames["quality_weight"], dtype=float)

    # every subtractable target's grid positions, for excluding detections
    # from the flux scaling and for the per-frame stack masks
    avoid = [np.column_stack([t["x"], t["y"]])
             for slug, t in grid_tracks.items() if subtractable[slug]]
    avoid_xy = np.vstack(avoid) if avoid else np.empty((0, 2))
    r_excl = cfg.mask_radius_fwhm * fwhm_med + 3.0

    def _capsules(i):
        """Grid-pixel trail capsules of every subtractable target on frame i."""
        path = str(all_frames["file"][i])
        caps = []
        for slug, t in grid_tracks.items():
            if not subtractable[slug]:
                continue
            try:
                k = t["file"].index(path)
            except ValueError:
                continue
            r = cfg.mask_radius_fwhm * (fwhm[i] if np.isfinite(fwhm[i]) else fwhm_med)
            # intra-exposure trail on the grid, from the sky rates ("/h)
            texp = exptime[i] if np.isfinite(exptime[i]) else 0.0
            radec = SkyCoord(t["ra"][k], t["dec"][k], unit="deg")
            p0, p1 = trail_endpoints(grid_wcs, radec,
                                     t["ra_rate"][k], t["dec_rate"][k], texp)
            caps.append(((float(p0[0]), float(p0[1])),
                         (float(p1[0]), float(p1[1])), r))
        return caps

    def _process(i, ref_stars):
        """Register frame i to the grid, background-free; returns
        (registered float32 with NaN, flux scale, (xy, flux) detections)."""
        path = str(all_frames["file"][i])
        with fits.open(path, memmap=False) as hdul:
            data = np.asarray(hdul[0].data, dtype=float)
            header = sanitize_wcs_header(hdul[0].header)
        data = data - lib.grid_background(data)
        reg, footprint = reproject_interp(
            (data, WCS(header)), grid_wcs, shape_out=shape, order="bilinear")
        reg[(footprint < 0.5) | ~np.isfinite(reg)] = np.nan

        stars = lib.scale_stars(reg, avoid_xy, r_excl, fwhm_med)
        scale = 1.0
        if cfg.scale_frames and ref_stars is not None:
            fitted = lib.flux_scale(ref_stars, stars, cfg.match_radius_px,
                                    cfg.min_scale_stars)
            if fitted is None:
                log.warning("%s: < %d matched stars for flux scaling; "
                            "using scale 1.0", path, cfg.min_scale_stars)
            else:
                scale = fitted
        return reg.astype(np.float32), scale, stars

    order = [ref] + [int(i) for i in good if i != ref]
    n = len(order)
    scales = np.full(len(all_frames), np.nan)
    capsules = [_capsules(i) for i in order]

    est_gb = n * shape[0] * shape[1] * 4 * 3 / 1e9
    ref_stars = None
    if est_gb <= cfg.max_stack_gb:
        procs = []
        for i in order:
            reg, scale, stars = _process(i, ref_stars)
            if ref_stars is None:
                ref_stars = stars
                log.info("reference frame: %d stars for flux scaling",
                         len(stars[0]))
            procs.append(reg)
            scales[i] = scale
        get_band = lambda k, r0, r1: procs[k][r0:r1]  # noqa: E731
        band_rows = shape[0]
    else:
        cache = ctx.store.path(CACHE_DIR)
        cache.mkdir(parents=True, exist_ok=True)
        band_rows = max(16, int(cfg.max_stack_gb * 1e9 / (n * shape[1] * 4 * 3)))
        log.info("banded stacking: %.1f GB cube > %.1f GB budget -> "
                 "%d-row bands", est_gb, cfg.max_stack_gb, band_rows)
        for k, i in enumerate(order):
            reg, scale, stars = _process(i, ref_stars)
            if ref_stars is None:
                ref_stars = stars
                log.info("reference frame: %d stars for flux scaling",
                         len(stars[0]))
            np.save(cache / f"{k}.npy", reg)
            scales[i] = scale
        mm = [np.load(cache / f"{k}.npy", mmap_mode="r") for k in range(n)]
        get_band = lambda k, r0, r1: np.asarray(mm[k][r0:r1])  # noqa: E731

    try:
        norm = float(np.nanmedian(scales[order]))
        scales[order] /= norm
        template, nframes, holes = lib.stack_core(
            get_band, n, shape, scales[order], weight[order], capsules,
            cfg.sigma, band_rows)
    finally:
        if est_gb > cfg.max_stack_gb:
            del mm
            shutil.rmtree(ctx.store.path(CACHE_DIR), ignore_errors=True)

    # holes on a subtractable target's own path = it moves too slowly for a
    # single-night template; edge holes are normal (reduced coverage there)
    track_holes = 0
    for slug, t in grid_tracks.items():
        if not subtractable[slug]:
            continue
        zone = lib.track_zone(shape, np.column_stack([t["x"], t["y"]]),
                              cfg.mask_radius_fwhm * fwhm_med)
        track_holes += int((holes & zone).sum())
    if track_holes:
        log.warning(
            "%d template pixels on a target track have no data - the target "
            "is too slow for a single-night template there; affected "
            "photometry stays on the original frames (INVALID on the diff)",
            track_holes)

    tmpl_filled = np.where(np.isfinite(template), template,
                           float(np.nanmedian(template)))
    khw = cfg.kernel_size // 2
    tmpl_bad = ~np.isfinite(template)
    tmpl_bad_dilated = (binary_dilation(
        tmpl_bad, structure=np.ones((2 * khw + 1, 2 * khw + 1), dtype=bool))
        if tmpl_bad.any() else tmpl_bad)
    stamps_xy = lib.select_stamps(tmpl_filled, tmpl_bad_dilated, avoid_xy,
                                  fwhm_med, cfg)
    if len(stamps_xy) == 0:
        raise StepError("no usable kernel stamps on the template")
    log.info("%d kernel stamps selected on the template", len(stamps_xy))
    stamps_world = grid_wcs.pixel_to_world(stamps_xy[:, 0], stamps_xy[:, 1])

    header = grid_wcs.to_header()
    header["NSTACK"] = (n, "frames stacked")
    header["TMPLFWHM"] = (round(fwhm_med, 3), "median FWHM of stacked frames (px)")
    header["REFFRAME"] = (_stem(str(all_frames["file"][ref])),
                          "reference frame (grid + flux scale)")
    header["TRKHOLES"] = (track_holes, "template holes on target tracks (px)")
    fits.HDUList([
        fits.PrimaryHDU(data=template, header=header),
        fits.ImageHDU(data=nframes, name="NFRAMES"),
        fits.ImageHDU(data=holes.astype(np.uint8), name="HOLES"),
    ]).writeto(ctx.store.prepare(TEMPLATE_NAME), overwrite=True)
    log.info("template: %d frames stacked, median per-pixel depth %d",
             n, int(np.median(nframes)))
    return template, nframes, holes, scales, stamps_world, n


def _write_diff(path, diff, invalid, result, frame_header, diff_rms, sub_chi,
                backend_name):
    header = fits.Header()
    for key in frame_header:
        if key.startswith(("CTYPE", "CRVAL", "CRPIX", "CDELT", "CD1", "CD2",
                           "PC", "CUNIT", "RADESYS", "LONPOLE", "LATPOLE",
                           "NAXIS", "DATE-OBS", "EXPTIME", "FILTER")):
            header[key] = frame_header[key]
    header["SUBBACK"] = (backend_name, "subtraction backend")
    header["KSUM"] = (round(result.kernel_sum, 5), "kernel sum (template->frame)")
    header["DIFFRMS"] = (round(diff_rms, 3), "robust rms of difference (ADU)")
    if np.isfinite(sub_chi):
        header["SUBCHI"] = (round(sub_chi, 3), "median star residual chi")
    hdus = [
        fits.PrimaryHDU(data=diff.astype(np.float32), header=header),
        fits.ImageHDU(data=invalid.astype(np.uint8), name="MASK"),
    ]
    if result.kernel is not None:
        hdus.append(fits.ImageHDU(data=result.kernel.astype(np.float32),
                                  name="KERNEL"))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def _mad_std(data) -> float:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return float("nan")
    med = np.median(finite)
    return 1.4826 * float(np.median(np.abs(finite - med)))


def _stem(path: str) -> str:
    from pathlib import Path

    return Path(path).stem
