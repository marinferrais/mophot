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

Both field regimes are supported (§12.5): a tracked field stacks onto the
reference frame's own grid; a drifting field (non-sidereal repointing) gets
the **strip-mosaic template** — grid = union footprint of all frames (a thin
strip, since drift is nearly linear), frames registered as cutout + origin,
flux scaling *chained* through frame-to-frame overlaps (ubercal on flux
ratios) because no single frame covers the strip. What bounds template
quality there is per-sky-pixel dwell, not total drift, so ``min_dwell`` is
the guardrail: below it (a fast mover crossing the field in a handful of
frames) the step declines loudly.

Products: ``subtract/template.fits`` (grid WCS + NFRAMES/HOLES extensions),
``subtract/sub_<frame>.fits`` per frame (native WCS + MASK extension), plus
``file_sub``, ``tmpl_scale``, ``kernel_sum``, ``diff_rms``, ``sub_chi``
columns in ``frames.ecsv`` and the ``subtract`` manifest key (which targets
are measured on the difference images).
"""

from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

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

    # field regime (§12.5): same split calibrate makes. A drifting field gets
    # the strip-mosaic template; what bounds template quality there is not the
    # total drift but the per-sky-pixel dwell, so that is the guardrail.
    fov = manifest.get("fov_px", [0, 0])
    drift = float(manifest.get("field_drift_px", 0.0))
    drifting = bool(min(fov)) and drift > DRIFT_FOV_FRAC * min(fov)
    dwell = int(manifest.get("dwell_median", len(good)))
    if dwell < cfg.min_dwell:
        raise StepError(
            f"median footprint overlap is {dwell} frame(s) < [subtract] "
            f"min_dwell = {cfg.min_dwell}: too shallow for a clean template "
            "(a fast mover crossing the field in a handful of frames - "
            "photometry falls back to forced apertures + CONTAMINATED flags)")

    fwhm = np.asarray(all_frames["fwhm_px"], dtype=float)
    fwhm_med = float(np.nanmedian(fwhm[good]))
    weight = np.asarray(all_frames["quality_weight"], dtype=float)
    inst = manifest.get("instrument", {})
    gain = float(inst.get("gain", 1.0) or 1.0)

    # common grid: the highest-weight frame's own WCS on a tracked field; the
    # union footprint of all frames (a thin strip - drift is nearly linear)
    # on a drifting one (§12.5)
    ref = int(good[np.argmax(weight[good])])
    ref_header = sanitize_wcs_header(fits.getheader(all_frames["file"][ref]))
    frame_shape = (int(ref_header["NAXIS2"]), int(ref_header["NAXIS1"]))
    if drifting:
        grid_wcs, shape = _union_grid(
            [str(all_frames["file"][i]) for i in good], WCS(ref_header))
        log.info("strip-mosaic grid: %d x %d px (%.1f FOV; drift %.0f px)",
                 shape[1], shape[0],
                 shape[0] * shape[1] / (frame_shape[0] * frame_shape[1]),
                 drift)
    else:
        grid_wcs = WCS(ref_header)
        shape = frame_shape
        log.info("common grid: %s (weight %.3f)",
                 all_frames["file"][ref], weight[ref])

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
        grid_tracks, subtractable, gain, drifting, frame_shape)

    # per-frame subtraction in each frame's native grid, parallel over frames.
    # The template already carries NaN at its holes, so reprojecting it once per
    # frame (in the worker) yields both the interpolated values and the hole/
    # coverage mask (bilinear propagates NaN one pixel in; the kernel dilation
    # absorbs it).
    tmpl_median = float(np.nanmedian(template))
    n = len(all_frames)
    cols = {
        "file_sub": np.array([""] * n, dtype=object),
        "tmpl_scale": np.full(n, np.nan),
        "kernel_sum": np.full(n, np.nan),
        "diff_rms": np.full(n, np.nan),
        "sub_chi": np.full(n, np.nan),
    }
    n_jobs = max(1, int(cfg.n_jobs))
    if n_jobs > 1:
        log.info("subtracting %d frames on %d processes", len(good), n_jobs)
    jobs = [(int(i), str(all_frames["file"][i]),
             float(fwhm[i]) if np.isfinite(fwhm[i]) else fwhm_med,
             float(all_frames["bkg_rms"][i]), float(scales[i]))
            for i in good]
    initargs = (template, grid_wcs, stamps_world, cfg, gain, tmpl_median,
                str(ctx.store.path("subtract")))
    n_sub = 0
    for res in _run_jobs(_init_subtract, initargs, _subtract_one, jobs, n_jobs):
        if res.get("warn"):
            log.warning("%s", res["warn"])
        if res.get("failed"):
            continue
        i = res["i"]
        cols["file_sub"][i] = res["file_sub"]
        cols["kernel_sum"][i] = res["kernel_sum"]
        cols["diff_rms"][i] = res["diff_rms"]
        cols["sub_chi"][i] = res["sub_chi"]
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
        "regime": "drifting" if drifting else "tracked",
    })

    chi = float(np.nanmedian(np.asarray(cols["sub_chi"], dtype=float)))
    metrics = {
        "n_subtracted": n_sub,
        "n_stack": n_stack,
        "regime": "drifting" if drifting else "tracked",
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
                    grid_tracks, subtractable, gain, drifting, frame_shape):
    """Register (in memory or a memmap cache), flux-scale, mask, stack.

    On a drifting field the grid is the union-footprint strip, so frames are
    registered as *cutouts* + grid origin (§12.5) - never full-grid arrays -
    and the flux scaling is chained (:func:`mophot.phot.subtract
    .chain_flux_scales`) instead of anchored on one reference frame."""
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

    order = [ref] + [int(i) for i in good if i != ref]
    n = len(order)
    scales = np.full(len(all_frames), np.nan)
    capsules = [_capsules(i) for i in order]
    n_jobs = max(1, int(cfg.n_jobs))
    stars_by_k: dict[int, tuple] = {}     # per-frame detections (drifting)

    # the reference frame is registered first (serially). On a tracked field
    # it establishes ref_stars, the flux-scale anchor every other frame is
    # matched against; on a drifting field no single frame covers the strip,
    # so there is no anchor (ref_stars None) and scales come from the chained
    # solve below instead.
    ref_reg, ref_origin, ref_scale, ref_det, _ = _register_frame(
        str(all_frames["file"][ref]), None, grid_wcs, shape, cfg,
        avoid_xy, r_excl, fwhm_med, subgrid=drifting)
    scales[ref] = ref_scale
    ref_stars = None if drifting else ref_det
    stars_by_k[0] = ref_det
    if not drifting:
        log.info("reference frame: %d stars for flux scaling", len(ref_det[0]))

    # a memmap cache is used when the cutouts would exceed the RAM budget, or
    # when registering in parallel (workers return frames through the cache
    # rather than pickling 2k arrays back); otherwise frames stay in memory.
    # Cutout size ~ frame size regardless of regime; the *band* width follows
    # the grid, so band_rows shrinks on a wide strip to bound the stack cube.
    est_gb = n * frame_shape[0] * frame_shape[1] * 4 * 3 / 1e9
    use_cache = est_gb > cfg.max_stack_gb or n_jobs > 1
    band_rows = min(shape[0], max(16, int(cfg.max_stack_gb * 1e9
                                          / (n * shape[1] * 4 * 3))))
    if band_rows < shape[0]:
        log.info("banded stacking: %d-row bands bound the %.1f GB budget",
                 band_rows, cfg.max_stack_gb)

    origins = [(0, 0)] * n
    origins[0] = ref_origin
    mm = None
    if not use_cache:
        procs = [ref_reg]
        for k, i in enumerate(order[1:], start=1):
            reg, origin, scale, stars, warn = _register_frame(
                str(all_frames["file"][i]), ref_stars, grid_wcs, shape, cfg,
                avoid_xy, r_excl, fwhm_med, subgrid=drifting)
            if warn:
                log.warning("%s", warn)
            procs.append(reg)
            origins[k] = origin
            scales[i] = scale
            stars_by_k[k] = stars
        cutouts = procs
    else:
        cache = ctx.store.path(CACHE_DIR)
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "0.npy", ref_reg)
        del ref_reg
        jobs = [(k, str(all_frames["file"][order[k]])) for k in range(1, n)]
        initargs = (grid_wcs, shape, cfg, avoid_xy, r_excl, fwhm_med,
                    ref_stars, str(cache), drifting)
        if n_jobs > 1:
            log.info("registering %d frames on %d processes", n, n_jobs)
        for k, origin, scale, stars, warn in _run_jobs(
                _init_register, initargs, _register_one, jobs, n_jobs):
            if warn:
                log.warning("%s", warn)
            origins[k] = origin
            scales[order[k]] = scale
            stars_by_k[k] = stars
        mm = [np.load(cache / f"{k}.npy", mmap_mode="r") for k in range(n)]
        cutouts = mm

    def get_band(k, r0, r1):
        return _band_of(cutouts[k], origins[k], shape[1], r0, r1)

    try:
        if drifting:
            # chained flux scaling (§12.5): frame-to-frame overlap ratios
            # solved as one network - ubercal on flux ratios
            fitted, n_match = lib.chain_flux_scales(
                [stars_by_k[k] for k in range(n)],
                cfg.match_radius_px, cfg.min_scale_stars)
            for k in np.flatnonzero(~np.isfinite(fitted)):
                log.warning(
                    "%s: only %d cross-matched stars (< %d) for chained flux "
                    "scaling; using scale 1.0",
                    all_frames["file"][order[k]], int(n_match[k]),
                    cfg.min_scale_stars)
                fitted[k] = 1.0
            scales[order] = fitted if cfg.scale_frames else 1.0
            log.info("chained flux scaling: median %d matched stars/frame, "
                     "scale spread %.3f",
                     int(np.median(n_match)), float(np.std(fitted)))
        norm = float(np.nanmedian(scales[order]))
        scales[order] /= norm
        template, nframes, holes = lib.stack_core(
            get_band, n, shape, scales[order], weight[order], capsules,
            cfg.sigma, band_rows)
    finally:
        if use_cache:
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
    # [subtract] n_stamps is a per-FOV density: on a strip each frame only
    # sees its own window of the template, so scale the total stamp count by
    # the strip/FOV area ratio to keep ~n_stamps usable stamps per frame
    stamps_cfg = cfg
    if drifting:
        area_ratio = shape[0] * shape[1] / (frame_shape[0] * frame_shape[1])
        stamps_cfg = replace(cfg, n_stamps=int(np.ceil(cfg.n_stamps
                                                       * area_ratio)))
    stamps_xy = lib.select_stamps(tmpl_filled, tmpl_bad_dilated, avoid_xy,
                                  fwhm_med, stamps_cfg)
    if len(stamps_xy) == 0:
        raise StepError("no usable kernel stamps on the template")
    log.info("%d kernel stamps selected on the template", len(stamps_xy))
    stamps_world = grid_wcs.pixel_to_world(stamps_xy[:, 0], stamps_xy[:, 1])

    header = grid_wcs.to_header()
    header["REGIME"] = ("drifting" if drifting else "tracked",
                        "field regime -> template kind (12.5)")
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


# -- per-frame workers (parallel over frames; DESIGN.md §12.5) ----------------
#
# Both phases - registering frames onto the common grid for the template, and
# subtracting the template from each frame - are independent per frame, so they
# run in a process pool when [subtract] n_jobs > 1 (like photometry). The heavy
# read-only state (grid WCS, ref stars, or the full template) is handed to each
# worker process ONCE via the pool initializer, not pickled per task. ``_REG``
# / ``_SUB`` hold that per-process state.


def _run_jobs(init, initargs, worker, jobs, n_jobs):
    """Yield ``worker(job)`` for each job, in a process pool (n_jobs > 1) or
    serially in-process (n_jobs == 1). ``init(*initargs)`` sets the module-level
    state the worker reads (grid/template/ref stars); in the serial case it runs
    once in this process, so the worker code path is identical either way."""
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=init,
                                 initargs=initargs) as pool:
            yield from pool.map(worker, jobs)
    else:
        init(*initargs)
        for job in jobs:
            yield worker(job)


_REG: dict = {}


def _init_register(grid_wcs, shape, cfg, avoid_xy, r_excl, fwhm_med,
                   ref_stars, cache_dir, subgrid):
    from ..logs import quiet_dependency_warnings
    quiet_dependency_warnings()          # worker inherits the console's stderr
    _REG.clear()
    _REG.update(grid_wcs=grid_wcs, shape=shape, cfg=cfg, avoid_xy=avoid_xy,
                r_excl=r_excl, fwhm_med=fwhm_med, ref_stars=ref_stars,
                cache_dir=Path(cache_dir), subgrid=subgrid)


def _register_one(job):
    """Worker: register frame ``order[k]`` and save it to ``cache/k.npy``."""
    k, path = job
    reg, origin, scale, stars, warn = _register_frame(
        path, _REG["ref_stars"], _REG["grid_wcs"], _REG["shape"], _REG["cfg"],
        _REG["avoid_xy"], _REG["r_excl"], _REG["fwhm_med"],
        subgrid=_REG["subgrid"])
    np.save(_REG["cache_dir"] / f"{k}.npy", reg)
    return k, origin, scale, stars, warn


def _register_frame(path, ref_stars, grid_wcs, shape, cfg, avoid_xy, r_excl,
                    fwhm_med, subgrid=False):
    """Register one frame onto the common grid, background-free. Returns
    ``(reg float32 with NaN outside coverage, (y0, x0) grid origin, flux
    scale, (xy, flux) detections in grid coords, warn|None)``. Pure (no
    logging) so it is safe in a worker.

    With ``subgrid`` (drifting strip grid, §12.5) only the frame's own
    window of the grid is reprojected and returned - a cutout + origin,
    never a full-strip array. The strip grid is a clean TAN built by
    :func:`_union_grid`, so shifting CRPIX for the window is exact (no SIP
    terms to invalidate); the tracked grid keeps the reference frame's full
    WCS and is registered whole (origin (0, 0))."""
    from reproject import reproject_interp

    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        header = sanitize_wcs_header(hdul[0].header)
    data = data - lib.grid_background(data)
    wcs_in = WCS(header)

    origin = (0, 0)
    target_wcs, out_shape = grid_wcs, shape
    if subgrid:
        y0, x0, bh, bw = _frame_bbox(wcs_in, data.shape, grid_wcs, shape)
        origin = (y0, x0)
        target_wcs = grid_wcs.deepcopy()
        target_wcs.wcs.crpix = target_wcs.wcs.crpix - np.array([x0, y0])
        out_shape = (bh, bw)
    reg, footprint = reproject_interp(
        (data, wcs_in), target_wcs, shape_out=out_shape, order="bilinear")
    reg[(footprint < 0.5) | ~np.isfinite(reg)] = np.nan

    # detections in cutout coords -> grid coords (avoid_xy is in grid coords)
    offset = np.array([origin[1], origin[0]], dtype=float)
    local_avoid = avoid_xy - offset if len(avoid_xy) else avoid_xy
    xy, flux = lib.scale_stars(reg, local_avoid, r_excl, fwhm_med)
    stars = (xy + offset if len(xy) else xy, flux)
    scale, warn = 1.0, None
    if cfg.scale_frames and ref_stars is not None:
        fitted = lib.flux_scale(ref_stars, stars, cfg.match_radius_px,
                                cfg.min_scale_stars)
        if fitted is None:
            warn = (f"{path}: < {cfg.min_scale_stars} matched stars for flux "
                    "scaling; using scale 1.0")
        else:
            scale = fitted
    return reg.astype(np.float32), origin, scale, stars, warn


def _frame_bbox(wcs_in, frame_shape, grid_wcs, grid_shape, pad=3):
    """A frame's bounding window on the grid: corners through both WCS,
    padded for the bilinear edge, clipped to the grid."""
    ny, nx = frame_shape
    xs = np.array([0.0, nx - 1.0, 0.0, nx - 1.0])
    ys = np.array([0.0, 0.0, ny - 1.0, ny - 1.0])
    gx, gy = grid_wcs.world_to_pixel(wcs_in.pixel_to_world(xs, ys))
    x0 = max(int(np.floor(gx.min())) - pad, 0)
    x1 = min(int(np.ceil(gx.max())) + pad + 1, grid_shape[1])
    y0 = max(int(np.floor(gy.min())) - pad, 0)
    y1 = min(int(np.ceil(gy.max())) + pad + 1, grid_shape[0])
    return y0, x0, max(y1 - y0, 1), max(x1 - x0, 1)


def _union_grid(files, ref_wcs, pad=8):
    """Strip-mosaic grid (§12.5): a clean TAN WCS + shape covering the union
    footprint of every frame. Drift is nearly linear, so the union is a thin
    strip whose area grows like 1 + drift in FOVs, not its square.

    The tangent point sits at the middle frame's centre and the pixel
    scale/rotation copy the reference frame; no SIP terms - detector
    distortion does not extrapolate several FOV away, and each frame reaches
    the grid through its own full WCS anyway."""
    corners_world = []
    centers = []
    for path in files:
        header = sanitize_wcs_header(fits.getheader(path))
        w = WCS(header)
        ny, nx = int(header["NAXIS2"]), int(header["NAXIS1"])
        xs = np.array([0.0, nx - 1.0, 0.0, nx - 1.0])
        ys = np.array([0.0, 0.0, ny - 1.0, ny - 1.0])
        corners_world.append(w.pixel_to_world(xs, ys))
        centers.append(w.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0))

    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    mid = centers[len(centers) // 2]
    grid.wcs.crval = [float(mid.ra.deg), float(mid.dec.deg)]
    grid.wcs.cd = ref_wcs.pixel_scale_matrix
    grid.wcs.crpix = [1.0, 1.0]
    gx = np.concatenate([grid.world_to_pixel(c)[0] for c in corners_world])
    gy = np.concatenate([grid.world_to_pixel(c)[1] for c in corners_world])
    x0 = int(np.floor(gx.min())) - pad
    y0 = int(np.floor(gy.min())) - pad
    grid.wcs.crpix = [1.0 - x0, 1.0 - y0]
    shape = (int(np.ceil(gy.max())) - y0 + pad + 1,
             int(np.ceil(gx.max())) - x0 + pad + 1)
    return grid, shape


def _band_of(cutout, origin, nx, r0, r1):
    """Rows [r0:r1) of a registered cutout on the full grid width: NaN
    outside the cutout's window, its overlapping rows pasted in. ``cutout``
    may be an array or a row-sliceable memmap (only the needed rows load)."""
    y0, x0 = origin
    bh, bw = cutout.shape
    out = np.full((r1 - r0, nx), np.nan, dtype=np.float32)
    a0, a1 = max(r0, y0), min(r1, y0 + bh)
    if a1 > a0:
        out[a0 - r0:a1 - r0, x0:x0 + bw] = cutout[a0 - y0:a1 - y0]
    return out


_SUB: dict = {}


def _init_subtract(template, grid_wcs, stamps_world, cfg, gain, tmpl_median,
                   subtract_dir):
    from ..logs import quiet_dependency_warnings
    quiet_dependency_warnings()          # worker inherits the console's stderr
    _SUB.clear()
    _SUB.update(template=template, grid_wcs=grid_wcs, stamps_world=stamps_world,
                gain=gain, tmpl_median=tmpl_median,
                subtract_dir=Path(subtract_dir),
                backend=lib.get_backend(cfg.backend, cfg),
                khw=cfg.kernel_size // 2)


def _subtract_one(job):
    """Worker: reproject the template onto frame ``i``, subtract, write the
    difference image. Returns a small metrics dict (arrays stay in the worker)."""
    from reproject import reproject_interp

    i, path, fwhm_i, bkg_rms_i, scale_i = job
    template, grid_wcs, khw = _SUB["template"], _SUB["grid_wcs"], _SUB["khw"]
    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        header = sanitize_wcs_header(hdul[0].header)
    wcs = WCS(header)
    data_nosky = data - lib.grid_background(data)

    tmpl_f, footprint = reproject_interp(
        (template, grid_wcs), wcs, shape_out=data.shape, order="bilinear")
    bad_f = (footprint < 0.5) | ~np.isfinite(tmpl_f)
    bad_dilated = (binary_dilation(
        bad_f, structure=np.ones((2 * khw + 1, 2 * khw + 1), dtype=bool))
        if bad_f.any() else bad_f)
    tmpl_f = np.where(np.isfinite(tmpl_f), tmpl_f, _SUB["tmpl_median"])

    sx, sy = wcs.world_to_pixel(_SUB["stamps_world"])
    stamps_f = np.column_stack([sx, sy])
    meta = lib.FrameMeta(gain=_SUB["gain"], bkg_rms=bkg_rms_i, fwhm=fwhm_i,
                         tmpl_scale=scale_i)
    backend = _SUB["backend"]
    try:
        result = backend.subtract(data_nosky, tmpl_f, stamps_f, meta)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"i": i, "failed": True,
                "warn": f"{path}: subtraction failed ({exc}) - this frame "
                        "keeps its original photometry"}

    diff = result.diff
    invalid = ~np.isfinite(data) | bad_dilated
    diff[invalid] = np.nan
    diff_rms = float(_mad_std(diff))
    sub_chi = lib.star_chi(diff, data_nosky, stamps_f, meta)
    out = _SUB["subtract_dir"] / f"sub_{_stem(path)}.fits"
    _write_diff(out, diff, invalid, result, header, diff_rms, sub_chi,
                backend.name)
    return {"i": i, "file_sub": str(out), "kernel_sum": round(result.kernel_sum, 5),
            "diff_rms": round(diff_rms, 3), "sub_chi": round(sub_chi, 3)}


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
