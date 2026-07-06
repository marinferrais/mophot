"""Step 4 — calibrate: comparison ensemble, catalogs, zero points.

Phase 3 implements the ensemble path the `broeg` method needs (DESIGN.md
§4.4 Approach A): a master star list from the richest frame, matched
through every frame by sky position into a dense ``(aperture, star, time)``
matrix, with ``near_target`` detections excluded by construction and
variable comparisons rejected via the variability index. Cheap to re-run:
it only reads tables from step 3, never pixels.

Phase 4 adds the catalog cross-match (Approach B), per-frame / single /
ubercal zero points, the colour term and control-star selection — the
remaining methods fail loudly until then.
"""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from ..config import config_hash
from ..logs import logger
from ..noise import NoiseParams, comparison_variability_index
from .base import Context, StepError

NAME = "calibrate"
NEEDS = ("photometry",)
PRODUCTS = ("calib/zeropoints.ecsv", "calib/comps.ecsv", "calib/catalog.ecsv",
            "calib/matrix.npz")
SECTIONS = ("calibrate",)

log = logger.getChild(NAME)

MIN_SEPARATION_PX = 20.0     # blend guard between master-list stars
MATCH_PX = 2.5               # cross-frame match tolerance (pixels)
VARIABILITY_MAX = 2.0        # comps with a higher index are rejected
MIN_COMPS = 2


def _load_sources(store):
    """Per-frame detection lists from phot/sources.npz."""
    with np.load(store.path("phot/sources.npz"), allow_pickle=False) as npz:
        files = list(npz["files"])
        per_frame = []
        for i in range(len(files)):
            per_frame.append({
                name: npz[f"f{i:05d}_{name}"]
                for name in ("xy", "radec", "peak", "flux", "sky", "near_target")
            })
    return files, per_frame


def run(ctx: Context) -> dict:
    method = ctx.config.calibrate.method
    if method != "broeg":
        raise StepError(
            f"calibrate method {method!r} arrives with the Phase 4 method "
            "matrix; Phase 3 supports --set calibrate.method=broeg")

    frames = ctx.store.read_table("frames.ecsv")
    frames = frames[~np.asarray(frames["rejected"])]
    files, per_frame = _load_sources(ctx.store)
    n_time = len(files)
    if n_time != len(frames):
        raise StepError("frames.ecsv and sources.npz disagree — rerun photometry")

    # master list: the richest frame's detections, minus anything near a
    # target track, minus blends (pairs closer than MIN_SEPARATION_PX keep
    # only the brighter star)
    ref = int(np.argmax([len(p["xy"]) for p in per_frame]))
    ref_det = per_frame[ref]
    keep = ~ref_det["near_target"]
    xy, peak = ref_det["xy"], ref_det["peak"]
    order = np.argsort(peak)[::-1]
    for a in order:
        if not keep[a]:
            continue
        d = np.hypot(xy[:, 0] - xy[a, 0], xy[:, 1] - xy[a, 1])
        close = keep & (d < MIN_SEPARATION_PX) & (peak < peak[a])
        keep[close] = False
    master_ids = np.where(keep)[0]
    dropped_near = np.where(ref_det["near_target"])[0]
    log.info("reference frame %s: %d detections -> %d master stars "
             "(%d near a target, %d blend-culled)",
             files[ref], len(xy), len(master_ids), len(dropped_near),
             int((~keep).sum()) - len(dropped_near))

    master = SkyCoord(ref_det["radec"][master_ids, 0] * u.deg,
                      ref_det["radec"][master_ids, 1] * u.deg)
    pixscale = float(np.nanmedian(np.asarray(frames["pixscale_arcsec"], float)))
    tol_arcsec = MATCH_PX * (pixscale if np.isfinite(pixscale) else 1.0)

    n_ap = per_frame[ref]["flux"].shape[1]
    n_master = len(master_ids)
    matrix = np.full((n_ap, n_master, n_time), np.nan)
    sky = np.full((n_master, n_time), np.nan)
    for i, det in enumerate(per_frame):
        if len(det["radec"]) == 0:
            continue
        cand = SkyCoord(det["radec"][:, 0] * u.deg, det["radec"][:, 1] * u.deg)
        idx, sep, _ = master.match_to_catalog_sky(cand)
        ok = sep.arcsec < tol_arcsec
        matrix[:, ok, i] = det["flux"][idx[ok]].T
        sky[ok, i] = det["sky"][idx[ok]]

    # dense matrix: keep stars measured (finite, positive) in every frame
    ref_ap = n_ap // 2
    dense = np.all(np.isfinite(matrix[ref_ap]) & (matrix[ref_ap] > 0), axis=1)
    log.info("%d/%d master stars valid in all %d frames",
             int(dense.sum()), n_master, n_time)

    # variability index on the dense set (slow variables Broeg barely down-weights)
    params = NoiseParams(**{k: v for k, v in
                            ctx.store.load_manifest().get("instrument", {}).items()
                            if k != "observatory"})
    fwhm = np.asarray(frames["fwhm_px"], dtype=float)
    r_ref = _ref_radius_px(ctx, fwhm, ref_ap)
    n_pix = np.pi * r_ref ** 2
    n_ann = np.maximum(np.pi * ((8.0 * fwhm) ** 2 - (5.0 * fwhm) ** 2), 1.0)
    vindex = np.full(n_master, np.nan)
    dense_ids = np.where(dense)[0]
    if len(dense_ids) >= 3:
        vindex[dense_ids] = comparison_variability_index(
            matrix[ref_ap][dense_ids].T, sky[dense_ids].T,
            n_pix, n_ann, np.zeros(n_time), params)

    kept = dense.copy()
    reasons = np.array([""] * n_master, dtype=object)
    reasons[~dense] = "not_in_all_frames"
    if ctx.config.calibrate.reject_variable_comps:
        variable = dense & (vindex > VARIABILITY_MAX)
        kept &= ~variable
        reasons[variable] = "variable"
        if variable.any():
            log.info("rejected %d variable comp(s), index > %.1f",
                     int(variable.sum()), VARIABILITY_MAX)
    if int(kept.sum()) < MIN_COMPS:
        raise StepError(f"only {int(kept.sum())} usable comparison stars — "
                        "field too sparse for the ensemble")

    cfg_hash = config_hash(ctx.config, SECTIONS)

    # census of every master candidate (§7), near-target rejects included
    rows = []
    for j, mid in enumerate(master_ids):
        rows.append({
            "comp_id": j, "ra": float(ref_det["radec"][mid, 0]),
            "dec": float(ref_det["radec"][mid, 1]),
            "cat_mag": np.nan, "cat_mag_err": np.nan, "cat_color": np.nan,
            "variability_index": float(vindex[j]), "weight": np.nan,
            "kept": bool(kept[j]), "drop_reason": str(reasons[j]),
            "near_target": False,
        })
    for k, mid in enumerate(dropped_near):
        rows.append({
            "comp_id": n_master + k, "ra": float(ref_det["radec"][mid, 0]),
            "dec": float(ref_det["radec"][mid, 1]),
            "cat_mag": np.nan, "cat_mag_err": np.nan, "cat_color": np.nan,
            "variability_index": np.nan, "weight": np.nan,
            "kept": False, "drop_reason": "near_target", "near_target": True,
        })
    ctx.store.write_table(Table(rows=rows), "calib/comps.ecsv", step=NAME,
                          config_hash=cfg_hash, inputs=["phot/sources.npz"])

    # the dense comp cube the solvers consume (bulky -> compressed store)
    np.savez_compressed(
        ctx.store.prepare("calib/matrix.npz"),
        comp_flux=matrix[:, kept, :], comp_sky=sky[kept, :],
        comp_ra=ref_det["radec"][master_ids[kept], 0],
        comp_dec=ref_det["radec"][master_ids[kept], 1],
        files=np.array(files, dtype=str),
        jd=np.asarray(frames["jd_mid"], dtype=float),
    )

    # broeg is relative: no zero points yet (Phase 4 fills these for the
    # catalog methods) — the table still exists so the §7 contract holds
    nancol = np.full(n_time, np.nan)
    ctx.store.write_table(
        Table({"file": files, "zp": nancol, "zp_err": nancol.copy(),
               "n_used": np.zeros(n_time, dtype=int),
               "method": [method] * n_time}),
        "calib/zeropoints.ecsv", step=NAME, config_hash=cfg_hash,
        inputs=["phot/sources.npz"])
    ctx.store.write_table(
        Table(names=("ra", "dec", "mag", "mag_err", "color"),
              dtype=(float,) * 5),
        "calib/catalog.ecsv", step=NAME, config_hash=cfg_hash, inputs=[])

    all_frames = ctx.store.read_table("frames.ecsv")
    all_frames["zp"] = np.nan
    all_frames["zp_err"] = np.nan
    all_frames["n_zp_stars"] = 0
    ctx.store.write_table(all_frames, "frames.ecsv", step=NAME,
                          config_hash=cfg_hash,
                          inputs=["frames.ecsv", "calib/zeropoints.ecsv"])

    return {
        "method": method,
        "n_comps": int(kept.sum()),
        "n_variable_rejected": int((reasons == "variable").sum()),
        "n_near_target": len(dropped_near),
    }


def _ref_radius_px(ctx, fwhm, ref_ap):
    """Pixel radius of the representative aperture, per frame."""
    phot = ctx.config.photometry
    if phot.fixed_aperture_px:
        return np.full_like(fwhm, float(phot.fixed_aperture_px[ref_ap]))
    rr = phot.relative_radii
    return np.linspace(rr.start, rr.stop, rr.n)[ref_ap] * fwhm
