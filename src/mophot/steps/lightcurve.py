"""Step 5 — lightcurve: combine target photometry x calibration, per target.

Phase 3 implements the `broeg` assembly (DESIGN.md §4.5): for every target,
the persisted comp matrix + the target's aperture ladder go through Eloy's
Broeg weighting; the best aperture is picked by differential scatter; the
noise model predicts per-point errors (optionally rescaled to the observed
scatter, red-noise beta recorded). Writes ``lightcurves/<slug>.ecsv``.

Phase 4 adds the full method matrix, the optimal-aperture floor, the flag
bitmask beyond the basics, and the ``.rst`` / ALCDEF / ``.npz`` exports.
"""

from __future__ import annotations

import warnings

import numpy as np
from astropy.table import Table
from eloy import flux as eloy_flux

from ..config import config_hash, target_slug
from ..logs import logger
from ..noise import (NoiseParams, differential_error_budget,
                     point_to_point_scatter, red_noise_beta, scintillation_rms)
from .base import Context, StepError

NAME = "lightcurve"
NEEDS = ("photometry", "calibrate")
SECTIONS = ("lightcurve",)

log = logger.getChild(NAME)

RED_NOISE_WINDOW_D = 0.05     # detrend window for the Pont beta (days)


def PRODUCTS(config):
    """One product of record per configured target (callable per §4.2)."""
    return tuple(f"lightcurves/{target_slug(t.id)}.ecsv" for t in config.targets)


def run(ctx: Context) -> dict:
    method = ctx.config.calibrate.method
    if method != "broeg":
        raise StepError(
            f"lightcurve assembly for {method!r} arrives with the Phase 4 "
            "method matrix; Phase 3 supports --set calibrate.method=broeg")

    frames = ctx.store.read_table("frames.ecsv")
    frames = frames[~np.asarray(frames["rejected"])]
    targets_table = ctx.store.read_table("phot/targets.ecsv")
    manifest = ctx.store.load_manifest()
    params = NoiseParams(**{k: v for k, v in
                            manifest.get("instrument", {}).items()
                            if k != "observatory"})

    with np.load(ctx.store.path("calib/matrix.npz")) as npz:
        comp_flux = npz["comp_flux"]          # (n_ap, n_comp, n_time)
        comp_sky = npz["comp_sky"]            # (n_comp, n_time)
        files = list(npz["files"])
        jd = npz["jd"]
    n_ap, n_comp, n_time = comp_flux.shape
    order = {f: i for i, f in enumerate(files)}

    fwhm = np.asarray(frames["fwhm_px"], dtype=float)
    airmass = np.asarray(frames["airmass"], dtype=float)
    exptime = np.asarray(frames["exptime"], dtype=float)
    radii_px = _ladder_px(ctx, fwhm)                     # (n_ap, n_time)
    scint = scintillation_rms(params.diameter_cm, airmass,
                              params.elevation_m, exptime)

    cfg_hash = config_hash(ctx.config, SECTIONS)
    cfg = ctx.config.lightcurve
    metrics: dict = {"n_targets": len(ctx.config.targets)}

    for t in ctx.config.targets:
        slug = target_slug(t.id)
        rows = targets_table[targets_table["target"] == slug]
        if len(rows) == 0:
            raise StepError(f"no photometry rows for target {slug!r}")
        idx = np.array([order[f] for f in rows["file"]])

        tgt_flux = np.full((n_ap, n_time), np.nan)
        tgt_err = np.full((n_ap, n_time), np.nan)
        for a in range(n_ap):
            tgt_flux[a, idx] = np.asarray(rows[f"flux_{a}"], dtype=float)
            tgt_err[a, idx] = np.asarray(rows[f"flux_err_{a}"], dtype=float)
        valid = np.zeros(n_time, dtype=bool)
        valid[idx] = np.asarray(rows["valid"], dtype=bool)
        contaminated = np.zeros(n_time, dtype=bool)
        contaminated[idx] = np.asarray(rows["contaminated"], dtype=bool)
        sky_t = np.full(n_time, np.nan)
        sky_t[idx] = np.asarray(rows["sky"], dtype=float)

        # neutralise unusable frames before the solve (auto_diff cannot take
        # NaNs); blanked out again right after
        solve_flux = tgt_flux.copy()
        bad = ~valid | ~np.isfinite(tgt_flux[n_ap // 2]) | (tgt_flux[n_ap // 2] <= 0)
        for a in range(n_ap):
            fill = np.nanmedian(np.where(bad, np.nan, solve_flux[a]))
            solve_flux[a, bad] = fill if np.isfinite(fill) else 1.0

        full = np.concatenate([comp_flux, solve_flux[:, None, :]], axis=1)
        with warnings.catch_warnings():
            # eloy's weighting emits benign all-NaN-slice RuntimeWarnings
            warnings.simplefilter("ignore", RuntimeWarning)
            diffs, weights = eloy_flux.auto_diff(full, n_comp)
            best = int(eloy_flux.optimal_flux(diffs[:, n_comp], method="stddiff"))

        lc_flux = diffs[best, n_comp].astype(float).copy()
        lc_flux[bad] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            mag = -2.5 * np.log10(lc_flux)
        clean = np.isfinite(mag) & ~contaminated
        mag -= np.nanmedian(mag[clean]) if clean.any() else 0.0

        # a-priori errors at the chosen aperture, optionally rescaled (§13)
        n_pix = np.pi * radii_px[best] ** 2
        r_in = np.maximum(radii_px.max(axis=0), 5.0 * fwhm)
        n_ann = np.maximum(np.pi * ((8.0 * fwhm) ** 2 - r_in ** 2), 1.0)
        w = np.asarray(weights[best][:n_comp], dtype=float)
        rel, _terms = differential_error_budget(
            tgt_flux[best], sky_t, comp_flux[best], comp_sky, w,
            n_pix, n_ann, scint, params)
        # NOTE: like phot_diff, the rescale reads consecutive differences, so
        # signal much faster than the cadence would leak in; Phase 4 can
        # detrend first (as red_noise_beta already does) if that ever bites.
        pp = point_to_point_scatter(mag[clean])
        pred = float(np.nanmedian(1.0857 * rel[clean])) if clean.any() else np.nan
        ratio = pp / pred if (np.isfinite(pp) and pred and np.isfinite(pred)) else np.nan
        rescaled = False
        if cfg.rescale_errors and np.isfinite(ratio) and ratio > 0:
            rel = rel * ratio
            rescaled = True
        err_pho = 1.0857 * rel
        err_pho[~np.isfinite(mag)] = np.nan

        beta, sigma_red = 1.0, 0.0
        if cfg.red_noise:
            beta, sigma_red = red_noise_beta(jd, lc_flux, clean, cfg.bin_size,
                                             RED_NOISE_WINDOW_D)

        flags = []
        max_x = ctx.config.ingest.max_airmass
        max_f = ctx.config.ingest.max_fwhm_factor
        med_fwhm = float(np.nanmedian(fwhm))
        for i in range(n_time):
            f = []
            if contaminated[i]:
                f.append("CONTAMINATED")
            if not valid[i]:
                f.append("INVALID")
            if max_x and airmass[i] > max_x:
                f.append("HIGH_AIRMASS")
            if max_f and fwhm[i] > max_f * med_fwhm:
                f.append("BAD_FWHM")
            flags.append(";".join(f))

        with np.errstate(divide="ignore", invalid="ignore"):
            snr = 1.0 / rel
        lc = Table({
            "epoch_jd": jd, "mag": mag, "err_pho": err_pho,
            "err_abs": np.full(n_time, np.nan),     # relative method (§13)
            "flux_rel": lc_flux, "snr": snr,
            "zp": np.full(n_time, np.nan), "zp_err": np.full(n_time, np.nan),
            "airmass": airmass, "fwhm": fwhm, "exptime": exptime,
            "filter": frames["filter"], "band": frames["band"],
            "flags": flags,
            "aperture_px": radii_px[best],
            "aperture_fwhm": radii_px[best] / fwhm,
        })
        scatter_mmag = round(pp * 1000.0, 2) if np.isfinite(pp) else None
        lc.meta.update({
            "target": t.id, "slug": slug, "origin": "config",
            "observatory": manifest.get("observatory", ""),
            "method": f"{method}/stddiff", "band": str(frames["band"][0]),
            "best_aperture": best, "n_comps": n_comp,
            "scatter_mmag": scatter_mmag, "rescaled": rescaled,
            "beta": round(float(beta), 3), "sigma_red": float(sigma_red),
        })
        ctx.store.write_table(
            lc, f"lightcurves/{slug}.ecsv", step=NAME, config_hash=cfg_hash,
            inputs=["phot/targets.ecsv", "calib/matrix.npz"])
        log.info("%s: %d points, scatter %.1f mmag, aperture %.1f px, beta %.2f",
                 slug, int(clean.sum()), (pp or np.nan) * 1000.0,
                 float(np.nanmedian(radii_px[best])), beta)
        metrics[f"{slug}_scatter_mmag"] = scatter_mmag
        metrics[f"{slug}_n_points"] = int(clean.sum())

    return metrics


def _ladder_px(ctx, fwhm):
    """(n_ap, n_time) pixel radii of the ladder actually measured."""
    phot = ctx.config.photometry
    if phot.fixed_aperture_px:
        fixed = np.asarray(phot.fixed_aperture_px, dtype=float)
        return np.repeat(fixed[:, None], len(fwhm), axis=1)
    rr = phot.relative_radii
    return np.linspace(rr.start, rr.stop, rr.n)[:, None] * fwhm[None, :]
