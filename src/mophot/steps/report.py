"""Step 6 — report: run summary, diagnostic plots, the frame video.

All rendered from the persisted tables — no recomputation:
``summary.txt`` (the manifest in prose), one multi-panel diagnostics figure
per target (bonus targets get the lightcurve panel only), and the
frame-by-frame movie with every target's aperture, the kept comps and the
control star overlaid. Plots and video honour both the ``[report]`` config
and the ``--no-plots`` / ``--no-video`` run flags; the movie is best-effort
(mp4 with ffmpeg, gif otherwise) and never gates staleness.
"""

from __future__ import annotations

import numpy as np

from ..exports import binned_curve
from ..logs import logger
from ..naming import stem_for
from ..store import summary_lines
from .base import Context

NAME = "report"
NEEDS = ("lightcurve",)
SECTIONS = ("report",)

log = logger.getChild(NAME)


def PRODUCTS(config):
    # the figures and the movie are terminal deliverables named with the
    # runtime night stem (mophot.naming) - only the summary is static
    return ("report/summary.txt",)


def run(ctx: Context) -> dict:
    manifest = ctx.store.load_manifest()
    lines = summary_lines(manifest, ctx.store.work_dir)
    path = ctx.store.prepare("report/summary.txt")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    metrics: dict = {"n_summary_lines": len(lines)}

    cfg = ctx.config.report
    do_plots = cfg.plots and not ctx.no_plots
    do_video = cfg.video and not ctx.no_video
    if not (do_plots or do_video):
        log.info("summary written to %s (plots/video disabled)", path)
        return metrics

    frames = ctx.store.read_table("frames.ecsv")
    targets_map = {}
    for slug, info in manifest.get("targets", {}).items():
        targets_map[slug] = (info.get("origin", "config")
                             if isinstance(info, dict) else str(info))

    if do_plots:
        from ..viz.plots import diagnostics_figure

        with np.load(ctx.store.path("calib/matrix.npz")) as npz:
            matrix = {key: npz[key] for key in ("comp_flux", "ref_ap", "jd")}
        n_plots = 0
        for slug, origin in targets_map.items():
            lc = ctx.store.read_table(f"lightcurves/{slug}.ecsv")
            control = ctx.store.read_table(f"lightcurves/{slug}.control.ecsv")
            good = (np.asarray(lc["flag_bits"], dtype=int) == 0) \
                & np.isfinite(np.asarray(lc["mag"], dtype=float))
            binned = binned_curve(
                lc["epoch_jd"], lc["mag"], lc["err_pho"], good,
                ctx.config.lightcurve.bin_size, lc.meta.get("beta", 1.0))
            fig = diagnostics_figure(lc, frames, matrix, control, binned,
                                     full=(origin == "config"))
            out = ctx.store.prepare(
                f"report/{stem_for(slug, manifest, frames)}.png")
            fig.savefig(out, dpi=130)
            import matplotlib.pyplot as plt
            plt.close(fig)
            log.info("wrote %s", out)
            n_plots += 1
        metrics["n_plots"] = n_plots

    if do_video:
        from ..viz.video import render_movie
        from .ingest import sanitize_wcs_header
        from .photometry import ANNULUS_OUT_FWHM

        track = ctx.store.read_table("track.ecsv")
        comps = ctx.store.read_table("calib/comps.ecsv")
        catalog = ctx.store.read_table("calib/catalog.ecsv")
        targets_tbl = ctx.store.read_table("phot/targets.ecsv")
        with np.load(ctx.store.path("calib/matrix.npz")) as npz:
            matrix = {key: npz[key]
                      for key in ("comp_flux", "ref_ap", "jd", "files")}
        primary = next((s for s, o in targets_map.items() if o == "config"),
                       next(iter(targets_map), None))
        if primary is not None:
            lc = ctx.store.read_table(f"lightcurves/{primary}.ecsv")
            control = ctx.store.read_table(
                f"lightcurves/{primary}.control.ecsv")
            out = render_movie(
                ctx.store.prepare(f"report/{stem_for(primary, manifest, frames)}"),
                frames, track, lc, comps,
                manifest.get("control", {}), sanitize_wcs_header,
                fps=cfg.video_fps, step=max(1, int(cfg.video_step)),
                matrix=matrix, control=control, catalog=catalog,
                targets=targets_tbl, annulus_out_fwhm=ANNULUS_OUT_FWHM)
            if out is not None:
                log.info("wrote %s", out)
                metrics["movie"] = out.name

    return metrics
