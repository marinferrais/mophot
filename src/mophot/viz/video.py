"""The frame-by-frame diagnostic movie (DESIGN.md §4.6).

Left: each (z-scaled) frame with overlays driven entirely by the persisted
tables — kept comparison stars, the control star, and every target's
aperture (circle, or the capsule endpoints when trailed). Right: the
primary target's lightcurve and the FWHM/airmass conditions, each with a
time cursor on the current frame. Frames are re-read from disk on demand;
nothing is recomputed.

Written with ffmpeg when available (``movie.mp4``), else falls back to a
pillow GIF (``movie.gif``) with a warning.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.animation as animation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.io import fits  # noqa: E402
from astropy.visualization import ZScaleInterval  # noqa: E402
from astropy.wcs import WCS  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from ..logs import logger  # noqa: E402

log = logger.getChild("video")


def render_movie(out_base, frames, track, lc, comps, control_meta,
                 sanitize_header, fps=5, step=1, dpi=100):
    """Render the movie next to ``out_base`` (extension decided by the
    writer available); returns the written path."""
    good = ~np.asarray(frames["rejected"])
    files = list(np.asarray(frames["file"])[good])[::step]
    jds = np.asarray(frames["jd_mid"], dtype=float)[good][::step]
    if not files:
        return None

    kept = comps[np.asarray(comps["kept"], dtype=bool)] if len(comps) else comps
    slugs = sorted(set(str(s) for s in track["target"]))
    colors = {s: f"C{i}" for i, s in enumerate(slugs)}
    primary = str(lc.meta.get("slug", slugs[0] if slugs else ""))
    ap_px = np.asarray(lc["aperture_px"], dtype=float)
    lc_jd_all = np.asarray(lc["epoch_jd"], dtype=float)

    fig = plt.figure(figsize=(12, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0])
    ax_img = fig.add_subplot(gs[:, 0])
    ax_lc = fig.add_subplot(gs[0, 1])
    ax_cond = fig.add_subplot(gs[1, 1])

    t0 = float(np.floor(np.nanmin(lc_jd_all)))
    mag = np.asarray(lc["mag"], dtype=float)
    okm = np.isfinite(mag)
    ax_lc.plot(lc_jd_all[okm] - t0, mag[okm], ".", ms=5, color="C0")
    ax_lc.invert_yaxis()
    ax_lc.set_ylabel("mag")
    ax_lc.set_title(f"{primary} — {lc.meta.get('method')}", fontsize=10)
    cursor_lc = ax_lc.axvline(jds[0] - t0, color="C3", lw=1)

    tf = np.asarray(frames["jd_mid"], dtype=float)[good] - t0
    ax_cond.plot(tf, np.asarray(frames["fwhm_px"], dtype=float)[good],
                 ".-", ms=4, color="C0", label="FWHM px")
    ax_cond2 = ax_cond.twinx()
    ax_cond2.plot(tf, np.asarray(frames["airmass"], dtype=float)[good],
                  ".-", ms=4, color="C3", label="airmass")
    ax_cond.set_xlabel(f"JD - {t0:.0f}")
    ax_cond.set_ylabel("FWHM (px)", color="C0")
    ax_cond2.set_ylabel("airmass", color="C3")
    cursor_cond = ax_cond.axvline(jds[0] - t0, color="C3", lw=1)

    zscale = ZScaleInterval()

    def draw(i):
        ax_img.clear()
        path = files[i]
        with fits.open(path, memmap=False) as hdul:
            data = np.asarray(hdul[0].data, dtype=float)
            wcs = WCS(sanitize_header(hdul[0].header))
        vmin, vmax = zscale.get_limits(data)
        ax_img.imshow(data, origin="lower", cmap="gray_r",
                      vmin=vmin, vmax=vmax)

        if len(kept):
            x, y = wcs.world_to_pixel_values(
                np.asarray(kept["ra"], dtype=float),
                np.asarray(kept["dec"], dtype=float))
            for xx, yy in zip(np.atleast_1d(x), np.atleast_1d(y)):
                ax_img.add_patch(Circle((xx, yy), 6, fill=False,
                                        color="cyan", lw=0.8, alpha=0.8))
        for slug, ctl in (control_meta or {}).items():
            cx, cy = wcs.world_to_pixel_values(ctl["ra"], ctl["dec"])
            ax_img.plot(float(cx), float(cy), "s", ms=10, mfc="none",
                        mec="yellow", mew=1.2)

        rows = track[track["file"] == path]
        i_all = int(np.argmin(np.abs(lc_jd_all - jds[i])))
        for row in rows:
            slug = str(row["target"])
            color = colors.get(slug, "lime")
            r = ap_px[i_all] if slug == primary and np.isfinite(ap_px[i_all]) \
                else 6.0
            x = row["x_refined"] if row["refined"] else row["x"]
            y = row["y_refined"] if row["refined"] else row["y"]
            if row["trail_px"] > 1.0:
                ax_img.plot([row["x0"], row["x1"]], [row["y0"], row["y1"]],
                            "-", color=color, lw=1)
                for ex, ey in ((row["x0"], row["y0"]), (row["x1"], row["y1"])):
                    ax_img.add_patch(Circle((ex, ey), r, fill=False,
                                            color=color, lw=1.0))
            else:
                ax_img.add_patch(Circle((float(x), float(y)), r, fill=False,
                                        color=color, lw=1.2))
            ax_img.annotate(slug, (float(x), float(y)),
                            xytext=(4, 4), textcoords="offset points",
                            color=color, fontsize=7)
        ax_img.set_title(f"{path.split(chr(92))[-1].split('/')[-1]}   "
                         f"JD {jds[i]:.5f}", fontsize=9)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        cursor_lc.set_xdata([jds[i] - t0])
        cursor_cond.set_xdata([jds[i] - t0])
        return []

    anim = animation.FuncAnimation(fig, draw, frames=len(files), blit=False)
    if animation.FFMpegWriter.isAvailable():
        out = out_base.with_suffix(".mp4")
        anim.save(out, writer=animation.FFMpegWriter(fps=fps), dpi=dpi)
    else:
        out = out_base.with_suffix(".gif")
        log.warning("ffmpeg not found — writing a GIF instead of MP4")
        anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out
