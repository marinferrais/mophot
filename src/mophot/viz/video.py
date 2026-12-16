"""The frame-by-frame diagnostic movie.

Left: each (z-scaled) frame with overlays driven entirely by the persisted
tables — kept comparison stars, the control star, every target's aperture
(circle, or the capsule endpoints when trailed) — plus a corner readout of
the per-frame numbers (aperture, detections, ensemble size, catalog/ZP
stars). Middle: cutouts of the primary target with the aperture actually
used, its sky annulus (a stadium annulus when trailed) and the apertures of
any comparison/control stars in the window, on the frame and on the
difference image when the subtract step ran.
Right: the same table-driven panels as the diagnostics figure — lightcurve,
control star, raw ensemble, zero points, conditions — each with a time
cursor on the current frame. Frames are re-read from disk on demand;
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
from matplotlib.patches import Circle, Polygon  # noqa: E402

from ..logs import logger  # noqa: E402
from ..phot.detect import ANNULUS_INNER_FWHM, ANNULUS_MIN_WIDTH_FWHM  # noqa: E402
from .plots import _comps_panel, _conditions_panel, _control_panel, \
    _zp_panel  # noqa: E402

log = logger.getChild("video")

_ZSCALE = ZScaleInterval()

# a round (target-tracked) target with a trail this large means the mount
# trailed the field: the comps were measured in capsules, so draw them so
# (matches photometry.TRAIL_MIN_FWHM and its round/trail decision)
_COMP_TRAIL_MIN_FWHM = 0.3


def _subset(frames, name, good, step, dtype=None):
    """A frames.ecsv column masked+stepped like the movie's file list, or
    None when the column does not exist (older work dirs)."""
    if name not in frames.colnames:
        return None
    col = np.asarray(frames[name]) if dtype is None else \
        np.asarray(frames[name], dtype=dtype)
    return col[good][::step]


def _capsule_outline(p0, p1, r, n=24):
    """Boundary of the stadium aperture: all points at distance ``r`` from
    the segment p0–p1 — two semicircular caps joined by straight flanks
    (the exact geometry :func:`mophot.phot.apertures.stadium_photometry`
    integrates). Returns an (2n, 2) point array for a closed Polygon."""
    (x0, y0), (x1, y1) = p0, p1
    theta = np.arctan2(y1 - y0, x1 - x0)
    cap1 = theta - np.pi / 2 + np.linspace(0.0, np.pi, n)   # far side of p1
    cap0 = theta + np.pi / 2 + np.linspace(0.0, np.pi, n)   # far side of p0
    return np.concatenate([
        np.column_stack([x1 + r * np.cos(cap1), y1 + r * np.sin(cap1)]),
        np.column_stack([x0 + r * np.cos(cap0), y0 + r * np.sin(cap0)]),
    ])


def _target_xy(row):
    """The target centre photometry used — the refined one when available."""
    return (float(row["x_refined"] if row["refined"] else row["x"]),
            float(row["y_refined"] if row["refined"] else row["y"]))


def _capsule_endpoints(row, x, y):
    """The trail endpoints (track.ecsv) shifted onto the (possibly refined)
    centre exactly as photometry shifts them."""
    mid = np.array([(row["x0"] + row["x1"]) / 2.0,
                    (row["y0"] + row["y1"]) / 2.0])
    p0 = np.array([row["x0"], row["y0"]], dtype=float) + ((x, y) - mid)
    p1 = np.array([row["x1"], row["y1"]], dtype=float) + ((x, y) - mid)
    return p0, p1


def _aperture_overlay(ax, row, r, color, is_capsule):
    """The target's aperture on ``ax``: the true capsule when the photometry
    step measured a capsule, else a circle — endpoints shifted onto the
    (possibly refined) centre exactly as photometry shifts them. ``is_capsule``
    comes from the recorded ``aperture_kind``, NOT the ephemeris trail (the
    two disagree for a round, target-tracked object)."""
    x, y = _target_xy(row)
    if is_capsule:
        p0, p1 = _capsule_endpoints(row, x, y)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "-", color=color, lw=0.8,
                alpha=0.7)
        ax.add_patch(Polygon(_capsule_outline(p0, p1, r), closed=True,
                             fill=False, edgecolor=color, lw=1.2))
    else:
        ax.add_patch(Circle((x, y), r, fill=False, color=color, lw=1.2))
    return x, y


def _annulus_px(max_r, fwhm, annulus_out_fwhm, is_capsule):
    """``(r_in, r_out)`` of the background annulus in pixels, mirroring
    :func:`mophot.phot.detect.annulus_radii` (circle) and the stadium annulus
    of :func:`mophot.phot.apertures.stadium_photometry` (capsule). ``max_r`` is
    the widest ladder radius (the aperture edge the annulus sits outside)."""
    if is_capsule:
        r_in = max_r
        r_out = max(annulus_out_fwhm * fwhm, max_r + ANNULUS_MIN_WIDTH_FWHM * fwhm)
    else:
        r_in = max(max_r, ANNULUS_INNER_FWHM * fwhm)
        r_out = max(annulus_out_fwhm * fwhm, r_in + ANNULUS_MIN_WIDTH_FWHM * fwhm)
    return r_in, r_out


def _annulus_overlay(ax, row, r_in, r_out, color, is_capsule):
    """The sky annulus photometry sampled, as a dashed concentric pair: two
    circles, or two stadium outlines when the target was measured with a
    capsule (the same isocontours the background median is taken over). Drawn
    dashed and opaque so the thin rings survive video compression."""
    x, y = _target_xy(row)
    if is_capsule:
        p0, p1 = _capsule_endpoints(row, x, y)
        for rr in (r_in, r_out):
            ax.add_patch(Polygon(_capsule_outline(p0, p1, rr), closed=True,
                                 fill=False, edgecolor=color, lw=1.0,
                                 ls="--", alpha=0.85))
    else:
        for rr in (r_in, r_out):
            ax.add_patch(Circle((x, y), rr, fill=False, color=color, lw=1.0,
                                ls="--", alpha=0.85))


def _is_capsule(path, slug, row, ap_kind):
    """Whether the photometry step measured a capsule for this frame×target
    (from ``phot/targets.ecsv``); falls back to the ephemeris trail for a
    work dir written before ``aperture_kind`` was recorded."""
    if ap_kind is not None and (path, slug) in ap_kind:
        return ap_kind[(path, slug)] == "capsule"
    return bool(row["trail_px"] > 1.0)


def _cutout_panel(ax, data, row, r, fwhm, color, title, is_capsule, diff=False,
                  comps_xy=None, ctrl_xy=None, annulus=None, comp_vec=None):
    """Cutout around the primary target with its aperture overlaid — plus its
    sky ``annulus`` ``(r_in, r_out)`` when given, and the apertures (no annulus)
    of any comparison stars ``comps_xy`` / control stars ``ctrl_xy`` that land
    in the window. When ``comp_vec`` (the shared field trail vector) is given
    the comps are drawn as capsules — the aperture they were measured in on a
    target-tracked night. ``diff`` uses robust symmetric limits (a difference
    image is noise around zero); otherwise the usual z-scale."""
    ax.clear()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    if data is None or row is None:
        ax.text(0.5, 0.5, "no difference image" if diff else "target not in FOV",
                ha="center", va="center", transform=ax.transAxes, fontsize=8)
        return
    x = float(row["x_refined"] if row["refined"] else row["x"])
    y = float(row["y_refined"] if row["refined"] else row["y"])
    if not (np.isfinite(x) and np.isfinite(y)):
        ax.text(0.5, 0.5, "target not in FOV", ha="center", va="center",
                transform=ax.transAxes, fontsize=8)
        return
    h, w = data.shape
    half = int(np.ceil(max(2.2 * r, 3.5 * fwhm, 20.0)))
    if annulus is not None:          # widen so the whole sky annulus is visible
        half = max(half, int(np.ceil(annulus[1] + 2.0)))
    x0, x1 = max(int(x) - half, 0), min(int(x) + half + 1, w)
    y0, y1 = max(int(y) - half, 0), min(int(y) + half + 1, h)
    cut = data[y0:y1, x0:x1]
    finite = cut[np.isfinite(cut)]
    if cut.size == 0 or finite.size < 9:
        ax.text(0.5, 0.5, "off frame", ha="center", va="center",
                transform=ax.transAxes, fontsize=8)
        return
    if diff:
        med = float(np.median(finite))
        mad = 1.4826 * float(np.median(np.abs(finite - med))) or 1.0
        vmin, vmax = med - 5.0 * mad, med + 5.0 * mad
    else:
        vmin, vmax = _ZSCALE.get_limits(finite)
    ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax,
              extent=(x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5))
    _aperture_overlay(ax, row, r, color, is_capsule)
    if annulus is not None:
        _annulus_overlay(ax, row, annulus[0], annulus[1], color, is_capsule)
    # comparison and control stars in the window get just their aperture
    # (a capsule when the field trailed, matching how they were measured)
    lo_x, hi_x, lo_y, hi_y = x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5
    for cx, cy in (comps_xy if comps_xy is not None else ()):
        if lo_x <= cx <= hi_x and lo_y <= cy <= hi_y:
            if comp_vec is not None:
                p0 = np.array([cx - comp_vec[0] / 2.0, cy - comp_vec[1] / 2.0])
                p1 = np.array([cx + comp_vec[0] / 2.0, cy + comp_vec[1] / 2.0])
                ax.add_patch(Polygon(_capsule_outline(p0, p1, r), closed=True,
                                     fill=False, edgecolor="cyan", lw=1.0,
                                     alpha=0.9))
            else:
                ax.add_patch(Circle((cx, cy), r, fill=False, color="cyan",
                                    lw=1.0, alpha=0.9))
    for cx, cy in (ctrl_xy or ()):
        if lo_x <= cx <= hi_x and lo_y <= cy <= hi_y:
            ax.plot(cx, cy, "s", ms=10, mfc="none", mec="yellow", mew=1.2)


def render_movie(out_base, frames, track, lc, comps, control_meta,
                 sanitize_header, fps=5, step=1, dpi=100,
                 matrix=None, control=None, catalog=None, targets=None,
                 annulus_out_fwhm=8.0):
    """Render the movie next to ``out_base`` (extension decided by the
    writer available); returns the written path.

    ``matrix`` (the calib matrix.npz as a dict incl. ``files``), ``control``
    (the primary's control curve), ``catalog`` (calib/catalog.ecsv) and
    ``targets`` (phot/targets.ecsv, for the recorded ``aperture_kind`` and the
    ladder radii behind the sky annulus) are optional: without them the
    corresponding panels show their usual "not available" text (and the
    aperture shape falls back to the ephemeris trail, the cutout annulus is
    omitted), so old callers keep working. ``annulus_out_fwhm`` is the
    photometry step's annulus outer radius in FWHM (its ``ANNULUS_OUT_FWHM``).
    """
    good = ~np.asarray(frames["rejected"])
    files = list(np.asarray(frames["file"])[good])[::step]
    jds = np.asarray(frames["jd_mid"], dtype=float)[good][::step]
    if not files:
        return None

    kept = comps[np.asarray(comps["kept"], dtype=bool)] if len(comps) else comps
    slugs = sorted(set(str(s) for s in track["target"]))
    colors = {s: f"C{i}" for i, s in enumerate(slugs)}
    primary = str(lc.meta.get("slug", slugs[0] if slugs else ""))
    method = str(lc.meta.get("method", ""))
    catalog_name = str(lc.meta.get("catalog", "") or "")
    ap_px = np.asarray(lc["aperture_px"], dtype=float)
    ap_arcsec = (np.asarray(lc["aperture_arcsec"], dtype=float)
                 if "aperture_arcsec" in lc.colnames else None)
    lc_jd_all = np.asarray(lc["epoch_jd"], dtype=float)

    # the aperture kind photometry actually chose, per frame×target (a round,
    # target-tracked object gets a circle even though the ephemeris trails)
    ap_kind = None
    max_r_map = None
    if targets is not None and "aperture_kind" in targets.colnames:
        ap_kind = {(str(f), str(t)): str(k) for f, t, k in zip(
            targets["file"], targets["target"], targets["aperture_kind"])}
        # widest ladder radius per frame×target — the aperture edge the sky
        # annulus sits outside (drawn in the cutouts)
        r_cols = [c for c in targets.colnames if c.startswith("r_px_")]
        if r_cols:
            max_r = np.nanmax(np.column_stack(
                [np.asarray(targets[c], dtype=float) for c in r_cols]), axis=1)
            max_r_map = {(str(f), str(t)): float(m) for f, t, m in zip(
                targets["file"], targets["target"], max_r)}

    # per-frame bookkeeping, aligned with the movie's (stepped) file list
    fwhm_f = _subset(frames, "fwhm_px", good, step, float)
    n_det = _subset(frames, "n_detected", good, step, int)
    n_zp = _subset(frames, "n_zp_stars", good, step, int)
    file_sub = _subset(frames, "file_sub", good, step)

    # ensemble depth per frame from the comp matrix (broeg / broeg_zp)
    ens_used, n_comp = None, 0
    if matrix is not None and matrix["comp_flux"].shape[1]:
        n_comp = int(matrix["comp_flux"].shape[1])
        finite = np.isfinite(matrix["comp_flux"][int(matrix["ref_ap"])])
        per_col = finite.sum(axis=0)
        by_file = {f: k for k, f in enumerate(matrix["files"])}
        ens_used = [int(per_col[by_file[f]]) if f in by_file else -1
                    for f in files]

    # catalog positions -> per-frame in-FOV count (zeropoint / broeg_zp /
    # selfcal_zp)
    zp_method = any(m in method for m in ("zeropoint", "broeg_zp", "selfcal_zp"))
    cat_radec = None
    if zp_method and catalog is not None and len(catalog):
        cat_radec = (np.asarray(catalog["ra"], dtype=float),
                     np.asarray(catalog["dec"], dtype=float))

    fig = plt.figure(figsize=(16, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(5, 3, width_ratios=[1.55, 0.6, 1.05])
    ax_img = fig.add_subplot(gs[:, 0])
    ax_cut = fig.add_subplot(gs[0:2, 1])
    ax_diff = fig.add_subplot(gs[2:4, 1])
    ax_key = fig.add_subplot(gs[4, 1])
    ax_lc = fig.add_subplot(gs[0, 2])
    ax_ctrl = fig.add_subplot(gs[1, 2])
    ax_ens = fig.add_subplot(gs[2, 2])
    ax_zp = fig.add_subplot(gs[3, 2])
    ax_cond = fig.add_subplot(gs[4, 2])

    # static overlay key (bottom-middle cell)
    ax_key.set_axis_off()
    for dy, (marker, color, label) in enumerate((
            ("o", "cyan", "kept comparison stars"),
            ("s", "yellow", "control star"),
            ("o", colors.get(primary, "lime"), f"{primary} aperture"))):
        ax_key.plot(0.06, 0.85 - 0.3 * dy, marker, ms=7, mfc="none",
                    mec=color, mew=1.4, transform=ax_key.transAxes,
                    clip_on=False)
        ax_key.text(0.14, 0.85 - 0.3 * dy, label, fontsize=8,
                    va="center", transform=ax_key.transAxes)

    # static right-hand panels — the same table-driven panels as the
    # diagnostics figure, then one time cursor each
    t0 = float(np.floor(np.nanmin(lc_jd_all)))
    mag = np.asarray(lc["mag"], dtype=float)
    okm = np.isfinite(mag)
    ax_lc.plot(lc_jd_all[okm] - t0, mag[okm], ".", ms=5, color="C0")
    ax_lc.invert_yaxis()
    ax_lc.set_ylabel("mag")
    ax_lc.set_title(f"{primary} — {method}", fontsize=10)
    _control_panel(ax_ctrl, control, t0)
    if matrix is not None:
        _comps_panel(ax_ens, matrix, t0)
    else:
        ax_ens.text(0.5, 0.5, "no comp matrix", ha="center", va="center",
                    transform=ax_ens.transAxes, fontsize=9)
        ax_ens.set_axis_off()
    _zp_panel(ax_zp, lc, t0)
    _conditions_panel(ax_cond, frames, t0)
    cursors = [ax.axvline(jds[0] - t0, color="C3", lw=1)
               for ax in (ax_lc, ax_ctrl, ax_ens, ax_zp, ax_cond) if ax.axison]

    def draw(i):
        ax_img.clear()
        path = files[i]
        with fits.open(path, memmap=False) as hdul:
            data = np.asarray(hdul[0].data, dtype=float)
            wcs = WCS(sanitize_header(hdul[0].header))
        vmin, vmax = _ZSCALE.get_limits(data)
        ax_img.imshow(data, origin="lower", cmap="gray_r",
                      vmin=vmin, vmax=vmax)

        comp_xy = None
        if len(kept):
            cxs, cys = wcs.world_to_pixel_values(
                np.asarray(kept["ra"], dtype=float),
                np.asarray(kept["dec"], dtype=float))
            comp_xy = np.column_stack([np.atleast_1d(cxs), np.atleast_1d(cys)])
            for xx, yy in comp_xy:
                ax_img.add_patch(Circle((xx, yy), 6, fill=False,
                                        color="cyan", lw=0.8, alpha=0.8))
        ctrl_xy = []
        for slug, ctl in (control_meta or {}).items():
            cx, cy = wcs.world_to_pixel_values(ctl["ra"], ctl["dec"])
            ctrl_xy.append((float(cx), float(cy)))
            ax_img.plot(float(cx), float(cy), "s", ms=10, mfc="none",
                        mec="yellow", mew=1.2)

        rows = track[track["file"] == path]
        i_all = int(np.argmin(np.abs(lc_jd_all - jds[i])))
        r_primary = 6.0
        primary_row, primary_cap = None, False
        for row in rows:
            slug = str(row["target"])
            color = colors.get(slug, "lime")
            r = ap_px[i_all] if slug == primary and np.isfinite(ap_px[i_all]) \
                else 6.0
            is_cap = _is_capsule(path, slug, row, ap_kind)
            if slug == primary:
                r_primary, primary_row, primary_cap = r, row, is_cap
            x, y = _aperture_overlay(ax_img, row, r, color, is_cap)
            ax_img.annotate(slug, (x, y), xytext=(4, 4),
                            textcoords="offset points", color=color,
                            fontsize=7)

        # corner readout: the per-frame numbers behind this measurement
        fwhm_i = float(fwhm_f[i]) if fwhm_f is not None else 3.0
        ap_txt = f"ap {r_primary:.1f} px"
        if ap_arcsec is not None and np.isfinite(ap_arcsec[i_all]):
            ap_txt += f" ({ap_arcsec[i_all]:.1f}\")"
        info = [ap_txt + (f" | {int(n_det[i])} det" if n_det is not None
                          else "")]
        if ens_used is not None and ens_used[i] >= 0:
            info.append(f"ensemble {ens_used[i]}/{n_comp} comps")
        if cat_radec is not None:
            h, w = data.shape
            cx, cy = wcs.world_to_pixel_values(*cat_radec)
            n_fov = int(np.sum((cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)))
            kept_zp = f", {int(n_zp[i])} for ZP" if n_zp is not None else ""
            info.append(f"{catalog_name}: {n_fov} in FOV{kept_zp}")
        ax_img.text(0.01, 0.99, "\n".join(info), transform=ax_img.transAxes,
                    va="top", ha="left", fontsize=8, family="monospace",
                    bbox=dict(fc="white", alpha=0.75, ec="none"))

        ax_img.set_title(f"{path.split(chr(92))[-1].split('/')[-1]}   "
                         f"JD {jds[i]:.5f}", fontsize=9)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        # target cutouts: the frame, and the difference image when it exists
        color = colors.get(primary, "lime")
        annulus = None
        comp_vec = None
        if primary_row is not None and np.isfinite(r_primary):
            max_r = (max_r_map.get((path, primary), r_primary)
                     if max_r_map is not None else r_primary)
            if np.isfinite(max_r):
                annulus = _annulus_px(max_r, fwhm_i, annulus_out_fwhm,
                                      primary_cap)
            # a round target on a target-tracked night means the field trailed
            # the same way, so the comps were measured (and are drawn) as
            # capsules along the target's ephemeris trail
            if not primary_cap and float(primary_row["trail_px"]) \
                    > _COMP_TRAIL_MIN_FWHM * fwhm_i:
                comp_vec = (float(primary_row["x1"]) - float(primary_row["x0"]),
                            float(primary_row["y1"]) - float(primary_row["y0"]))
        _cutout_panel(ax_cut, data, primary_row, r_primary, fwhm_i, color,
                      f"target — r {r_primary:.1f} px", primary_cap,
                      comps_xy=comp_xy, ctrl_xy=ctrl_xy, annulus=annulus,
                      comp_vec=comp_vec)
        diff_data = None
        if file_sub is not None:
            s = str(file_sub[i])
            if s and s != "--":
                with fits.open(s, memmap=False) as hdul:
                    diff_data = np.asarray(hdul[0].data, dtype=float)
        # comps are subtracted away on the difference image — annulus only
        _cutout_panel(ax_diff, diff_data, primary_row, r_primary, fwhm_i,
                      color, "difference", primary_cap, diff=True,
                      annulus=annulus)

        for cur in cursors:
            cur.set_xdata([jds[i] - t0])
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
