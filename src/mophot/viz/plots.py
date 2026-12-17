"""Per-target diagnostics figure, rendered from tables only.

Six panels: the lightcurve (with the binned overlay), the raw comparison
ensemble, the per-frame zero point (or the single-ZP anchor), the
control-star QC curve, FWHM + airmass, and sky background — everything read
from the persisted step products, no recomputation. Bonus targets
(skybot/vsx) get the lightcurve panel only.

Reads only the persisted tables (never pixels); matplotlib in Agg mode so
the report step works headless.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _lc_panel(ax, lc, binned, t0):
    t = np.asarray(lc["epoch_jd"], dtype=float) - t0
    mag = np.asarray(lc["mag"], dtype=float)
    err = np.asarray(lc["err_pho"], dtype=float)
    flagged = np.asarray(lc["flag_bits"], dtype=int) != 0
    good = np.isfinite(mag)
    ax.errorbar(t[good & ~flagged], mag[good & ~flagged],
                yerr=err[good & ~flagged], fmt=".", ms=5, color="C0",
                ecolor="0.7", elinewidth=1, label="points")
    if (good & flagged).any():
        ax.plot(t[good & flagged], mag[good & flagged], "x", ms=5, color="C3",
                label="flagged")
    if binned is not None and binned[0].size:
        ax.errorbar(binned[0] - t0, binned[1], yerr=binned[2], fmt="o", ms=4,
                    color="C1", zorder=5, label="binned")
    ax.invert_yaxis()
    ax.set_xlabel(f"JD - {t0:.0f}")
    ax.set_ylabel("mag" if lc.meta.get("calibrated") else "relative mag")
    scatter = lc.meta.get("scatter_mmag")
    robust = lc.meta.get("scatter_robust_mmag")
    ax.set_title(f"{lc.meta.get('slug')} — {lc.meta.get('method')}"
                 + (f", scatter {scatter} mmag" if scatter else "")
                 + (f" (robust {robust})" if scatter and robust else ""),
                 fontsize=10)
    ax.legend(loc="best", fontsize=7)


def _comps_panel(ax, matrix_npz, t0, max_comps=20):
    comp_flux = matrix_npz["comp_flux"]
    if comp_flux.shape[1] == 0:
        ax.text(0.5, 0.5, "no dense ensemble\n(drifting field)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_axis_off()
        return
    ref_ap = int(matrix_npz["ref_ap"])
    t = matrix_npz["jd"] - t0
    with np.errstate(divide="ignore", invalid="ignore"):
        m = -2.5 * np.log10(comp_flux[ref_ap])
    m = m - np.nanmedian(m, axis=1, keepdims=True)
    for k in range(min(m.shape[0], max_comps)):
        ax.plot(t, m[k], "-", lw=0.6, color="0.6", alpha=0.7)
    ax.plot(t, np.nanmedian(m, axis=0), "-", lw=1.5, color="C0",
            label="median (transparency)")
    ax.invert_yaxis()
    ax.set_xlabel(f"JD - {t0:.0f}")
    ax.set_ylabel("comp inst. mag - median")
    ax.set_title(f"raw ensemble ({m.shape[0]} comps)", fontsize=10)
    ax.legend(loc="best", fontsize=7)


def _zp_panel(ax, lc, t0):
    t = np.asarray(lc["epoch_jd"], dtype=float) - t0
    zp = np.asarray(lc["zp"], dtype=float)
    zp_err = np.asarray(lc["zp_err"], dtype=float)
    if not np.isfinite(zp).any():
        ax.text(0.5, 0.5, "relative method\n(no zero point)",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_axis_off()
        return
    if "zp_catalog" in lc.colnames:
        # selfcal_zp: the frame-by-frame catalog zero point it is checked
        # against, and the frames where the two disagree
        zp_cat = np.asarray(lc["zp_catalog"], dtype=float)
        ax.plot(t, zp_cat, "o", ms=3, color="0.55", label="catalog, per frame")
        off = (np.asarray(lc["flag_bits"], dtype=int) & 512) > 0
        if off.any():
            ax.plot(t[off], zp_cat[off], "x", ms=6, color="C3",
                    label=f"disagree ({int(off.sum())})")
    anchored = "zp_catalog" in lc.colnames
    level = (f" (level {lc.meta['zp_single']:.3f} +- {lc.meta['zp_single_err']:.3f})"
             if anchored and "zp_single" in lc.meta else "")
    ax.plot(t, zp, ".-", ms=4, color="C2",
            label=f"self-calibrated{level}" if anchored else None)
    if np.isfinite(zp_err).any():
        ax.fill_between(t, zp - zp_err, zp + zp_err, color="C2", alpha=0.2)
    if anchored:
        # the level is the reference aperture's; this series includes the
        # reported aperture's correction, so a line at the level would not
        # sit on it
        ax.legend(loc="best", fontsize=7)
    elif "zp_single" in lc.meta:
        ax.axhline(lc.meta["zp_single"], color="C3", lw=1, ls="--",
                   label=f"single anchor {lc.meta['zp_single']:.3f}")
        ax.legend(loc="best", fontsize=7)
    ax.set_xlabel(f"JD - {t0:.0f}")
    ax.set_ylabel("zero point (mag)")
    ax.set_title("per-frame zero point", fontsize=10)


def _control_panel(ax, control, t0):
    if control is None or len(control) == 0:
        ax.text(0.5, 0.5, "no control star", ha="center", va="center",
                transform=ax.transAxes, fontsize=9)
        ax.set_axis_off()
        return
    t = np.asarray(control["epoch_jd"], dtype=float) - t0
    m = np.asarray(control["mag"], dtype=float)
    ax.plot(t, m, ".", ms=5, color="C4")
    ref = control.meta.get("reference_mag")
    if ref is not None and np.isfinite(ref):
        ax.axhline(ref, color="0.4", lw=1, ls=":")
    ax.invert_yaxis()
    ax.set_xlabel(f"JD - {t0:.0f}")
    ax.set_ylabel("control mag")
    robust = control.meta.get("rms_robust")       # absent before it existed
    ax.set_title(
        f"control star ({control.meta.get('kind', '?')}): "
        f"rms {control.meta.get('rms', float('nan')) * 1000:.1f} mmag"
        + (f" (robust {robust * 1000:.1f})" if robust is not None else "")
        + f", residual {control.meta.get('residual_median', float('nan')) * 1000:.1f}",
        fontsize=10)


def _conditions_panel(ax, frames, t0):
    good = ~np.asarray(frames["rejected"])
    t = np.asarray(frames["jd_mid"], dtype=float)[good] - t0
    fwhm = np.asarray(frames["fwhm_px"], dtype=float)[good]
    airmass = np.asarray(frames["airmass"], dtype=float)[good]
    ax.plot(t, fwhm, ".-", ms=4, color="C0", label="FWHM (px)")
    ax.set_xlabel(f"JD - {t0:.0f}")
    ax.set_ylabel("FWHM (px)", color="C0")
    ax2 = ax.twinx()
    ax2.plot(t, airmass, ".-", ms=4, color="C3", label="airmass")
    ax2.set_ylabel("airmass", color="C3")
    ax3 = ax.twinx()
    ax3.plot(t, np.asarray(frames["bkg_median"], dtype=float)[good],
            ".-", ms=4, color="C5")
    ax3.set_ylabel("sky (ADU/px)", color="C5")
    ax3.spines['right'].set_position(('axes', 1.11))
    ax.set_title("conditions", fontsize=10)


def _background_panel(ax, frames, t0):
    good = ~np.asarray(frames["rejected"])
    t = np.asarray(frames["jd_mid"], dtype=float)[good] - t0
    ax.plot(t, np.asarray(frames["bkg_median"], dtype=float)[good],
            ".-", ms=4, color="C5")
    ax.set_xlabel(f"JD - {t0:.0f}")
    ax.set_ylabel("sky (ADU/px)")
    ax.set_title("background", fontsize=10)


def diagnostics_figure(lc, frames, matrix_npz, control, binned,
                       full=True):
    """The multi-panel figure; ``full=False`` (bonus targets) renders
    the lightcurve panel only. Returns the matplotlib Figure."""
    t0 = float(np.floor(np.nanmin(np.asarray(lc["epoch_jd"], dtype=float))))
    if not full:
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        _lc_panel(ax, lc, binned, t0)
        return fig
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    _lc_panel(axes[0, 0], lc, binned, t0)
    _control_panel(axes[0, 1], control, t0)
    _comps_panel(axes[1, 0], matrix_npz, t0)
    _zp_panel(axes[1, 1], lc, t0)
    _conditions_panel(axes[2, 0], frames, t0)
    _background_panel(axes[2, 1], frames, t0)
    fig.suptitle(f"{lc.meta.get('target', lc.meta.get('slug'))} — "
                 f"{lc.meta.get('observatory', '')} — {lc.meta.get('method')}",
                 fontsize=12)
    return fig
