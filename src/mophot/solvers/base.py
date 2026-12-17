"""The narrow solver protocol.

A solver is one function ``solve(bundle) -> Curve``: the ``Bundle`` carries
everything the persisted tables said (target ladder, comp matrix, per-frame
zero points, instrument constants), the ``Curve`` is the assembled
magnitude series plus its error split and the control-star QC. The four
user-facing methods are thin combinations of two orthogonal choices —
comparison model x absolute anchor — not four pipelines.

Pure library: no file access, no imports from ``steps``/``store``/``cli``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.stats import biweight_scale

from ..noise import NoiseParams, local_scatter

# how a solver ranks the apertures it may report (lightcurve.aperture_scatter)
APERTURE_SCATTER = ("local", "p2p")
# "local" hands over to "p2p" when even the best aperture's local scatter is
# this many times its point-to-point scatter: the curve varies faster than the
# window. On the 19 2P/Encke TRAPPIST nights of 2026 the ratio is 0.74-1.27;
# with a 0.5 h rotation of 0.2 mag added, 1.59-2.27.
LOCAL_LEAK_RATIO = 1.5


@dataclass
class Bundle:
    """Everything a solver may consume, straight from the step products."""

    jd: np.ndarray                # (n_time,)
    fwhm: np.ndarray
    airmass: np.ndarray
    exptime: np.ndarray
    radii_px: np.ndarray          # (n_ap, n_time)
    ref_ap: int
    comp_flux: np.ndarray         # (n_ap, n_comp, n_time); empty when drifting
    comp_sky: np.ndarray          # (n_comp, n_time)
    tgt_flux: np.ndarray          # (n_ap, n_time)
    tgt_err: np.ndarray           # (n_ap, n_time) CCD flux error (step 3)
    tgt_sky: np.ndarray           # (n_time,)
    valid: np.ndarray             # (n_time,) bool
    contaminated: np.ndarray      # (n_time,) bool
    zp: np.ndarray                # (n_ap, n_time) additive per-frame terms
    zp_err: np.ndarray            # (n_ap, n_time)
    color_coeff: np.ndarray       # (n_ap,) zero-point colour coefficient
    target_color: float           # assumed target colour (NaN -> none)
    scint: np.ndarray             # (n_time,) fractional scintillation rms
    params: NoiseParams
    min_aperture_px: float = 0.0
    forced_ap: int | None = None  # comet mode: pin this rung, no scatter search
    # how the reported aperture is ranked otherwise (rank_apertures)
    aperture_scatter: str = "local"
    aperture_window_min: float = 45.0
    # selfcal_zp: the catalog level of each frame's piece of the network and
    # its error, (n_time,), and the per-frame catalog zero points it is
    # checked against, (n_ap, n_time) and their calibrator counts (n_time,)
    zp_anchor: np.ndarray | None = None
    zp_anchor_err: np.ndarray | None = None
    zp_catalog: np.ndarray | None = None
    zp_catalog_err: np.ndarray | None = None
    n_catalog: np.ndarray | None = None
    # {matrix_col, m_inst (reference aperture), m_inst_ap (n_ap, n_time),
    #  catalog_mag, kind, ...}
    control: dict | None = None


@dataclass
class Curve:
    """A solved lightcurve: what the step turns into lightcurves/<slug>.ecsv."""

    mag: np.ndarray
    err_pho: np.ndarray
    err_abs: np.ndarray           # NaN for relative methods
    flux_rel: np.ndarray
    best_ap: int
    method: str
    calibrated: bool
    zp_used: np.ndarray           # (n_time,) the per-frame term applied
    zp_err_used: np.ndarray
    rescalable: bool = True       # empirical rescale applies (relative part)
    control: dict | None = None   # {mag, ref, kind, rms, rms_robust, residual_median, ...}
    extras: dict = field(default_factory=dict)


def min_aperture_mask(radii_px, min_aperture_px):
    """Apertures whose median pixel radius meets the floor: guards
    the scatter selection against a sub-pixel aperture on a faint target.
    All-True when unset or when it would reject everything."""
    med = np.nanmedian(radii_px, axis=1)
    if not min_aperture_px or min_aperture_px <= 0:
        return np.ones(med.shape, dtype=bool)
    mask = med >= min_aperture_px
    return mask if mask.any() else np.ones(med.shape, dtype=bool)


def aperture_mask(radii_px, min_aperture_px, forced_ap=None):
    """Which apertures a solver may choose among. One-hot at ``forced_ap``
    (comet mode — the reported aperture is pinned, so every solver's
    selection, scatter-min or ``ref_ap``, resolves to that single rung);
    otherwise every rung meeting the ``min_aperture_px`` floor."""
    if forced_ap is not None:
        n_ap = np.asarray(radii_px).shape[0]
        mask = np.zeros(n_ap, dtype=bool)
        mask[int(forced_ap)] = True
        return mask
    return min_aperture_mask(radii_px, min_aperture_px)


def rank_apertures(cal_mag, ok, ap_ok, jd=None, criterion="p2p",
                   window_min=45.0):
    """``(aperture, criterion used)``: the aperture with the lowest scatter of
    the clean curve, and which criterion decided ("local" or "p2p").

    ``criterion`` "p2p": the standard deviation of consecutive differences.
    It sees only the noise from one frame to the next, and a single bad
    frame or a jump across a gap in the night weighs in squared.

    "local": the robust scatter about a local quadratic trend over
    ``window_min`` minutes (``noise.local_scatter``, needs ``jd``). It also
    sees the noise slower than the cadence, which is what a period fit
    feels: seeing-driven aperture losses, stars drifting through the
    aperture. "p2p" decides instead when no aperture has enough points for
    the window, or when even the best aperture's local scatter exceeds
    ``LOCAL_LEAK_RATIO`` times its robust point-to-point scatter: the curve
    then varies faster than the window can follow (a fast rotator), and the
    residuals are the target's own signal, the same in every aperture."""
    if criterion not in APERTURE_SCATTER:
        raise ValueError(f"aperture criterion must be one of "
                         f"{APERTURE_SCATTER}, not {criterion!r}")
    n_ap = cal_mag.shape[0]
    if criterion == "local":
        if jd is None:
            raise ValueError("the local aperture criterion needs the times")
        jd = np.asarray(jd, dtype=float)
        score = np.full(n_ap, np.inf)
        p2p = np.full(n_ap, np.inf)
        for ap in range(n_ap):
            sel = ok & np.isfinite(cal_mag[ap])
            if ap_ok[ap] and int(sel.sum()) > 3:
                s = local_scatter(jd[sel], cal_mag[ap][sel],
                                  window_min / 1440.0)
                if np.isfinite(s):
                    score[ap] = s
                    p2p[ap] = biweight_scale(np.diff(cal_mag[ap][sel])) \
                        / np.sqrt(2)
        if (np.isfinite(score).any()
                and score.min() <= LOCAL_LEAK_RATIO * p2p.min()):
            return int(np.argmin(score)), "local"
    scatter = np.full(n_ap, np.inf)
    for ap in range(n_ap):
        sel = ok & np.isfinite(cal_mag[ap])
        if ap_ok[ap] and int(sel.sum()) > 3:
            scatter[ap] = np.nanstd(np.diff(cal_mag[ap][sel])) / np.sqrt(2)
    if not np.isfinite(scatter).any():
        return (int(np.where(ap_ok)[0][0]) if ap_ok.any() else 0), "p2p"
    return int(np.argmin(scatter)), "p2p"


def choose_aperture(bundle, cal_mag, ok, ap_ok):
    """:func:`rank_apertures` with the bundle's criterion and window:
    ``(aperture, criterion used)``."""
    return rank_apertures(cal_mag, ok, ap_ok, bundle.jd,
                          bundle.aperture_scatter, bundle.aperture_window_min)


def instrumental_target(bundle):
    """(m_inst, m_err_mag) of the target, (n_ap, n_time): the step-3 CCD flux
    errors turned into magnitudes with the scintillation floor added."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m = -2.5 * np.log10(bundle.tgt_flux)
        m[~np.isfinite(m)] = np.nan
        rel = np.abs(bundle.tgt_err / bundle.tgt_flux)
    err = 1.0857 * np.sqrt(rel ** 2 + bundle.scint[None, :] ** 2)
    return m, err


def control_on_zp(bundle, ap):
    """The control star measured in aperture `ap` plus that aperture's
    per-frame zero point, (n_time,); None without a control series.

    Zero points are per aperture (catalog minus the comps' instrumental
    magnitude in that aperture), so a star must get the zero point of the
    aperture it was measured in: mixing two is off by the aperture correction
    between them, which varies with the seeing (2P TRAPPIST 2026: up to
    -0.56 mag between a 3-6 px target aperture and the reference one).
    Calibrate products written before the per-aperture series ``m_inst_ap``
    carry only ``m_inst`` (reference aperture), which gets the reference
    aperture's zero point."""
    control = bundle.control
    if not control:
        return None
    ladder = control.get("m_inst_ap")
    if ladder is not None:
        ladder = np.asarray(ladder, dtype=float)
        if ladder.ndim == 2 and 0 <= ap < ladder.shape[0]:
            return ladder[ap] + bundle.zp[ap]
    if "m_inst" not in control:
        return None
    return np.asarray(control["m_inst"], dtype=float) + bundle.zp[bundle.ref_ap]


def make_control(mag_series, valid, info, min_used=3):
    """Control-star QC record from its reduced magnitude series.

    With a catalog magnitude the residual reports accuracy; otherwise the
    star's own median is the reference and the rms reports repeatability.
    ``rms`` is the plain std, which a single bad frame can set (1998 WT24,
    TRAPPIST-North 2026-12-15: one frame 1.8 mag off made it 325 mmag);
    ``rms_robust`` is the biweight scale, which it does not (19 mmag)."""
    if info is None:
        return None
    mag_series = np.asarray(mag_series, dtype=float)
    sel = np.asarray(valid, bool) & np.isfinite(mag_series)
    if int(sel.sum()) < min_used:
        return None
    m = mag_series[sel]
    ref = info.get("catalog_mag", float("nan"))
    kind = info.get("kind", "relative")
    if not np.isfinite(ref):
        ref, kind = float(np.median(m)), "relative"
    return {
        "mag": mag_series, "used": sel, "ref": float(ref), "kind": kind,
        "residual_median": float(np.median(m - ref)), "rms": float(np.std(m)),
        "rms_robust": float(biweight_scale(m)), "n_used": int(sel.sum()),
        "ra": info.get("ra", float("nan")), "dec": info.get("dec", float("nan")),
    }
