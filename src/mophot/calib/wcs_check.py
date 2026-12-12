"""WCS sanity checks for calibrate: coherent sky offsets between the frames,
and between the frames and the reference catalog.

Calibrate matches stars by RA/Dec within ``MATCH_PX``, so a frame whose WCS
is off by more than that (a CRPIX not shifted when the frame was trimmed, a
bad plate solution) loses its comparison stars and catalog magnitudes, and
the target aperture, placed through the same WCS, misses the target. A
meridian flip turns one pixel error into opposite sky offsets before and
after it, so the frames also disagree with each other. Calibrate then failed
with a generic "too few catalog matches?".

These checks measure the offset itself: every pair of stars (the brightest
detections of a frame, and the brightest catalog stars or detections of the
reference frame) within a search radius votes for its position difference,
and a real offset shows up as a peak far above chance. The offset is also
given in the frame's pixels, which is the CRPIX error that would produce it.

Pure library: numpy/scipy only, no file access.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

BRIGHTEST = 300       # stars per list that vote (chance peaks stay ~6 at 300)
MIN_MATCHES = 8       # an offset needs at least this many stars behind it


@dataclass(frozen=True)
class Offset:
    """Coherent offset of a frame's stars to another list's.

    ``d_arcsec`` is other - frame along (RA cos Dec, Dec); ``d_px`` the same
    in the frame's pixels, i.e. the CRPIX error that would produce it (the
    WCS puts the other list's stars that far from the detected ones)."""

    d_arcsec: np.ndarray
    d_px: np.ndarray
    n_shift: int          # stars matched within tol once the offset is removed
    n_zero: int           # stars matched within tol as is
    min_matches: int      # what chance alone could reach, floored at MIN_MATCHES

    @property
    def sep_arcsec(self) -> float:
        return float(np.hypot(*self.d_arcsec))

    def significant(self, tol_arcsec: float) -> bool:
        """Larger than half the match tolerance, backed by well over chance,
        and recovering at least twice the stars matched as is."""
        return (self.sep_arcsec > 0.5 * tol_arcsec
                and self.n_shift >= max(self.min_matches, 2 * self.n_zero))


def tangent(radec, center):
    """(n, 2) RA/Dec (deg) -> arcsec offsets from ``center`` along (RA cos Dec,
    Dec). Differences of the same star in two lists survive the flat-sky
    approximation across a CCD field."""
    radec = np.asarray(radec, dtype=float).reshape(-1, 2)
    dra = (radec[:, 0] - center[0] + 180.0) % 360.0 - 180.0   # RA wraps at 0
    return np.column_stack([
        dra * np.cos(np.radians(center[1])) * 3600.0,
        (radec[:, 1] - center[1]) * 3600.0])


def _pixel_jacobian(xy, t):
    """2x2 d(pixel)/d(arcsec) of a frame, fitted on its detections."""
    if len(t) < 3:
        return None
    a = np.column_stack([t, np.ones(len(t))])
    coef, *_ = np.linalg.lstsq(a, np.asarray(xy, dtype=float), rcond=None)
    return coef[:2].T


def measure_offset(t_frame, t_other, tol_arcsec, search_arcsec):
    """Vote for the offset ``t_other - t_frame`` (both tangent-plane arcsec,
    brightest first). Returns ``(d, n_shift, n_zero, min_matches)`` or None
    when no pair lies within ``search_arcsec``."""
    a = np.asarray(t_frame, dtype=float)[:BRIGHTEST]
    b = np.asarray(t_other, dtype=float)[:BRIGHTEST]
    if len(a) < MIN_MATCHES or len(b) < MIN_MATCHES:
        return None
    tree = cKDTree(b)
    near = tree.query_ball_point(a, search_arcsec)
    n_per = np.fromiter((len(js) for js in near), dtype=int, count=len(a))
    if not n_per.sum():
        return None
    ia = np.repeat(np.arange(len(a)), n_per)
    ib = np.concatenate([np.asarray(js, dtype=int) for js in near])
    d = b[ib] - a[ia]
    n_bin = int(np.ceil(search_arcsec / tol_arcsec))
    edges = np.linspace(-n_bin * tol_arcsec, n_bin * tol_arcsec, 2 * n_bin + 1)
    hist, ex, ey = np.histogram2d(d[:, 0], d[:, 1], bins=[edges, edges])
    i, j = np.unravel_index(np.argmax(hist), hist.shape)
    peak = np.array([0.5 * (ex[i] + ex[i + 1]), 0.5 * (ey[j] + ey[j + 1])])
    for _ in range(2):                     # recentre on the pairs near the peak
        sel = np.hypot(*(d - peak).T) < tol_arcsec
        if sel.any():
            peak = np.median(d[sel], axis=0)
    n_zero = int((tree.query(a, distance_upper_bound=tol_arcsec)[0]
                  < tol_arcsec).sum())
    n_shift = int((tree.query(a + peak, distance_upper_bound=tol_arcsec)[0]
                   < tol_arcsec).sum())
    # pairs a chance alignment collects inside one tolerance disk
    lam = len(d) * (tol_arcsec / search_arcsec) ** 2
    min_matches = max(MIN_MATCHES, int(np.ceil(lam + 5.0 * np.sqrt(lam) + 3.0)))
    return peak, n_shift, n_zero, min_matches


def brightest_first(radec, flux, ref_ap=0):
    """Finite positions ordered by decreasing flux (in aperture ``ref_ap``)."""
    radec = np.asarray(radec, dtype=float).reshape(-1, 2)
    flux = np.asarray(flux, dtype=float)
    flux = flux[:, ref_ap] if flux.ndim == 2 else flux
    ok = np.all(np.isfinite(radec), axis=1)
    order = np.argsort(-np.nan_to_num(flux[ok], nan=-np.inf), kind="stable")
    return radec[ok][order]


def frame_offsets(per_frame, other_radec, tol_arcsec, search_arcsec, ref_ap=0,
                  skip=None):
    """Each frame's offset to a fixed star list (the catalog, or the reference
    frame's detections), as a list of :class:`Offset` or None.

    ``per_frame`` holds the persisted detections (``radec``, ``xy``,
    ``flux``); ``other_radec`` is ordered brightest first and cut to each
    frame's footprint before its brightest stars vote. ``skip`` is a frame
    index to leave out (the reference frame against itself). Each frame is
    projected about its own centre, so a drifting night works too."""
    other_radec = np.asarray(other_radec, dtype=float).reshape(-1, 2)
    out = []
    for i, det in enumerate(per_frame):
        radec = np.asarray(det["radec"], dtype=float).reshape(-1, 2)
        ok = np.all(np.isfinite(radec), axis=1)
        if i == skip or ok.sum() < MIN_MATCHES:
            out.append(None)
            continue
        center = np.median(radec[ok], axis=0)
        t = tangent(radec[ok], center)
        t_bright = tangent(brightest_first(radec[ok],
                                           np.asarray(det["flux"])[ok], ref_ap),
                           center)
        t_other_all = tangent(other_radec, center)
        lo, hi = t.min(axis=0), t.max(axis=0)
        inside = np.all((t_other_all > lo) & (t_other_all < hi), axis=1)
        res = measure_offset(t_bright, t_other_all[inside], tol_arcsec,
                             search_arcsec)
        jac = _pixel_jacobian(np.asarray(det["xy"], dtype=float)[ok], t)
        if res is None or jac is None:
            out.append(None)
            continue
        d, n_shift, n_zero, min_matches = res
        out.append(Offset(d_arcsec=d, d_px=jac @ d, n_shift=n_shift,
                          n_zero=n_zero, min_matches=min_matches))
    return out


def median_offset(offsets):
    """Median sky offset (arcsec) and pixel offset over the measured frames,
    or None when no frame could be measured."""
    got = [o for o in offsets if o is not None]
    if not got:
        return None
    return (float(np.median([o.sep_arcsec for o in got])),
            np.round(np.median([o.d_px for o in got], axis=0), 1) + 0.0,
            len(got))


def _ut(jd):
    from astropy.time import Time
    return Time(float(jd), format="jd").isot[11:16]


def summarize(offsets, tol_arcsec, jd):
    """The significant offsets, in words. Returns None when no frame is
    significantly off, else a dict:

    * ``where`` — ``"in 52/108 frames (03:12-08:29 UT)"``;
    * ``by`` — ``"by 18.9-19.0\", as if CRPIX were off by (+16.1, +23.9) px"``
      (a pixel range instead when the bad frames disagree in pixels too);
    * ``gain`` — ``"removing it matches 276 stars per frame instead of 0
      (median)"``;
    * ``crpix`` — the median pixel offset when every bad frame has the same
      one (within 2 px), else None;
    * ``turn_ut`` — the UT where the offset turns around on the sky, else
      None.
    """
    bad = [i for i, o in enumerate(offsets)
           if o is not None and o.significant(tol_arcsec)]
    if not bad:
        return None
    n_meas = sum(o is not None for o in offsets)
    sep = [offsets[i].sep_arcsec for i in bad]
    d_px = np.array([offsets[i].d_px for i in bad])
    px = np.round(np.median(d_px, axis=0), 1) + 0.0     # no "-0.0"
    same = float(np.max(np.hypot(*(d_px - px).T))) < 2.0
    norm = np.hypot(*d_px.T)
    px_txt = (f"as if CRPIX were off by ({px[0]:+.1f}, {px[1]:+.1f}) px" if same
              else f"{norm.min():.0f}-{norm.max():.0f} px")
    sep_txt = (f"{min(sep):.1f}\"" if max(sep) - min(sep) < 0.05
               else f"{min(sep):.1f}-{max(sep):.1f}\"")
    first = offsets[bad[0]].d_arcsec
    turn = next((i for i in bad if np.dot(offsets[i].d_arcsec, first)
                 < -0.5 * np.dot(first, first)), None)
    return {
        "where": (f"in {len(bad)}/{n_meas} frames "
                  f"({_ut(jd[bad[0]])}-{_ut(jd[bad[-1]])} UT)"),
        "by": f"by {sep_txt}, {px_txt}",
        "gain": (f"removing it matches "
                 f"{int(np.median([offsets[i].n_shift for i in bad]))} stars "
                 f"per frame instead of "
                 f"{int(np.median([offsets[i].n_zero for i in bad]))} (median)"),
        "crpix": px if same else None,
        "turn_ut": _ut(jd[turn]) if turn is not None else None,
    }
