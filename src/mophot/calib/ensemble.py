"""Comparison-ensemble building blocks (DESIGN.md §4.4, Approach A).

Pure functions on the persisted per-frame detection lists: master-list
selection on a reference frame (blend culling, near-target exclusion is the
caller's mask), sky-position matching of every frame's detections to the
master, and the dense ``(aperture, star, time)`` matrix assembly. The
Broeg weighting itself lives in the solver (``solvers/broeg.py``).

No file access, no imports from ``steps``/``store``/``cli``.
"""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord


def cull_blends(xy, peak, keep, min_separation_px):
    """Refine ``keep`` in place: of any pair closer than ``min_separation_px``
    keep only the brighter star (aperture photometry of a blend measures the
    pair, not the star). Returns the mask."""
    xy = np.asarray(xy, dtype=float)
    peak = np.asarray(peak, dtype=float)
    for a in np.argsort(peak)[::-1]:
        if not keep[a]:
            continue
        d = np.hypot(xy[:, 0] - xy[a, 0], xy[:, 1] - xy[a, 1])
        keep[keep & (d < min_separation_px) & (peak < peak[a])] = False
    return keep


def match_frames_to_master(master_radec, per_frame_radec, tol_arcsec):
    """Match every frame's detections to the master list by sky position.

    Parameters
    ----------
    master_radec : np.ndarray
        ``(n_master, 2)`` RA/Dec (deg) of the master stars.
    per_frame_radec : list of np.ndarray
        Per frame ``(n_det, 2)`` RA/Dec of the detections.
    tol_arcsec : float
        Match tolerance.

    Returns
    -------
    list of np.ndarray
        Per frame: ``(n_master,)`` index into that frame's detections, -1
        where unmatched.
    """
    master = SkyCoord(master_radec[:, 0] * u.deg, master_radec[:, 1] * u.deg)
    matches = []
    for radec in per_frame_radec:
        out = np.full(len(master_radec), -1, dtype=int)
        if len(radec):
            cand = SkyCoord(radec[:, 0] * u.deg, radec[:, 1] * u.deg)
            idx, sep, _ = master.match_to_catalog_sky(cand)
            ok = sep.arcsec < tol_arcsec
            out[ok] = idx[ok]
        matches.append(out)
    return matches


def assemble_matrix(per_frame_flux, per_frame_sky, matches, n_ap):
    """Dense flux cube from the per-frame matches.

    Returns ``(matrix, sky)`` — ``(n_ap, n_master, n_time)`` fluxes and
    ``(n_master, n_time)`` per-star backgrounds, NaN where unmatched.
    """
    n_master = len(matches[0]) if matches else 0
    n_time = len(matches)
    matrix = np.full((n_ap, n_master, n_time), np.nan)
    sky = np.full((n_master, n_time), np.nan)
    for i, (flux, sk, idx) in enumerate(zip(per_frame_flux, per_frame_sky, matches)):
        ok = idx >= 0
        if ok.any():
            matrix[:, ok, i] = flux[idx[ok]].T
            sky[ok, i] = sk[idx[ok]]
    return matrix, sky


def dense_mask(matrix, ref_ap):
    """Stars measured (finite, positive) in every frame at ``ref_ap``."""
    return np.all(np.isfinite(matrix[ref_ap]) & (matrix[ref_ap] > 0), axis=1)
