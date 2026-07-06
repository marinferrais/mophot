"""Chained self-calibration / ubercal (DESIGN.md §4.4, method ``selfcal``).

Port of the ``SelfCalSolver`` core of ``phot_diff.diffphot``: solve
``m_inst(star, frame) = M_star + ZP_frame`` as one weighted linear
least-squares over all valid (star, frame) measurements (missing entries
allowed), with iterative outlier rejection (a bad detection — the target
crossing a star, a cosmic ray, a blend — would otherwise bias that frame's
zero point) and the global offset fixed by ``mean(ZP_frame) = 0``.

For a drifting non-sidereal field a fixed star list would vanish, so the
per-frame detections are first *chained* into a global star network by sky
position — smooth drift keeps consecutive frames overlapping, which keeps
the star-frame graph connected across the night.

Pure library: numpy/scipy/astropy only, no file access.
"""

from __future__ import annotations

import numpy as np


def chain_detections(det_ra, det_dec, tol_arcsec):
    """Chain per-frame detections into global stars by sky position.

    A physical star keeps the same RA/Dec across frames (the field drifts in
    *pixels*, not on the sky). Greedy + time-ordered: match each frame's
    detections to the running global list within ``tol_arcsec`` (first-seen
    position as the anchor), otherwise add a new global star. A moving
    target sits at a different RA/Dec each frame, so it scatters into
    singletons that the ``min_chain_frames`` cut later removes.

    Returns ``(assign, n_glob, counts)`` — per-frame global ids, the number
    of global stars, and per-star frame counts.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    n = len(det_ra)
    assign = [None] * n
    gra, gdec = [], []                        # first-seen global positions
    for i in range(n):
        ra_i = np.asarray(det_ra[i], dtype=float)
        dec_i = np.asarray(det_dec[i], dtype=float)
        if ra_i.size == 0:
            assign[i] = np.empty(0, dtype=int)
            continue
        ids = np.full(ra_i.size, -1, dtype=int)
        if gra:
            gc = SkyCoord(np.asarray(gra) * u.deg, np.asarray(gdec) * u.deg)
            di = SkyCoord(ra_i * u.deg, dec_i * u.deg)
            idx, sep, _ = di.match_to_catalog_sky(gc)
            matched = sep.arcsec < tol_arcsec
            ids[matched] = idx[matched]
            todo = np.where(~matched)[0]
        else:
            todo = np.arange(ra_i.size)
        for j in todo:
            ids[j] = len(gra)
            gra.append(ra_i[j])
            gdec.append(dec_i[j])
        assign[i] = ids
    n_glob = len(gra)
    flat = np.concatenate([a for a in assign if a.size]) if n_glob else np.empty(0, int)
    counts = np.bincount(flat, minlength=n_glob)
    return assign, n_glob, counts, np.column_stack([gra, gdec]) if n_glob else np.empty((0, 2))


def ubercal_solve(f_rows, s_rows, m_vals, w_vals, n_star, n_time,
                  kappa=4.0, max_iter=5):
    """Weighted sparse least-squares for ``M_star + ZP_frame`` with iterative
    residual clipping.

    Parameters
    ----------
    f_rows, s_rows : np.ndarray
        Frame / star index per observation.
    m_vals, w_vals : np.ndarray
        Instrumental magnitude and weight (1/sigma) per observation.
    n_star, n_time : int
    kappa : float
        Residual sigma-clip threshold (NMAD-based).

    Returns
    -------
    tuple
        ``(M_star, zp_frame, keep_obs)`` — star magnitudes, per-frame zero
        points (NaN on frames left unconstrained, global mean fixed to 0)
        and the surviving-observation mask.
    """
    from scipy.sparse import coo_matrix, hstack
    from scipy.sparse.linalg import lsqr

    # robust initialisation: per-star medians, then per-frame median
    # residuals — so a gross outlier is clipped *before* it can drag its
    # frame's first least-squares zero point (which would otherwise clip
    # every observation of that frame along with it)
    M0 = np.zeros(n_star)
    for s in np.unique(s_rows):
        M0[s] = np.median(m_vals[s_rows == s])
    r1 = m_vals - M0[s_rows]
    ZP0 = np.zeros(n_time)
    for t in np.unique(f_rows):
        ZP0[t] = np.median(r1[f_rows == t])
    resid0 = r1 - ZP0[f_rows]
    med0 = np.median(resid0)
    sig0 = 1.4826 * np.median(np.abs(resid0 - med0))
    keep_obs = (np.abs(resid0 - med0) < kappa * sig0 if sig0 > 0
                else np.ones(f_rows.size, dtype=bool))
    M = np.zeros(n_star)
    ZP = np.zeros(n_time)
    for _ in range(max_iter):
        fr, sr, mv, wv = (f_rows[keep_obs], s_rows[keep_obs],
                          m_vals[keep_obs], w_vals[keep_obs])
        rows = np.arange(fr.size)
        A_star = coo_matrix((wv, (rows, sr)), shape=(fr.size, n_star))
        A_zp = coo_matrix((wv, (rows, fr)), shape=(fr.size, n_time))
        A = hstack([A_star, A_zp]).tocsr()
        sol = lsqr(A, wv * mv, atol=1e-10, btol=1e-10, iter_lim=10000)[0]
        M, ZP = sol[:n_star], sol[n_star:]
        resid = m_vals - (M[s_rows] + ZP[f_rows])
        med = np.median(resid[keep_obs])
        sigma = 1.4826 * np.median(np.abs(resid[keep_obs] - med))
        if not (sigma > 0):
            break
        # recomputed from scratch (not ANDed): an observation clipped only
        # because a gross outlier dragged its frame's first-pass ZP re-enters
        # once the solution settles
        new_keep = np.abs(resid - med) < kappa * sigma
        if np.array_equal(new_keep, keep_obs):
            break
        keep_obs = new_keep

    zp_frame = ZP.copy()
    seen = np.zeros(n_time, dtype=bool)
    seen[np.unique(f_rows[keep_obs])] = True
    zp_frame[~seen] = np.nan                  # unconstrained frames
    zp_frame -= np.nanmean(zp_frame)          # fix the global offset
    return M, zp_frame, keep_obs


def ubercal_fixed(m_inst, m_err, valid, kappa=4.0):
    """Ubercal on a fixed star list (tracked field).

    ``m_inst``/``m_err`` are ``(n_time, n_star)`` instrumental magnitudes and
    errors; ``valid`` the usable-measurement mask. Returns
    ``(M_star, zp_frame, n_used_per_frame)``.
    """
    n_time, n_star = m_inst.shape
    ok = (np.asarray(valid, bool) & np.isfinite(m_inst)
          & np.isfinite(m_err) & (m_err > 0))
    ts, ss = np.where(ok)
    M, zp_frame, keep = ubercal_solve(
        ts, ss, m_inst[ts, ss], 1.0 / m_err[ts, ss], n_star, n_time, kappa=kappa)
    n_used = np.bincount(ts[keep], minlength=n_time)
    return M, zp_frame, n_used
