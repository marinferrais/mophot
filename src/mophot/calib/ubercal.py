"""Chained self-calibration / ubercal (method ``selfcal``).

Port of the ``SelfCalSolver`` core of ``phot_diff.diffphot``: solve
``m_inst(star, frame) = M_star + ZP_frame`` as one weighted linear
least-squares over all valid (star, frame) measurements (missing entries
allowed), with iterative outlier rejection (a bad detection — the target
crossing a star, a cosmic ray, a blend — would otherwise bias that frame's
zero point) and the offset fixed by ``mean(ZP_frame) = 0``.

The frames are tied together only through the stars they share. When the
star-frame network falls apart into pieces with no star in common (a gap
in a drifting night longer than the time the field takes to cross the
detector), nothing in the data fixes the offset between the pieces: each
piece gets ``mean(ZP_frame) = 0`` of its own, and :func:`network_pieces`
says which frame is in which piece, so the caller can keep one piece or
anchor each to a catalog.

For a drifting non-sidereal field a fixed star list would vanish, so the
per-frame detections are first *chained* into a global star network by sky
position — smooth drift keeps consecutive frames overlapping, which keeps
the star-frame graph connected across the night.

The solve uses one aperture, the reference one. A star measured in a
smaller aperture loses a fraction of its light that changes with the seeing
frame to frame; :func:`aperture_corrections` measures that change on the
network's own stars, so the other apertures get zero points too.

Pure library: numpy/scipy/astropy only, no file access.
"""

from __future__ import annotations

import warnings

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


def network_pieces(f_rows, s_rows, n_star, n_time):
    """The connected pieces of the star-frame network.

    Frames and stars are the nodes, observations the edges. Returns
    ``(frame_piece, star_piece)``: the piece of every frame and star,
    numbered by decreasing number of frames (piece 0 is the largest), and
    -1 for a frame or star with no observation.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f_rows = np.asarray(f_rows, dtype=int)
    s_rows = np.asarray(s_rows, dtype=int)
    n = n_time + n_star
    graph = coo_matrix((np.ones(f_rows.size), (f_rows, n_time + s_rows)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    seen = np.zeros(n, dtype=bool)
    seen[f_rows] = True
    seen[n_time + s_rows] = True
    frames = label[:n_time][seen[:n_time]]
    ids, size = np.unique(frames, return_counts=True)
    order = ids[np.lexsort((ids, -size))]          # largest first, ties stable
    relabel = np.full(label.max() + 1, -1, dtype=int)
    relabel[order] = np.arange(order.size)
    piece = np.where(seen, relabel[label], -1)
    return piece[:n_time], piece[n_time:]


def _median_polish(f_rows, s_rows, m_vals, n_star, n_time, tol=1e-4, max_iter=200):
    """Robust ``M_star + ZP_frame`` by alternating medians (missing entries
    allowed). Information travels one star-frame link per iteration, so a
    long chained night needs several; stops when nothing moves by `tol`."""
    from scipy import ndimage

    stars, frames = np.unique(s_rows), np.unique(f_rows)
    M = np.zeros(n_star)
    ZP = np.zeros(n_time)
    M[stars] = ndimage.median(m_vals, labels=s_rows, index=stars)
    for _ in range(max_iter):
        ZP_new = np.zeros(n_time)
        ZP_new[frames] = ndimage.median(m_vals - M[s_rows], labels=f_rows, index=frames)
        M_new = np.zeros(n_star)
        M_new[stars] = ndimage.median(m_vals - ZP_new[f_rows], labels=s_rows, index=stars)
        moved = max(np.max(np.abs(ZP_new - ZP)), np.max(np.abs(M_new - M)))
        M, ZP = M_new, ZP_new
        if moved < tol:
            break
    return M, ZP


def _keep_connected(f_rows, s_rows, keep, badness, n_star, n_time, n_pieces):
    """Never let the clipping cut the network into more pieces than the data
    form (`n_pieces`): a frame that shares one or two stars with the next is
    tied to it by those observations alone, and once they are clipped the
    offset across the cut is arbitrary - so their residuals stay large and
    they never come back. While the kept observations form too many pieces,
    put back the clipped observation that rejoins two of them with the
    smallest `badness`."""
    keep = keep.copy()
    while True:
        frame_piece, star_piece = network_pieces(f_rows[keep], s_rows[keep],
                                                 n_star, n_time)
        if int(frame_piece.max()) + 1 <= n_pieces:
            return keep
        fp, sp = frame_piece[f_rows], star_piece[s_rows]
        bridge = ~keep & (fp != sp)            # also: a frame or star with none kept
        if not bridge.any():
            return keep
        keep[np.flatnonzero(bridge)[np.argmin(badness[bridge])]] = True


def ubercal_solve(f_rows, s_rows, m_vals, w_vals, n_star, n_time,
                  kappa=4.0, max_iter=5, return_pieces=False):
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
    return_pieces : bool
        Also return the network pieces of the surviving observations.

    Returns
    -------
    tuple
        ``(M_star, zp_frame, keep_obs)`` — star magnitudes, per-frame zero
        points (NaN on frames left unconstrained, mean fixed to 0 within each
        piece of the network) and the surviving-observation mask; with
        `return_pieces`, also ``frame_piece, star_piece`` from
        :func:`network_pieces`.
    """
    from scipy.sparse import coo_matrix, hstack
    from scipy.sparse.linalg import lsqr

    # robust initialisation, so a gross outlier is clipped *before* it can
    # drag its frame's first least-squares zero point (which would otherwise
    # clip every observation of that frame along with it): per-star and
    # per-frame medians, alternated until they settle (Tukey's median
    # polish). One pass is not enough on a drifting field: a star's median
    # is then taken over the frames it happens to be in, so it carries the
    # transparency of that stretch of the night, and the clip removed good
    # observations - enough to cut the network in two, after which the
    # offset between the pieces is arbitrary and the observations linking
    # them never come back.
    M0, ZP0 = _median_polish(f_rows, s_rows, m_vals, n_star, n_time)
    resid0 = m_vals - M0[s_rows] - ZP0[f_rows]
    med0 = np.median(resid0)
    sig0 = 1.4826 * np.median(np.abs(resid0 - med0))
    keep_obs = (np.abs(resid0 - med0) < kappa * sig0 if sig0 > 0
                else np.ones(f_rows.size, dtype=bool))
    n_pieces = int(network_pieces(f_rows, s_rows, n_star, n_time)[0].max()) + 1
    keep_obs = _keep_connected(f_rows, s_rows, keep_obs, np.abs(resid0 - med0),
                               n_star, n_time, n_pieces)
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
        new_keep = _keep_connected(f_rows, s_rows, np.abs(resid - med) < kappa * sigma,
                                   np.abs(resid - med), n_star, n_time, n_pieces)
        if np.array_equal(new_keep, keep_obs):
            break
        keep_obs = new_keep

    # Fix the free offset of each piece of the network: lsqr returns the
    # minimum-norm solution, whose offset between pieces sharing no star
    # depends on how many stars and frames each has, i.e. is arbitrary.
    frame_piece, star_piece = network_pieces(f_rows[keep_obs], s_rows[keep_obs],
                                             n_star, n_time)
    zp_frame = np.where(frame_piece >= 0, ZP, np.nan)   # NaN: unconstrained
    M = M.copy()
    for k in range(int(frame_piece.max()) + 1):
        c = float(np.mean(zp_frame[frame_piece == k]))
        zp_frame[frame_piece == k] -= c
        M[star_piece == k] += c
    if return_pieces:
        return M, zp_frame, keep_obs, frame_piece, star_piece
    return M, zp_frame, keep_obs


def ubercal_fixed(m_inst, m_err, valid, kappa=4.0, return_pieces=False):
    """Ubercal on a fixed star list (tracked field).

    ``m_inst``/``m_err`` are ``(n_time, n_star)`` instrumental magnitudes and
    errors; ``valid`` the usable-measurement mask. Returns
    ``(M_star, zp_frame, n_used_per_frame)``, plus ``frame_piece,
    star_piece`` with `return_pieces` (see :func:`ubercal_solve`).
    """
    n_time, n_star = m_inst.shape
    ok = (np.asarray(valid, bool) & np.isfinite(m_inst)
          & np.isfinite(m_err) & (m_err > 0))
    ts, ss = np.where(ok)
    M, zp_frame, keep, frame_piece, star_piece = ubercal_solve(
        ts, ss, m_inst[ts, ss], 1.0 / m_err[ts, ss], n_star, n_time, kappa=kappa,
        return_pieces=True)
    n_used = np.bincount(ts[keep], minlength=n_time)
    if return_pieces:
        return M, zp_frame, n_used, frame_piece, star_piece
    return M, zp_frame, n_used


def keep_largest_piece(zp_frame, frame_piece):
    """For a relative solution: keep the zero points of the largest piece
    of the network (piece 0) and blank the others, whose offset to it is
    unknown. Returns ``(zp_frame, dropped)``, ``dropped`` being one array of
    frame indices per blanked piece."""
    zp_frame = np.where(frame_piece == 0, zp_frame, np.nan)
    dropped = [np.flatnonzero(frame_piece == k)
               for k in range(1, int(frame_piece.max()) + 1)]
    return zp_frame, dropped


def aperture_corrections(f_rows, m_ap, ref_ap, n_time, min_stars=3):
    """Per-frame aperture corrections, measured on the network's stars.

    ``f_rows`` (n_obs,) is the frame of each observation and ``m_ap``
    (n_obs, n_ap) its instrumental magnitude in every aperture. In each
    frame, the correction to aperture ``a`` is the median of ``m_ref - m_a``
    over the brighter half of the frame's stars (the faint ones add sky
    noise in the large apertures), so a target measured in aperture ``a``
    reads ``m_a + corr[a]`` on the reference aperture's scale.

    Returns ``(corr, corr_err, n_stars)``: ``(n_ap, n_time)`` corrections and
    their errors (standard error of a median, ``1.2533 * NMAD / sqrt(N)``),
    and the number of stars used per frame. The reference aperture's
    correction is 0 with no error; a frame with fewer than ``min_stars``
    stars measured in an aperture gets NaN there.
    """
    f_rows = np.asarray(f_rows, dtype=int)
    m_ap = np.asarray(m_ap, dtype=float)
    n_ap = m_ap.shape[1]
    corr = np.full((n_ap, n_time), np.nan)
    err = np.full((n_ap, n_time), np.nan)
    n_stars = np.zeros(n_time, dtype=int)
    order = np.argsort(f_rows, kind="stable")
    bounds = np.searchsorted(f_rows[order], np.arange(n_time + 1))
    for t in range(n_time):
        m = m_ap[order[bounds[t]:bounds[t + 1]]]
        m = m[np.isfinite(m[:, ref_ap])]
        if len(m) < min_stars:
            continue
        n_keep = max(min_stars, (len(m) + 1) // 2)
        m = m[np.argsort(m[:, ref_ap], kind="stable")[:n_keep]]
        d = m[:, ref_ap, None] - m                       # (n_keep, n_ap)
        n_ok = np.isfinite(d).sum(axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
            med = np.nanmedian(d, axis=0)
            nmad = 1.4826 * np.nanmedian(np.abs(d - med), axis=0)
        ok = n_ok >= min_stars
        corr[ok, t] = med[ok]
        err[ok, t] = 1.2533 * nmad[ok] / np.sqrt(n_ok[ok])
        n_stars[t] = len(m)
    corr[ref_ap] = 0.0
    err[ref_ap] = 0.0
    return corr, err, n_stars


def anchor_pieces(M, star_piece, cat_mag, min_stars=3):
    """Catalog level of each piece of a relative solution (``selfcal_zp``).

    ``M`` are the star magnitudes of :func:`ubercal_solve` (reference
    aperture, the zero points' gauge), ``star_piece`` their piece and
    ``cat_mag`` their catalog magnitudes (NaN where unmatched). A piece's
    anchor is ``C = median(cat_mag - M)`` over its matched stars, so a star
    reads ``M + C`` on the catalog system, and so does the target with
    ``m_inst - ZP_frame + C``. Its error is the standard error of a median,
    ``1.2533 * NMAD / sqrt(N)``: the catalog errors, colour terms and the
    flat-field pattern all show up in the spread.

    Returns ``(C, C_err, n)``, one value per piece; NaN for pieces with fewer
    than ``min_stars`` matched stars.
    """
    M = np.asarray(M, dtype=float)
    star_piece = np.asarray(star_piece, dtype=int)
    delta = np.asarray(cat_mag, dtype=float) - M
    n_pieces = int(star_piece.max()) + 1 if star_piece.size else 0
    C = np.full(n_pieces, np.nan)
    C_err = np.full(n_pieces, np.nan)
    n = np.zeros(n_pieces, dtype=int)
    for k in range(n_pieces):
        d = delta[(star_piece == k) & np.isfinite(delta)]
        n[k] = d.size
        if d.size < min_stars:
            continue
        C[k] = float(np.median(d))
        C_err[k] = 1.2533 * 1.4826 * float(np.median(np.abs(d - C[k]))) / np.sqrt(d.size)
    return C, C_err, n
