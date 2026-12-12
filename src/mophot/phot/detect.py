"""Source detection, FWHM/ellipticity estimation and frame statistics.

Port of the measurement half of ``phot_diff.frames`` + the per-frame
photometry core of ``phot_diff.ensemble``. Detection and the
PSF fit come from Eloy, kept behind this seam so they can be replaced
per-function if ever needed.

Pure library: arrays in, arrays out — no file access, no imports from
``steps``/``store``/``cli``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clipped_stats
from eloy import detection, photometry, psf, utils

from .apertures import segment_distance

# phot_diff defaults, proven on the golden nights
DETECTION_THRESHOLD = 2.0     # detection threshold (eloy units)
OPENING = 3                   # morphological opening (blend/noise suppression)
SATURATED = 52000.0           # ADU; cutouts above this are excluded from the PSF
ANNULUS_INNER_FWHM = 5.0      # background sampled outside the seeing disk
ANNULUS_MIN_WIDTH_FWHM = 3.0  # a wide (comet) aperture still gets a real annulus


@dataclass
class FieldShape:
    """Field-star elongation summary — the tracking/trailing diagnostic.

    ``trail_px`` is the median ``major - minor`` axis length (0 for round
    stars, ~the trail length when the field is trailed); ``pa_deg`` the
    position angle of the *coherent* elongation in the pixel frame (same
    convention as the ephemeris trail: measured from +x to +y, folded to
    ``[0, 180)`` since an axis has no head); ``coherence`` in ``[0, 1]`` is
    how aligned the per-star elongations are — high when a common cause
    (tracking) stretches every star the same way, low for noise/undersampled
    PSFs; ``n`` the stars used.
    """

    trail_px: float
    pa_deg: float
    coherence: float
    n: int


_EMPTY_SHAPE = FieldShape(np.nan, np.nan, np.nan, 0)


def _field_shape(regions) -> FieldShape:
    """Median elongation length and its coherent position angle over the
    detected regions (see :class:`FieldShape`)."""
    lengths, angles = [], []
    for r in regions:
        a, b = float(r.axis_major_length), float(r.axis_minor_length)
        if a <= 0:
            continue
        lengths.append(a - b)
        # skimage ``orientation`` (row-axis -> major axis) to a pixel-frame
        # (x, y) position angle matching the ephemeris trail's atan2(dy, dx)
        angles.append(np.arctan2(np.cos(r.orientation), np.sin(r.orientation)))
    if not lengths:
        return _EMPTY_SHAPE
    lengths = np.asarray(lengths)
    angles = np.asarray(angles)
    L = np.clip(lengths, 0.0, None)
    # double-angle vector average: an axis repeats every 180 deg, so combine
    # 2*PA, then halve. |resultant| / sum(L) is the alignment coherence.
    cx = float(np.sum(L * np.cos(2 * angles)))
    cy = float(np.sum(L * np.sin(2 * angles)))
    sumL = float(np.sum(L))
    coh = float(np.hypot(cx, cy) / sumL) if sumL > 0 else 0.0
    pa = np.degrees(0.5 * np.arctan2(cy, cx)) % 180.0
    return FieldShape(float(np.median(lengths)), pa, coh, len(lengths))


def _finite(data):
    """``data`` with non-finite pixels (NaN, ±inf) set to the finite median.

    Detection computes its threshold from the whole array, so a handful of
    non-finite pixels — a bad flat division, dead columns — poisons it and
    suppresses *every* source. ``frame_stats`` already restricts to the finite
    pixels; detection needs the same guard. A no-op (same array) on a clean
    frame; otherwise a filled copy, so the caller's array is untouched.
    """
    finite = np.isfinite(data)
    if finite.all():
        return data
    out = np.array(data, dtype=float)
    out[~finite] = float(np.median(data[finite])) if finite.any() else 0.0
    return out


def _stars_detection(data, threshold, opening):
    """eloy's detection without its scikit-image deprecation notice.

    eloy (0.0.11b0) calls ``binary_opening``, deprecated since scikit-image
    0.26 and removed in 0.28 (capped in pyproject.toml). Only that message is
    silenced. Calling ``opening`` ourselves is not equivalent: the two differ
    for even kernels."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*binary_opening.* is deprecated",
                                category=FutureWarning)
        return detection.stars_detection(data, threshold=threshold, opening=opening)


def detect_sources(data, threshold=DETECTION_THRESHOLD, opening=OPENING):
    """Detect field sources; returns ``(coords, peaks, ellipticity, shape)``.

    ``coords`` is ``(n, 2)`` pixel ``(x, y)`` sorted brightest-first by peak;
    ``peaks`` the per-source maximum (ADU); ``ellipticity`` the median source
    ellipticity (1 - b/a); ``shape`` a :class:`FieldShape` (elongation length,
    coherent position angle, coherence) — the tracking/trailing diagnostic.

    Non-finite pixels are neutralised first (see :func:`_finite`) so a few bad
    pixels cannot suppress detection on an otherwise-usable frame.
    """
    data = _finite(data)
    regions = _stars_detection(data, threshold, opening)
    if not regions:
        return np.empty((0, 2)), np.empty(0), np.nan, _EMPTY_SHAPE
    coords = np.array([(r.centroid[1], r.centroid[0]) for r in regions])
    peaks = np.array([float(getattr(r, "intensity_max", np.nan)) for r in regions])
    if not np.isfinite(peaks).all():
        xi = np.clip(np.round(coords[:, 0]).astype(int), 0, data.shape[1] - 1)
        yi = np.clip(np.round(coords[:, 1]).astype(int), 0, data.shape[0] - 1)
        peaks = data[yi, xi].astype(float)
    ellip = [1.0 - r.axis_minor_length / r.axis_major_length
             for r in regions if r.axis_major_length > 0]
    order = np.argsort(peaks)[::-1]
    return (coords[order], peaks[order],
            float(np.median(ellip)) if ellip else np.nan, _field_shape(regions))


def estimate_fwhm(data, coords, saturated=SATURATED, cutout_size=(50, 50)):
    """Median-PSF FWHM from unsaturated star cutouts (as in Eloy)."""
    cutouts = utils.cutout(data, coords, cutout_size)
    cutouts = np.array([c for c in cutouts if np.nanmax(c) < saturated])
    if len(cutouts) == 0:
        return np.nan
    normalized = cutouts / np.nanmax(cutouts, (1, 2))[:, None, None]
    epsf = np.nanmedian(normalized, 0)
    params = psf.fit_gaussian(epsf)
    return float(psf.gaussian_sigma_to_fwhm
                 * np.mean([params["sigma_x"], params["sigma_y"]]))


def frame_stats(data, saturated=SATURATED):
    """``(bkg_median, bkg_rms, sat_frac)`` — sigma-clipped background level and
    RMS, and the fraction of saturated pixels (QC metrics)."""
    _, median, rms = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0)
    sat_frac = float(np.mean(data >= saturated))
    return float(median), float(rms), sat_frac


def annulus_radii(radii_px, annulus_out_fwhm, fwhm):
    """(r_in, r_out) of the background annulus, pixels.

    The inner radius is the larger of the widest aperture and
    ``ANNULUS_INNER_FWHM x FWHM``, so the background is always sampled
    outside the seeing disk (matters when a fixed pixel aperture is smaller
    than the PSF in bad seeing). The outer radius keeps at least
    ``ANNULUS_MIN_WIDTH_FWHM x FWHM`` of width beyond the inner one, so a
    wide fixed-arcsec (comet) aperture that exceeds ``annulus_out_fwhm x
    FWHM`` still gets a real, non-inverted annulus."""
    r_in = max(float(np.max(radii_px)), ANNULUS_INNER_FWHM * fwhm)
    r_out = max(annulus_out_fwhm * fwhm, r_in + ANNULUS_MIN_WIDTH_FWHM * fwhm)
    return r_in, r_out


def measure_sources(data, coords, radii_px, annulus_out_fwhm, fwhm):
    """Background-subtracted aperture-ladder photometry at fixed positions.

    Returns ``(flux, sky)`` — ``(n_coords, n_aperture)`` fluxes and the
    ``(n_coords,)`` per-source annulus background (ADU/pixel, for the noise
    model)."""
    radii_px = np.asarray(radii_px, dtype=float)
    aperture_area = np.pi * radii_px ** 2
    flux = photometry.aperture_photometry(data, coords, radii_px)
    r_in, r_out = annulus_radii(radii_px, annulus_out_fwhm, fwhm)
    sky = photometry.annulus_sigma_clip_median(data, coords, r_in, r_out)
    return flux - sky[:, None] * aperture_area[None, :], sky


def measure_sources_stadium(data, coords, radii_px, trail_vec, annulus_out_fwhm,
                            fwhm, subpix=5):
    """Stadium (capsule) ladder photometry for field sources that are all
    trailed the same way — a target-tracked night trails every star by the
    mount's motion. ``trail_vec`` is the shared trail vector (pixels; length
    and direction taken from the tracked target's ephemeris). Each source is
    summed in a stadium of that length along that axis, cap radii ``radii_px``,
    over the same non-masked annulus as :func:`measure_sources`.

    All the stadiums are congruent, so the supersampled coverage is built once
    on a canonical window and reused at each pixel-rounded source centre (the
    sub-pixel centring error is negligible for the ensemble and averages out).
    Returns ``(flux, sky, trail_len)`` — ``(n_coords, n_aperture)`` fluxes, the
    ``(n_coords,)`` per-source background, and the trail length used. Sources
    whose window runs off the frame are left NaN (they are near-edge rejects
    anyway)."""
    radii = np.asarray(radii_px, dtype=float)
    n, n_ap = len(coords), len(radii)
    L = float(np.hypot(trail_vec[0], trail_vec[1]))
    r_out = max(annulus_out_fwhm * fwhm, float(radii.max()) + 3.0 * fwhm)
    half = int(np.ceil(r_out + L / 2.0 + 2.0))
    W = 2 * half + 1

    # canonical stadium centred in the window, along trail_vec
    c = float(half)
    p0 = np.array([c - trail_vec[0] / 2.0, c - trail_vec[1] / 2.0])
    p1 = np.array([c + trail_vec[0] / 2.0, c + trail_vec[1] / 2.0])
    yy, xx = np.mgrid[0:W, 0:W]
    offs = (np.arange(subpix) + 0.5) / subpix - 0.5
    dist_sub = np.stack([segment_distance(xx + dx, yy + dy, p0, p1)
                         for dy in offs for dx in offs], axis=-1)
    cover = np.stack([np.mean(dist_sub <= r, axis=-1) for r in radii])  # (n_ap,W,W)
    areas = cover.reshape(n_ap, -1).sum(axis=1)                          # (n_ap,)
    dist_c = segment_distance(xx, yy, p0, p1)
    ann = (dist_c >= float(radii.max())) & (dist_c <= r_out)             # (W,W)

    flux = np.full((n, n_ap), np.nan)
    sky = np.full(n, np.nan)
    if n == 0:
        return flux, sky, L
    h, w = data.shape
    ix = np.round(np.asarray(coords[:, 0], dtype=float)).astype(int)
    iy = np.round(np.asarray(coords[:, 1], dtype=float)).astype(int)
    inb = ((ix - half >= 0) & (iy - half >= 0)
           & (ix + half + 1 <= w) & (iy + half + 1 <= h))
    if inb.any():
        idx = np.nonzero(inb)[0]
        wins = np.stack([data[iy[i] - half:iy[i] + half + 1,
                              ix[i] - half:ix[i] + half + 1] for i in idx])  # (m,W,W)
        with np.errstate(invalid="ignore"):
            _, med, _ = sigma_clipped_stats(wins[:, ann], sigma=3.0, axis=1)
        med = np.asarray(med, dtype=float)                                   # (m,)
        raw = np.einsum("aij,mij->ma", cover, wins)                          # (m,n_ap)
        flux[idx] = raw - med[:, None] * areas[None, :]
        sky[idx] = med
    return flux, sky, L


def masked_annulus_background(data, x, y, r_in, r_out, sources_xy, mask_radius,
                              sigma=3.0):
    """Sigma-clipped median annulus background with field sources masked out.

    A star drifting into the target's background annulus inflates the median
    and over-subtracts the target (the downward flux spikes seen on movers
    that sweep a star field). Pixels within ``mask_radius`` of any detected
    source are removed before the sigma-clipped median; the target's own
    position is never masked. Returns NaN if too few pixels survive (the
    caller falls back to the plain annulus median)."""
    h, w = data.shape
    x0 = max(int(np.floor(x - r_out)), 0)
    x1 = min(int(np.ceil(x + r_out)) + 1, w)
    y0 = max(int(np.floor(y - r_out)), 0)
    y1 = min(int(np.ceil(y + r_out)) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return np.nan

    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - x, yy - y)
    annulus = (dist >= r_in) & (dist <= r_out)

    if sources_xy is not None and len(sources_xy):
        s = np.asarray(sources_xy, dtype=float)
        d = np.hypot(s[:, 0] - x, s[:, 1] - y)
        # consider only sources reaching the annulus; never mask the target itself
        near = s[(d < r_out + mask_radius) & (d > mask_radius)]
        for sx, sy in near:
            annulus &= np.hypot(xx - sx, yy - sy) >= mask_radius

    pixels = data[y0:y1, x0:x1][annulus]
    pixels = pixels[np.isfinite(pixels)]
    if pixels.size < 5:
        return np.nan
    _, median, _ = sigma_clipped_stats(pixels, sigma=sigma)
    return float(median)


def measure_forced_circle(data, xy, radii_px, annulus_out_fwhm, fwhm,
                          sources_xy, mask_radius):
    """Forced circular photometry at the target position with the
    source-masked annulus background (falls back to the plain annulus median
    if over-masked). Returns ``(flux, sky)`` — the ``(n_aperture,)``
    background-subtracted flux and the per-pixel background."""
    radii_px = np.asarray(radii_px, dtype=float)
    aperture_area = np.pi * radii_px ** 2
    flux = photometry.aperture_photometry(data, np.array([xy]), radii_px)[0]
    r_in, r_out = annulus_radii(radii_px, annulus_out_fwhm, fwhm)
    sky = masked_annulus_background(
        data, xy[0], xy[1], r_in, r_out, sources_xy, mask_radius)
    if not np.isfinite(sky):
        sky = photometry.annulus_sigma_clip_median(
            data, np.array([xy]), r_in, r_out)[0]
    return flux - sky * aperture_area, float(sky)
