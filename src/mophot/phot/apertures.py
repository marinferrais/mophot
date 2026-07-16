"""Trailed-source photometry: a "stadium" (capsule) aperture for moving targets.

Port of ``phot_diff.trail`` (DESIGN.md §2). A source trailed during the
exposure is a PSF dragged along a line, so the matched aperture is the set
of pixels within a cap radius ``r`` of the trail segment — a rectangle with
semicircular caps. It reduces to a circle when the trail length is zero, so
it is a strict generalisation of circular photometry.

The trail vector is known *a priori*: the target's on-sky rate (Horizons
``RA_rate``/``DEC_rate``) times the exposure, projected to pixels with the
WCS. Nothing is fitted.

Pure library: functions on arrays, no file access, no imports from
``steps``/``store``/``cli``. Phase 3 adds the circular ladder + masked
annulus and shapes the §12.2 ``measure(data, xy, geometry)`` protocol on top.
"""

from __future__ import annotations

import numpy as np
from astropy import units as u
from astropy.stats import sigma_clipped_stats


def trail_endpoints(wcs, radec_mid, ra_rate, dec_rate, exptime):
    """Pixel endpoints of the trail for a source at ``radec_mid`` (mid-exposure).

    Parameters
    ----------
    wcs : astropy.wcs.WCS
    radec_mid : SkyCoord
        Source position at mid-exposure.
    ra_rate, dec_rate : float
        On-sky rates in arcsec/hour (Horizons ``RA_rate`` already includes
        cos(dec), ``DEC_rate``).
    exptime : float
        Exposure time in seconds.

    Returns
    -------
    tuple
        ``(p0, p1)`` pixel coordinates of the trail start and end.
    """
    half_hr = (exptime / 2.0) / 3600.0
    dlon = ra_rate * half_hr * u.arcsec
    dlat = dec_rate * half_hr * u.arcsec
    c0 = radec_mid.spherical_offsets_by(-dlon, -dlat)
    c1 = radec_mid.spherical_offsets_by(dlon, dlat)
    p0 = np.array(wcs.world_to_pixel(c0), dtype=float)
    p1 = np.array(wcs.world_to_pixel(c1), dtype=float)
    return p0, p1


def segment_distance(xx, yy, p0, p1):
    """Distance from points ``(xx, yy)`` to the line segment ``p0``--``p1``."""
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    length2 = vx * vx + vy * vy
    if length2 <= 1e-12:
        return np.hypot(xx - p0[0], yy - p0[1])
    t = np.clip(((xx - p0[0]) * vx + (yy - p0[1]) * vy) / length2, 0.0, 1.0)
    return np.hypot(xx - (p0[0] + t * vx), yy - (p0[1] + t * vy))


def stadium_area(radius, length):
    """Analytic area of a stadium: ``pi r^2 + 2 r L`` (circle when L = 0)."""
    return np.pi * np.asarray(radius, dtype=float) ** 2 \
        + 2.0 * np.asarray(radius, dtype=float) * length


def stadium_photometry(data, p0, p1, radii, annulus_out, fwhm,
                       sources_xy, mask_radius, subpix=5):
    """Background-subtracted photometry in stadium apertures along ``p0``--``p1``.

    ``radii`` are the cap radii (pixels); the trail length is ``|p1 - p0|``. The
    aperture sum is supersampled (``subpix`` per pixel/axis) for sub-pixel edges,
    and the background is the sigma-clipped median of a stadium annulus with
    field sources masked out (the target's own trail is never masked).

    Returns ``(flux, sky)`` — the ``(n_aperture,)`` flux and per-pixel background.
    """
    radii = np.asarray(radii, dtype=float)
    h, w = data.shape
    # keep the annulus outside the widest cap even for a wide (comet) aperture
    r_out = max(annulus_out * fwhm, float(np.max(radii)) + 3.0 * fwhm)

    # bounding box around the whole stadium + annulus
    xs = [p0[0], p1[0]]
    ys = [p0[1], p1[1]]
    x0 = int(np.clip(np.floor(min(xs) - r_out - 1), 0, w - 1))
    x1 = int(np.clip(np.ceil(max(xs) + r_out + 1), 1, w))
    y0 = int(np.clip(np.floor(min(ys) - r_out - 1), 0, h - 1))
    y1 = int(np.clip(np.ceil(max(ys) + r_out + 1), 1, h))
    sub = data[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]

    # supersampled distances -> fractional aperture coverage (curve of growth)
    offsets = (np.arange(subpix) + 0.5) / subpix - 0.5
    dist_sub = np.stack(
        [segment_distance(xx + dx, yy + dy, p0, p1)
         for dy in offsets for dx in offsets],
        axis=-1,
    )
    fracs = [np.mean(dist_sub <= r, axis=-1) for r in radii]
    flux_raw = np.array([np.sum(f * sub) for f in fracs])
    areas = np.array([np.sum(f) for f in fracs])

    # background: masked stadium annulus (centre-distance is fine for a median)
    dist_c = segment_distance(xx, yy, p0, p1)
    ann = (dist_c >= float(np.max(radii))) & (dist_c <= r_out)
    if sources_xy is not None and len(sources_xy):
        s = np.asarray(sources_xy, dtype=float)
        for sx, sy in s:
            on_trail = segment_distance(np.array([sx]), np.array([sy]), p0, p1)[0]
            if on_trail < mask_radius:        # the target's own trail — keep it
                continue
            ann &= np.hypot(xx - sx, yy - sy) >= mask_radius
    pixels = sub[ann]
    pixels = pixels[np.isfinite(pixels)]
    sky = float(sigma_clipped_stats(pixels, sigma=3.0)[1]) if pixels.size >= 5 else np.nan

    return flux_raw - sky * areas, sky
