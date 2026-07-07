"""Star-subtraction library: template stacking + PSF-matched subtraction.

Port of ``phot_starsub`` stages 4-5 (DESIGN.md §12.5), pure functions on
arrays — the step owns all file access. Two backends:

* **alard** — Alard & Lupton (1998): fit a convolution kernel K (Gaussian
  bases x spatial polynomials) and differential background B minimizing
  ``sum over star stamps of w * (frame - K (x) template - B)^2``; both are
  linear in the coefficients, so the fit is one weighted least squares over
  bright-star stamp pixels.
* **naive** — scale-only subtraction, the honest baseline for stable seeing.

Unlike starsub, mophot subtracts in each frame's *native* pixel grid (the
template is reprojected onto the frame, not the frame onto the grid), so the
target's own pixels are never resampled and track.ecsv geometry stays valid
on the difference images. The template therefore differs per frame and
starsub's cached template convolutions do not apply; instead the matched
model is regrouped by spatial term,

    model = sum_si conv(template, K_si) * u^m v^n,   K_si = sum_k c_{k,si} basis_k

which needs only ``n_spatial_terms`` full-frame convolutions per frame
(3 for spatial_order=1) instead of one per basis (~31) — algebraically
identical to the per-basis form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy.stats import sigma_clip, sigma_clipped_stats
from scipy.signal import fftconvolve

from . import detect


@dataclass
class FrameMeta:
    """Per-frame numbers a backend may need."""

    gain: float        # e-/ADU
    bkg_rms: float     # sky noise, ADU
    fwhm: float        # px
    tmpl_scale: float  # multiplier that brings this frame to template units


@dataclass
class DiffResult:
    diff: np.ndarray            # frame - matched template (frame flux units)
    kernel: np.ndarray | None   # central effective kernel (None if n/a)
    kernel_sum: float           # photometric scale template -> frame
    n_stamps: int               # stamps actually used by the fit


class AlardBackend:
    name = "alard"

    def __init__(self, cfg) -> None:
        if len(cfg.gauss_sigmas) != len(cfg.gauss_orders):
            raise ValueError(
                "[subtract] gauss_sigmas and gauss_orders must have equal length")
        self.cfg = cfg
        self.bases = make_bases(cfg.kernel_size, cfg.gauss_sigmas, cfg.gauss_orders)
        self.spatial_terms = poly_terms(cfg.spatial_order)
        self.bkg_terms = poly_terms(cfg.bkg_order)

    def subtract(self, frame, template, stamps_xy, meta: FrameMeta) -> DiffResult:
        """Match ``template`` to ``frame`` (same shape, same pixel grid) and
        subtract. ``frame`` may contain NaN; ``template`` must be NaN-free
        (the caller fills holes and tracks their dilated footprint itself).
        ``stamps_xy`` are (x, y) of bright, isolated, target-free stars."""
        cfg = self.cfg
        khw = cfg.kernel_size // 2
        shw = khw + int(np.ceil(2.0 * meta.fwhm)) + 2
        ny, nx = frame.shape
        nb = len(self.bases)
        ns = len(self.spatial_terms)
        nk = nb * ns
        ncoef = nk + len(self.bkg_terms)

        rows_a: list[np.ndarray] = []
        rows_b: list[np.ndarray] = []
        used = 0
        for x, y in stamps_xy:
            xi, yi = int(round(x)), int(round(y))
            if not (shw + khw <= xi < nx - shw - khw and shw + khw <= yi < ny - shw - khw):
                continue
            ext = template[yi - shw - khw: yi + shw + khw + 1,
                           xi - shw - khw: xi + shw + khw + 1]
            stamp = frame[yi - shw: yi + shw + 1, xi - shw: xi + shw + 1]
            if not (np.isfinite(ext).all() and np.isfinite(stamp).all()):
                continue

            npix = (2 * shw + 1) ** 2
            a = np.empty((npix, ncoef))
            # kernel columns: each basis convolution, modulated by the STAMP's
            # position monomials (the kernel is locally constant over a stamp)
            us, vs = _norm_xy(x, y, nx, ny)
            for k, basis in enumerate(self.bases):
                conv = fftconvolve(ext, basis, mode="valid").ravel()
                for si, (m, n) in enumerate(self.spatial_terms):
                    a[:, k * ns + si] = (us ** m * vs ** n) * conv
            # background columns: polynomial of PER-PIXEL position
            gy, gx = np.mgrid[yi - shw: yi + shw + 1, xi - shw: xi + shw + 1]
            u, v = _norm_xy(gx, gy, nx, ny)
            for j, (p, q) in enumerate(self.bkg_terms):
                a[:, nk + j] = (u ** p * v ** q).ravel()

            b = stamp.ravel()
            var = meta.bkg_rms ** 2 + np.clip(b, 0.0, None) / meta.gain
            w = 1.0 / np.sqrt(var)
            rows_a.append(a * w[:, None])
            rows_b.append(b * w)
            used += 1

        min_needed = max(cfg.min_stamps, ns)
        if used < min_needed:
            raise ValueError(
                f"only {used} usable kernel stamps (< {min_needed} needed for "
                f"spatial_order={cfg.spatial_order}); reduce spatial_order or "
                "n_stamps, or check the template")

        coef, *_ = np.linalg.lstsq(np.vstack(rows_a), np.concatenate(rows_b),
                                   rcond=None)
        kcoef = coef[:nk].reshape(nb, ns)      # per basis, per spatial term
        bcoef = coef[nk:]

        model = self._apply_kernel(template, kcoef)
        gy, gx = np.mgrid[0:ny, 0:nx]
        u, v = _norm_xy(gx, gy, nx, ny)
        for j, (p, q) in enumerate(self.bkg_terms):
            model += bcoef[j] * u ** p * v ** q

        # the kernel at field centre (u=v=0): only the constant spatial term
        # survives, so this is the central effective kernel
        const = self.spatial_terms.index((0, 0))
        kernel = np.tensordot(kcoef[:, const], self.bases, axes=1)
        return DiffResult(diff=frame - model, kernel=kernel,
                          kernel_sum=float(kernel.sum()), n_stamps=used)

    def _apply_kernel(self, template: np.ndarray, kcoef: np.ndarray) -> np.ndarray:
        """model = sum_si conv(template, K_si) * u^m v^n, one combined 2-D
        kernel per spatial term (see the module docstring)."""
        ny, nx = template.shape
        gy, gx = np.mgrid[0:ny, 0:nx]
        u, v = _norm_xy(gx, gy, nx, ny)
        model = np.zeros((ny, nx), dtype=float)
        for si, (m, n) in enumerate(self.spatial_terms):
            k_si = np.tensordot(kcoef[:, si], self.bases, axes=1)
            if not np.any(k_si):
                continue
            model += fftconvolve(template, k_si, mode="same") * u ** m * v ** n
        return model


class NaiveBackend:
    """Scale-only subtraction: valid when template and frame PSFs agree."""

    name = "naive"

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def subtract(self, frame, template, stamps_xy, meta: FrameMeta) -> DiffResult:
        ksum = 1.0 / meta.tmpl_scale if meta.tmpl_scale else 1.0
        diff = frame - template * ksum
        diff = diff - np.nanmedian(diff)
        return DiffResult(diff=diff, kernel=None, kernel_sum=ksum,
                          n_stamps=len(stamps_xy))


BACKENDS = {AlardBackend.name: AlardBackend, NaiveBackend.name: NaiveBackend}


def get_backend(name: str, cfg):
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"unknown subtraction backend {name!r}; available: {sorted(BACKENDS)}"
        ) from None
    return cls(cfg)


# -- template stacking --------------------------------------------------------


def stack_core(get_band, n, shape, scales, weights, capsules, sigma, band_rows):
    """Weighted, sigma-clipped mean stack, processed one row-band at a time.

    ``get_band(k, r0, r1)`` returns frame k's rows [r0:r1] on the common grid
    (float32, NaN for invalid pixels). ``capsules[k]`` is the frame's target
    trail mask geometry: a list of ``(p0, p1, radius)`` capsules in grid
    pixels. With ``band_rows == shape[0]`` this is the plain in-memory stack;
    a smaller band bounds peak RAM. Returns (template, nframes, holes).
    """
    ny, nx = shape
    template = np.full(shape, np.nan, dtype=np.float32)
    nframes = np.zeros(shape, dtype=np.uint16)
    holes = np.zeros(shape, dtype=bool)

    for r0 in range(0, ny, band_rows):
        r1 = min(r0 + band_rows, ny)
        bh = r1 - r0
        cube = np.ma.masked_all((n, bh, nx), dtype=np.float32)
        for k in range(n):
            band = np.array(get_band(k, r0, r1), dtype=np.float32) * scales[k]
            invalid = ~np.isfinite(band)
            for (p0, p1, radius) in capsules[k]:
                invalid |= capsule_mask(
                    (bh, nx), (p0[0], p0[1] - r0), (p1[0], p1[1] - r0), radius)
            cube[k] = np.ma.masked_array(band, mask=invalid)

        count_pre = (~cube.mask).sum(axis=0)
        clipped = sigma_clip(cube, sigma=sigma, axis=0, maxiters=3)
        stacked = np.ma.average(clipped, axis=0, weights=weights)
        template[r0:r1] = stacked.filled(np.nan)
        nframes[r0:r1] = (~clipped.mask).sum(axis=0)
        band_holes = count_pre == 0
        template[r0:r1][band_holes] = np.nan
        holes[r0:r1] = band_holes

    return template, nframes, holes


def grid_background(data: np.ndarray, box_size: int = 64) -> np.ndarray:
    """Smooth sky map: sigma-clipped median over a box grid, interpolated back
    to full size (photutils ``Background2D``).

    Transparency dims stars, not sky glow — flux-scaling a frame with its sky
    still in it would inject a scaled-sky pedestal into the template stack,
    so frames are background-subtracted with this before scaling/stacking.
    """
    from astropy.stats import SigmaClip
    from photutils.background import Background2D, MedianBackground

    ny, nx = data.shape
    box = max(8, min(box_size, max(min(ny, nx) // 4, 8)))
    mask = ~np.isfinite(data)
    filled = np.where(mask, np.nanmedian(data) if mask.any() else 0.0, data)
    try:
        bkg = Background2D(
            filled, box, filter_size=3, sigma_clip=SigmaClip(sigma=3.0),
            bkg_estimator=MedianBackground(), exclude_percentile=90.0,
            mask=mask if mask.any() else None)
    except ValueError:
        return np.zeros_like(data)
    return np.asarray(bkg.background, dtype=float)


def flux_scale(ref_stars, stars, match_radius_px: float, min_stars: int):
    """Median flux ratio reference/frame over positionally matched stars.

    ``ref_stars``/``stars`` are (xy (n,2), flux (n,)) tuples on the common
    grid. Returns None when fewer than ``min_stars`` match.
    """
    (rxy, rflux), (xy, flux) = ref_stars, stars
    if len(rxy) == 0 or len(xy) == 0:
        return None
    d2 = ((rxy[:, 0][:, None] - xy[:, 0][None, :]) ** 2
          + (rxy[:, 1][:, None] - xy[:, 1][None, :]) ** 2)
    nearest = np.argmin(d2, axis=1)
    ok = d2[np.arange(len(rxy)), nearest] < match_radius_px ** 2
    ok &= (flux[nearest] > 0) & (rflux > 0)
    if ok.sum() < min_stars:
        return None
    ratio = rflux[ok] / flux[nearest[ok]]
    _, med, _ = sigma_clipped_stats(ratio, sigma=3.0)
    return float(med)


def chain_flux_scales(stars_list, match_radius_px: float, min_stars: int):
    """Global flux scales for a drifting field (DESIGN.md §12.5).

    No single reference frame covers the strip, so frame-to-frame overlap
    flux ratios are solved globally — the same graph problem
    :func:`mophot.calib.ubercal.ubercal_solve` solves for zero points, run
    on ``-2.5 log10(flux)`` where a frame's "zero point" is its throughput.
    Smooth drift keeps consecutive frames overlapping, which keeps the
    star-frame graph connected across the night.

    ``stars_list[k]`` is frame k's ``(xy on the common grid, flux)``
    detection tuple (targets already excluded upstream). Detections are
    chained into global stars by grid position (first-seen anchor); stars
    seen in >= 2 frames tie the frames together.

    Returns ``(scales, n_used)``: the multiplier that brings each frame to
    common units (geometric mean ~1) and the number of surviving
    cross-matched observations per frame; ``scales`` is NaN where a frame
    has fewer than ``min_stars`` of them.
    """
    from scipy.spatial import cKDTree

    from ..calib.ubercal import ubercal_solve

    n = len(stars_list)
    gxy: list[np.ndarray] = []            # first-seen global positions
    obs_f: list[np.ndarray] = []
    obs_s: list[np.ndarray] = []
    obs_m: list[np.ndarray] = []
    for k, (xy, flux) in enumerate(stars_list):
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        flux = np.asarray(flux, dtype=float)
        good = np.isfinite(flux) & (flux > 0)
        xy, flux = xy[good], flux[good]
        if len(xy) == 0:
            continue
        ids = np.full(len(xy), -1, dtype=int)
        if gxy:
            dist, j = cKDTree(np.asarray(gxy)).query(xy, k=1)
            matched = dist < match_radius_px
            ids[matched] = j[matched]
        for i in np.flatnonzero(ids < 0):
            ids[i] = len(gxy)
            gxy.append(xy[i])
        obs_f.append(np.full(len(xy), k))
        obs_s.append(ids)
        obs_m.append(-2.5 * np.log10(flux))

    scales = np.full(n, np.nan)
    n_used = np.zeros(n, dtype=int)
    if not gxy:
        return scales, n_used
    f_rows = np.concatenate(obs_f)
    s_rows = np.concatenate(obs_s)
    m_vals = np.concatenate(obs_m)

    # singletons (incl. anything moving: a different grid position each
    # frame) constrain nothing — drop them before the solve
    counts = np.bincount(s_rows, minlength=len(gxy))
    keep = counts[s_rows] >= 2
    if not keep.any():
        return scales, n_used
    f_rows, s_rows, m_vals = f_rows[keep], s_rows[keep], m_vals[keep]
    star_ids, s_rows = np.unique(s_rows, return_inverse=True)

    _, zp_frame, keep_obs = ubercal_solve(
        f_rows, s_rows, m_vals, np.ones(m_vals.size), len(star_ids), n)
    n_used = np.bincount(f_rows[keep_obs], minlength=n)
    # ZP_frame = -2.5 log10(throughput); the multiplier to common units is
    # 1/throughput, and mean(ZP) = 0 fixes the geometric mean to ~1
    scales = 10.0 ** (0.4 * zp_frame)
    scales[n_used < min_stars] = np.nan
    return scales, n_used


def scale_stars(data: np.ndarray, avoid_xy: np.ndarray, r_excl: float,
                fwhm: float):
    """Detections usable for flux scaling on a background-free grid frame:
    (xy, flux in a fixed 2-FWHM aperture), positions near ``avoid_xy``
    (the targets' grid tracks) excluded so a target can never bias the scale."""
    filled = np.where(np.isfinite(data), data, 0.0)
    coords, _, _ = detect.detect_sources(filled)
    if len(coords) == 0:
        return coords.reshape(0, 2), np.empty(0)
    flux, _ = detect.measure_sources(filled, coords,
                                     np.array([2.0 * fwhm]), 8.0, fwhm)
    flux = flux[:, 0]
    if len(avoid_xy):
        d2 = ((coords[:, 0][:, None] - avoid_xy[:, 0][None, :]) ** 2
              + (coords[:, 1][:, None] - avoid_xy[:, 1][None, :]) ** 2)
        keep = d2.min(axis=1) > r_excl ** 2
        coords, flux = coords[keep], flux[keep]
    good = np.isfinite(flux) & (flux > 0)
    return coords[good], flux[good]


def select_stamps(template: np.ndarray, tmpl_bad: np.ndarray,
                  avoid_xy: np.ndarray, fwhm: float, cfg,
                  saturated: float = detect.SATURATED) -> np.ndarray:
    """Kernel-fit stars on the template: bright, far from every target's
    track, clean surroundings, not saturated. Returns (n, 2) grid pixels."""
    filled = np.where(np.isfinite(template), template, 0.0)
    coords, peaks, _ = detect.detect_sources(filled)
    if len(coords) == 0:
        raise ValueError("no stars detected on the template for kernel stamps")
    order = np.argsort(peaks)[::-1]
    coords = coords[order]

    x, y = coords[:, 0], coords[:, 1]
    ok = np.ones(len(coords), dtype=bool)
    if len(avoid_xy):
        r_excl = cfg.mask_radius_fwhm * fwhm + 3.0
        d2 = ((x[:, None] - avoid_xy[:, 0][None, :]) ** 2
              + (y[:, None] - avoid_xy[:, 1][None, :]) ** 2)
        ok &= d2.min(axis=1) > r_excl ** 2

    khw = cfg.kernel_size // 2
    shw = khw + int(np.ceil(2.0 * fwhm)) + 2
    margin = shw + khw
    ny, nx = template.shape
    ok &= (x > margin) & (x < nx - margin) & (y > margin) & (y < ny - margin)

    keep = []
    for j in np.flatnonzero(ok):
        xi, yi = int(round(x[j])), int(round(y[j]))
        box = slice(yi - margin, yi + margin + 1), slice(xi - margin, xi + margin + 1)
        if tmpl_bad[box].any() or filled[box].max() > 0.7 * saturated:
            continue
        keep.append(j)
        if len(keep) >= cfg.n_stamps:
            break
    return np.column_stack((x[keep], y[keep]))


# -- geometry ----------------------------------------------------------------


def capsule_mask(shape, p0, p1, radius: float) -> np.ndarray:
    """Pixels within ``radius`` of the segment p0-p1 (a stadium/capsule)."""
    mask = np.zeros(shape, dtype=bool)
    x0, y0 = p0
    x1, y1 = p1
    pad = int(np.ceil(radius)) + 2
    xmin = max(int(np.floor(min(x0, x1))) - pad, 0)
    xmax = min(int(np.ceil(max(x0, x1))) + pad + 1, shape[1])
    ymin = max(int(np.floor(min(y0, y1))) - pad, 0)
    ymax = min(int(np.ceil(max(y0, y1))) + pad + 1, shape[0])
    if xmin >= xmax or ymin >= ymax:
        return mask  # entirely off-frame

    yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
    dx, dy = x1 - x0, y1 - y0
    seg2 = dx * dx + dy * dy
    if seg2 == 0:
        dist2 = (xx - x0) ** 2 + (yy - y0) ** 2
    else:
        t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / seg2, 0.0, 1.0)
        dist2 = (xx - (x0 + t * dx)) ** 2 + (yy - (y0 + t * dy)) ** 2
    mask[ymin:ymax, xmin:xmax] = dist2 <= radius * radius
    return mask


def track_zone(shape, track_xy: np.ndarray, radius: float) -> np.ndarray:
    """Union of disks around every per-frame target position (for reporting
    template holes that sit on a target's own path)."""
    zone = np.zeros(shape, dtype=bool)
    for x, y in track_xy:
        zone |= capsule_mask(shape, (x, y), (x, y), radius)
    return zone


def star_chi(diff: np.ndarray, frame: np.ndarray, stamps_xy: np.ndarray,
             meta: FrameMeta) -> float:
    """Median noise-normalized residual RMS in boxes around the stamp stars:
    ~1 means the stars subtracted down to the noise."""
    half = max(3, int(np.ceil(1.5 * meta.fwhm)))
    ny, nx = diff.shape
    chis = []
    for x, y in stamps_xy:
        xi, yi = int(round(x)), int(round(y))
        if not (half <= xi < nx - half and half <= yi < ny - half):
            continue
        d = diff[yi - half: yi + half + 1, xi - half: xi + half + 1]
        f = frame[yi - half: yi + half + 1, xi - half: xi + half + 1]
        good = np.isfinite(d) & np.isfinite(f)
        if good.sum() < 5:
            continue
        sigma = np.sqrt(meta.bkg_rms ** 2 + np.clip(f[good], 0.0, None) / meta.gain)
        chis.append(float(np.sqrt(np.mean((d[good] / sigma) ** 2))))
    return float(np.median(chis)) if chis else np.nan


# -- helpers -----------------------------------------------------------------


def _norm_xy(x, y, nx: int, ny: int):
    """Map pixel coords to [-1, 1] so the spatial polynomials stay conditioned."""
    return 2.0 * np.asarray(x) / nx - 1.0, 2.0 * np.asarray(y) / ny - 1.0


def make_bases(size: int, sigmas, orders) -> np.ndarray:
    """Gaussian x polynomial kernel basis images, shape (nbasis, size, size)."""
    hw = size // 2
    v, u = np.mgrid[-hw: hw + 1, -hw: hw + 1].astype(float)
    bases = []
    for sigma, order in zip(sigmas, orders):
        g = np.exp(-(u ** 2 + v ** 2) / (2.0 * sigma ** 2))
        g /= g.sum()
        for p, q in poly_terms(order):
            bases.append(g * u ** p * v ** q)
    return np.array(bases)


def poly_terms(order: int) -> list[tuple[int, int]]:
    return [(p, q) for p in range(order + 1) for q in range(order + 1 - p)]
