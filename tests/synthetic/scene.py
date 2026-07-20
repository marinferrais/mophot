"""Synthetic night generator.

Renders FITS frames with a valid TAN WCS, field stars fixed on the sky,
per-frame transparency variations, and injected targets with known truth:

* a **moving target** on a linear track with an optional sinusoidal
  lightcurve (the asteroid);
* optionally a **variable star** among the field stars (a fixed target);
* optionally a **drifting field** (non-sidereal tracking): the WCS
  reference pixel shifts every frame, so stars sweep through the detector
  while anything at fixed pixel position stays put — the regime that forces
  the detect/chained calibration paths.

``scene_catalog`` turns the injected star truth into a photometric
reference catalog with a known zero point, so the catalog-calibrated
methods can be tested offline against absolute truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

PIXEL_SCALE = 1.0 / 3600.0     # deg/px (1 arcsec/px)
GAIN = 1.1                     # e-/ADU, matches the I40 registry entry
COMA_NUCLEUS_FRAC = 0.25       # fraction of a coma target's light in the nucleus


@dataclass
class SceneTruth:
    """What was injected — the reference for recovery assertions."""

    files: list
    jd_mid: np.ndarray            # (n_frames,) mid-exposure JD
    wcs: WCS                      # frame-0 WCS
    shape: tuple
    exptime: float
    star_xy: np.ndarray           # (n_stars, 2) frame-0 pixel positions
    star_radec: np.ndarray        # (n_stars, 2) deg (fixed on the sky)
    star_flux: np.ndarray         # (n_stars,) base flux (ADU)
    transparency: np.ndarray      # (n_frames,) multiplicative
    target_xy: np.ndarray         # (n_frames, 2) moving-target pixel track
    target_flux: np.ndarray       # (n_frames,) injected target flux (ADU)
    target_radec: np.ndarray      # (n_frames, 2) deg
    variable_index: int | None    # which star is the variable (None if none)
    variable_flux: np.ndarray | None   # (n_frames,) its injected flux
    variable_radec: tuple | None  # (ra, dec) deg
    fwhm_px: float
    background: float
    field_drift_step: tuple = (0.0, 0.0)   # star pixel drift per frame
    extras: dict = field(default_factory=dict)

    def target_mag_rel(self) -> np.ndarray:
        """Injected relative magnitude of the moving target (median 0)."""
        m = -2.5 * np.log10(self.target_flux)
        return m - np.median(m)

    def variable_mag_rel(self) -> np.ndarray:
        m = -2.5 * np.log10(self.variable_flux)
        return m - np.median(m)

    def target_mag_abs(self, zp: float) -> np.ndarray:
        """Injected apparent magnitude on a catalog system with ``zp``
        (matches :func:`scene_catalog` built with the same ``zp``)."""
        return zp - 2.5 * np.log10(self.target_flux)


def _gaussian(shape, x0, y0, total_flux, sigma):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    peak = total_flux / (2 * np.pi * sigma ** 2)
    return peak * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))


def _make_wcs(shape, crpix_offset=(0.0, 0.0)):
    ny, nx = shape
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [nx / 2.0 + crpix_offset[0], ny / 2.0 + crpix_offset[1]]
    wcs.wcs.cdelt = [-PIXEL_SCALE, PIXEL_SCALE]
    return wcs


def make_night(
    data_dir,
    n_frames=8,
    shape=(120, 120),
    n_stars=12,
    seed=0,
    fwhm_px=2.4,
    background=200.0,
    read_noise_adu=3.0,
    exptime=60.0,
    cadence_s=180.0,
    target_flux=4.0e4,
    target_amp=0.0,              # sinusoidal fractional amplitude of the target
    target_period_frames=6.0,
    target_start=(20.0, 25.0),
    target_step=(1.6, 0.9),      # px/frame relative to frame 0 (sky motion)
    variable_star=False,
    variable_amp=0.10,
    variable_period_frames=5.0,
    encounter_frame=None,        # place a star ON the track at this frame index
    encounter_flux=6.0e4,        # (may be fractional); the subtract-step case
    seeing_amp=0.0,              # per-frame FWHM variation (fraction; comet case)
    coma_sigma_px=None,          # extended coma width -> target is not a point source
    bright_flux=None,            # override star 0's flux (a saturated comp;
                                 # do not combine with variable_star)
    trail_substeps=1,            # > 1 -> render the target as a real trail
                                 # (PSF sub-steps over the open-shutter motion)
    star_trail_substeps=1,       # > 1 -> non-sidereal tracking: STARS trail
                                 # (along -target motion), the target is round
    transparency_amp=0.05,       # per-frame throughput variations
    field_drift_step=(0.0, 0.0),  # px/frame star drift (non-sidereal tracking)
    object_name="1997 NC1",
    telescope="TRAPPIST",        # registry alias -> I40
    filter_name="R",
) -> SceneTruth:
    """Write a synthetic night of FITS frames; returns the injected truth."""
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = shape
    sigma = fwhm_px / 2.355
    drift = np.asarray(field_drift_step, dtype=float)
    base_wcs = _make_wcs(shape)

    # target track defined in frame-0 pixels -> RA/Dec (its sky motion)
    tgt0 = np.asarray(target_start, dtype=float)
    step = np.asarray(target_step, dtype=float)
    track0 = tgt0[None, :] + step[None, :] * np.arange(n_frames)[:, None]
    sky_t = base_wcs.pixel_to_world(track0[:, 0], track0[:, 1])
    target_radec = np.column_stack([sky_t.ra.deg, sky_t.dec.deg])

    # field stars fixed on the sky; base pixels drawn over the swept area so
    # a drifting field keeps a usable star density in every frame
    margin = 14.0
    total = drift * (n_frames - 1)
    x_lo = margin - max(total[0], 0.0)
    x_hi = nx - margin - min(total[0], 0.0)
    y_lo = margin - max(total[1], 0.0)
    y_hi = ny - margin - min(total[1], 0.0)
    min_sep = 7.0 * fwhm_px
    placed: list = []
    attempts = 0
    while len(placed) < n_stars:
        attempts += 1
        if attempts > 40000:
            raise RuntimeError("scene too crowded: cannot place separated stars")
        cand = np.array([rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)])
        # keep clear of the target's per-frame positions (in each frame's pixels)
        tgt_px = track0 + drift[None, :] * np.arange(n_frames)[:, None]
        star_px = cand[None, :] + drift[None, :] * np.arange(n_frames)[:, None]
        if np.min(np.hypot(*(tgt_px - star_px).T)) < 6 * fwhm_px:
            continue
        if placed and np.min(np.hypot(*(np.array(placed) - cand).T)) < min_sep:
            continue
        placed.append(cand)
    extras = {}
    if encounter_frame is not None:
        # a field star exactly where the target will be at ``encounter_frame``
        placed.append(tgt0 + step * float(encounter_frame))
        extras["encounter_star"] = len(placed) - 1
        extras["encounter_frame"] = float(encounter_frame)
    star_xy = np.array(placed)
    sky_s = base_wcs.pixel_to_world(star_xy[:, 0], star_xy[:, 1])
    star_radec = np.column_stack([sky_s.ra.deg, sky_s.dec.deg])
    star_flux = rng.uniform(2.0e4, 3.0e5, len(placed))
    if encounter_frame is not None:
        star_flux[-1] = encounter_flux
    if bright_flux is not None:
        star_flux[0] = bright_flux

    phase = 2 * np.pi * np.arange(n_frames)
    transparency = 1.0 + transparency_amp * np.sin(phase / n_frames * 3.0) \
        + rng.normal(0, transparency_amp / 5, n_frames)
    # per-frame seeing: one smooth cycle about the nominal FWHM. Nothing writes
    # a FWHM header, so ingest MEASURES this from the stars — an FWHM-scaled
    # aperture then breathes with it, a fixed-arcsec one does not.
    sigma_series = sigma * (1.0 + seeing_amp * np.sin(
        2 * np.pi * np.arange(n_frames) / max(n_frames - 1, 1)))
    tflux = target_flux * (1.0 + target_amp * np.sin(phase / target_period_frames))
    vflux = None
    if variable_star:
        vflux = star_flux[0] * (1.0 + variable_amp * np.sin(phase / variable_period_frames))

    jd0 = 2460500.5
    jd_mid = jd0 + (np.arange(n_frames) * cadence_s) / 86400.0
    files = []
    target_xy = np.empty((n_frames, 2))
    for i in range(n_frames):
        wcs_i = _make_wcs(shape, crpix_offset=tuple(i * drift))
        sx, sy = wcs_i.world_to_pixel(sky_s)
        tx, ty = (float(v) for v in wcs_i.world_to_pixel(sky_t[i]))
        target_xy[i] = (tx, ty)

        sig_i = float(sigma_series[i])
        img = np.full(shape, background, dtype=float)
        # non-sidereal tracking: the mount follows the target, so the STARS
        # trail by the target's open-shutter sky motion, in the opposite sense
        star_vec = (-step * (exptime / cadence_s)
                    if star_trail_substeps > 1 else None)
        star_fsub = ((np.arange(star_trail_substeps) + 0.5) / star_trail_substeps
                     - 0.5)
        for k in range(len(star_flux)):
            flux_k = vflux[i] if (variable_star and k == 0) else star_flux[k]
            if star_vec is not None:
                for fsub in star_fsub:
                    img += transparency[i] * _gaussian(
                        shape, sx[k] + star_vec[0] * fsub,
                        sy[k] + star_vec[1] * fsub,
                        flux_k / star_trail_substeps, sig_i)
            else:
                img += transparency[i] * _gaussian(
                    shape, sx[k], sy[k], flux_k, sig_i)
        if coma_sigma_px:
            # nucleus (point, seeing-limited) + coma (broad, seeing added in
            # quadrature): flux enclosed within R depends on R, so an aperture
            # that grows with the seeing captures a seeing-dependent fraction
            coma_sig = float(np.hypot(coma_sigma_px, sig_i))
            img += transparency[i] * _gaussian(
                shape, tx, ty, tflux[i] * COMA_NUCLEUS_FRAC, sig_i)
            img += transparency[i] * _gaussian(
                shape, tx, ty, tflux[i] * (1.0 - COMA_NUCLEUS_FRAC), coma_sig)
        elif trail_substeps and trail_substeps > 1:
            # a real trail: the sky rate over the open-shutter fraction of
            # the cadence, sampled at sub-step midpoints (continuum limit)
            vec = step * (exptime / cadence_s)
            for fsub in (np.arange(trail_substeps) + 0.5) / trail_substeps - 0.5:
                img += transparency[i] * _gaussian(
                    shape, tx + vec[0] * fsub, ty + vec[1] * fsub,
                    tflux[i] / trail_substeps, sig_i)
        else:
            img += transparency[i] * _gaussian(shape, tx, ty, tflux[i], sig_i)
        img += rng.normal(0, read_noise_adu, size=shape)
        img += rng.normal(0, np.sqrt(background / GAIN), size=shape)  # sky noise

        header = wcs_i.to_header()
        start = Time(jd_mid[i] - 0.5 * exptime / 86400.0, format="jd")
        header["DATE-OBS"] = start.isot
        header["EXPTIME"] = exptime
        header["FILTER"] = filter_name
        header["OBJECT"] = object_name
        header["TELESCOP"] = telescope
        header["GAIN"] = GAIN
        header["AIRMASS"] = 1.2 + 0.02 * i
        path = data_dir / f"synt_{i:04d}.fits"
        fits.PrimaryHDU(img.astype(np.float32), header=header).writeto(
            path, overwrite=True)
        files.append(path)

    var_radec = None
    if variable_star:
        var_radec = (float(star_radec[0, 0]), float(star_radec[0, 1]))

    return SceneTruth(
        files=files, jd_mid=jd_mid, wcs=base_wcs, shape=shape, exptime=exptime,
        star_xy=star_xy, star_radec=star_radec, star_flux=star_flux,
        transparency=transparency,
        target_xy=target_xy, target_flux=tflux, target_radec=target_radec,
        variable_index=0 if variable_star else None, variable_flux=vflux,
        variable_radec=var_radec, fwhm_px=fwhm_px, background=background,
        field_drift_step=tuple(drift), extras=extras,
    )


def write_positions_file(truth: SceneTruth, path) -> None:
    """The moving target's (jd, ra, dec) track as an ECSV for provider='file'."""
    from astropy.table import Table

    Table({
        "jd": truth.jd_mid,
        "ra": truth.target_radec[:, 0],
        "dec": truth.target_radec[:, 1],
    }).write(path, format="ascii.ecsv", overwrite=True)


def scene_catalog(truth: SceneTruth, zp: float = 25.0, band: str = "R",
                  mag_err: float = 0.01, color: float = 0.44):
    """A reference catalog of the injected stars with a known zero point.

    ``mag = zp - 2.5 log10(base flux)``, so a perfect calibration recovers
    ``truth.target_mag_abs(zp)`` for the target. The variable star is *in*
    the catalog (as in real life) — the ZP sigma-clip has to handle it.
    """
    from astropy.table import Table

    out = Table({
        "ra": truth.star_radec[:, 0],
        "dec": truth.star_radec[:, 1],
        "mag": zp - 2.5 * np.log10(truth.star_flux),
        "mag_err": np.full(len(truth.star_flux), mag_err),
        "color": np.full(len(truth.star_flux), color),
    })
    out.meta["catalog"] = "SyntheticTruth"
    out.meta["band"] = band
    return out
