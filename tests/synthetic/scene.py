"""Synthetic night generator (DESIGN.md §14).

Renders FITS frames with a valid TAN WCS, fixed field stars, per-frame
transparency variations, and injected targets with known truth:

* a **moving target** on a linear pixel track with an optional sinusoidal
  lightcurve (the asteroid);
* optionally a **variable star** among the field stars (a fixed target).

The pipeline must recover the injected curves within the reported errors —
this module is the ground truth every end-to-end test compares against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

PIXEL_SCALE = 1.0 / 3600.0     # deg/px (1 arcsec/px)
GAIN = 1.1                     # e-/ADU, matches the I40 registry entry


@dataclass
class SceneTruth:
    """What was injected — the reference for recovery assertions."""

    files: list
    jd_mid: np.ndarray            # (n_frames,) mid-exposure JD
    wcs: WCS
    shape: tuple
    exptime: float
    star_xy: np.ndarray           # (n_stars, 2) pixel positions (tracked field)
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
    extras: dict = field(default_factory=dict)

    def target_mag_rel(self) -> np.ndarray:
        """Injected relative magnitude of the moving target (median 0)."""
        m = -2.5 * np.log10(self.target_flux)
        return m - np.median(m)

    def variable_mag_rel(self) -> np.ndarray:
        m = -2.5 * np.log10(self.variable_flux)
        return m - np.median(m)


def _gaussian(shape, x0, y0, total_flux, sigma):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    peak = total_flux / (2 * np.pi * sigma ** 2)
    return peak * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))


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
    target_step=(1.6, 0.9),      # px/frame (≈ moving-target drift)
    variable_star=False,
    variable_amp=0.10,
    variable_period_frames=5.0,
    transparency_amp=0.05,       # per-frame throughput variations
    object_name="1997 NC1",
    telescope="TRAPPIST",        # registry alias -> I40
    filter_name="R",
) -> SceneTruth:
    """Write a synthetic night of FITS frames; returns the injected truth."""
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = shape
    sigma = fwhm_px / 2.355

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [150.0, 20.0]
    wcs.wcs.crpix = [nx / 2.0, ny / 2.0]
    wcs.wcs.cdelt = [-PIXEL_SCALE, PIXEL_SCALE]

    # fixed field stars (tracked field), kept away from the edges, from the
    # moving target's corridor and from each other (no blends by construction)
    margin = 14.0
    tgt0 = np.asarray(target_start, dtype=float)
    step = np.asarray(target_step, dtype=float)
    track = tgt0[None, :] + step[None, :] * np.arange(n_frames)[:, None]
    min_sep = 7.0 * fwhm_px
    placed: list = []
    attempts = 0
    while len(placed) < n_stars:
        attempts += 1
        if attempts > 20000:
            raise RuntimeError("scene too crowded: cannot place separated stars")
        cand = np.array([rng.uniform(margin, nx - margin),
                         rng.uniform(margin, ny - margin)])
        if np.min(np.hypot(*(track - cand).T)) < 6 * fwhm_px:
            continue
        if placed and np.min(np.hypot(*(np.array(placed) - cand).T)) < min_sep:
            continue
        placed.append(cand)
    star_xy = np.array(placed)
    star_flux = rng.uniform(2.0e4, 3.0e5, n_stars)

    phase = 2 * np.pi * np.arange(n_frames)
    transparency = 1.0 + transparency_amp * np.sin(phase / n_frames * 3.0) \
        + rng.normal(0, transparency_amp / 5, n_frames)
    tflux = target_flux * (1.0 + target_amp * np.sin(phase / target_period_frames))
    vflux = None
    if variable_star:
        vflux = star_flux[0] * (1.0 + variable_amp * np.sin(phase / variable_period_frames))

    jd0 = 2460500.5
    jd_mid = jd0 + (np.arange(n_frames) * cadence_s) / 86400.0
    files = []
    for i in range(n_frames):
        img = np.full(shape, background, dtype=float)
        for k in range(n_stars):
            flux_k = vflux[i] if (variable_star and k == 0) else star_flux[k]
            img += transparency[i] * _gaussian(shape, star_xy[k, 0], star_xy[k, 1],
                                               flux_k, sigma)
        img += transparency[i] * _gaussian(shape, track[i, 0], track[i, 1],
                                           tflux[i], sigma)
        img += rng.normal(0, read_noise_adu, size=shape)
        img += rng.normal(0, np.sqrt(background / GAIN), size=shape)  # sky noise

        header = wcs.to_header()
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

    sky = wcs.pixel_to_world(track[:, 0], track[:, 1])
    target_radec = np.column_stack([sky.ra.deg, sky.dec.deg])
    var_radec = None
    if variable_star:
        v = wcs.pixel_to_world(star_xy[0, 0], star_xy[0, 1])
        var_radec = (float(v.ra.deg), float(v.dec.deg))

    return SceneTruth(
        files=files, jd_mid=jd_mid, wcs=wcs, shape=shape, exptime=exptime,
        star_xy=star_xy, star_flux=star_flux, transparency=transparency,
        target_xy=track, target_flux=tflux, target_radec=target_radec,
        variable_index=0 if variable_star else None, variable_flux=vflux,
        variable_radec=var_radec, fwhm_px=fwhm_px, background=background,
    )


def write_positions_file(truth: SceneTruth, path) -> None:
    """The moving target's (jd, ra, dec) track as an ECSV for provider='file'."""
    from astropy.table import Table

    Table({
        "jd": truth.jd_mid,
        "ra": truth.target_radec[:, 0],
        "dec": truth.target_radec[:, 1],
    }).write(path, format="ascii.ecsv", overwrite=True)
