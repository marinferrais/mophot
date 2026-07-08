"""Comet aperture strategy (§12.2): a fixed on-sky ladder that does not
breathe with the seeing, and a forced reported aperture instead of the
scatter-minimising search."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mophot.config import PhotometryConfig
from mophot.phot.detect import annulus_radii
from mophot.solvers.base import aperture_mask, min_aperture_mask
from mophot.steps.photometry import _ladder, ladder_px, reference_aperture


def _cfg(**phot):
    return SimpleNamespace(photometry=PhotometryConfig(**phot))


def test_arcsec_ladder_converts_with_pixscale():
    cfg = _cfg(fixed_aperture_arcsec=[2.0, 4.0, 8.0])
    # a single frame: arcsec / (arcsec/px) = px; seeing (fwhm) is irrelevant
    radii, fixed = _ladder(cfg, fwhm=3.0, pixscale=0.5)
    assert fixed
    np.testing.assert_allclose(radii, [4.0, 8.0, 16.0])

    # per-frame: each column uses that frame's pixel scale, not its FWHM
    fwhm = np.array([2.0, 6.0])
    pixscale = np.array([0.5, 1.0])
    rp = ladder_px(cfg, fwhm, pixscale)
    assert rp.shape == (3, 2)
    np.testing.assert_allclose(rp[:, 0], [4.0, 8.0, 16.0])   # 0.5"/px
    np.testing.assert_allclose(rp[:, 1], [2.0, 4.0, 8.0])    # 1.0"/px
    assert reference_aperture(cfg) == 1                       # middle rung


def test_arcsec_ladder_is_seeing_independent():
    """The whole point: the pixel radius is fixed by the plate scale, so it
    does not change when the seeing (FWHM) does."""
    cfg = _cfg(fixed_aperture_arcsec=[10.0])
    good = _ladder(cfg, fwhm=2.0, pixscale=1.0)[0]
    bad_seeing = _ladder(cfg, fwhm=6.0, pixscale=1.0)[0]
    np.testing.assert_allclose(good, bad_seeing)
    np.testing.assert_allclose(good, [10.0])


def test_fwhm_and_pixel_ladders_unchanged():
    # the two existing ladder kinds keep their behaviour and precedence
    fwhm = np.array([2.0, 4.0])
    pixscale = np.array([1.0, 1.0])
    px = _cfg(fixed_aperture_px=[3.0, 6.0])
    np.testing.assert_allclose(ladder_px(px, fwhm, pixscale),
                               [[3.0, 3.0], [6.0, 6.0]])
    rel = _cfg()  # default relative_radii
    rl = ladder_px(rel, fwhm, pixscale)
    assert rl.shape == (30, 2)
    np.testing.assert_allclose(rl[:, 1] / rl[:, 0], 2.0)   # scales with FWHM


def test_forced_aperture_mask_is_one_hot():
    radii_px = np.tile(np.array([2.0, 4.0, 6.0, 8.0])[:, None], (1, 5))
    m = aperture_mask(radii_px, min_aperture_px=0.0, forced_ap=2)
    assert m.tolist() == [False, False, True, False]
    # unforced -> the plain min-aperture floor behaviour
    m2 = aperture_mask(radii_px, min_aperture_px=5.0, forced_ap=None)
    np.testing.assert_array_equal(m2, min_aperture_mask(radii_px, 5.0))


def test_annulus_guard_for_wide_aperture():
    # a wide comet aperture beyond annulus_out*fwhm still gets a real annulus
    r_in, r_out = annulus_radii(np.array([30.0]), annulus_out_fwhm=8.0, fwhm=3.0)
    assert r_in == pytest.approx(30.0)
    assert r_out >= r_in + 3.0 * 3.0            # kept 3 FWHM of width
    # the ordinary ladder is untouched: r_out is still annulus_out * fwhm
    r_in2, r_out2 = annulus_radii(np.array([5.0]), annulus_out_fwhm=8.0, fwhm=3.0)
    assert r_in2 == pytest.approx(15.0)         # 5 FWHM floor
    assert r_out2 == pytest.approx(24.0)        # 8 FWHM, unchanged
