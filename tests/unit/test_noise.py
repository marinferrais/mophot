"""Noise model: CCD equation, scintillation, variability index, red noise."""

from __future__ import annotations

import numpy as np
import pytest

from mophot.noise import (
    NoiseParams,
    ccd_relative_variance,
    comparison_variability_index,
    differential_error_budget,
    noise_ratio,
    point_to_point_scatter,
    red_noise_beta,
    robust_point_to_point_scatter,
    scintillation_rms,
)

PARAMS = NoiseParams(gain=1.1, read_noise=12.0, diameter_cm=60.0,
                     elevation_m=2400.0, dark_current=0.0)


def test_ccd_relative_variance_matches_hand_calculation():
    flux, sky, n_pix, n_ann = 1e5, 100.0, 50.0, 500.0
    g, rn = PARAMS.gain, PARAMS.read_noise
    source_e = g * flux
    back = n_pix * (1 + n_pix / n_ann) * (g * sky + rn ** 2)
    expected = (source_e + back) / source_e ** 2
    got = ccd_relative_variance(flux, n_pix, n_ann, sky, PARAMS)
    assert got == pytest.approx(expected)


def test_ccd_variance_shrinks_with_flux():
    v_faint = ccd_relative_variance(1e3, 50.0, 500.0, 100.0, PARAMS)
    v_bright = ccd_relative_variance(1e6, 50.0, 500.0, 100.0, PARAMS)
    assert v_bright < v_faint
    # bright limit approaches pure shot noise 1/(g F)
    assert v_bright == pytest.approx(1.0 / (PARAMS.gain * 1e6), rel=0.05)


def test_scintillation():
    x = np.array([1.0, 2.0])
    s = scintillation_rms(60.0, x, 2400.0, 30.0)
    assert s.shape == (2,)
    assert np.all(s > 0)
    assert s[1] / s[0] == pytest.approx(2.0 ** 1.75)      # airmass^1.75
    # longer exposures average scintillation down as 1/sqrt(t)
    s2 = scintillation_rms(60.0, x, 2400.0, 120.0)
    assert s2[0] / s[0] == pytest.approx(0.5)
    # unknown aperture -> zero (term skipped)
    assert np.all(scintillation_rms(None, x, 2400.0, 30.0) == 0.0)


def test_point_to_point_scatter():
    rng = np.random.default_rng(1)
    flux = 1.0 + rng.normal(0, 0.01, size=2000)
    assert point_to_point_scatter(flux) == pytest.approx(0.01, rel=0.1)
    assert np.isnan(point_to_point_scatter([1.0, 2.0]))


def test_robust_point_to_point_scatter_ignores_a_few_bad_frames():
    rng = np.random.default_rng(3)
    mag = rng.normal(0, 0.01, size=300)
    assert robust_point_to_point_scatter(mag) == pytest.approx(0.01, rel=0.1)
    mag[::50] += 0.5                      # six bad frames
    assert point_to_point_scatter(mag) > 0.05
    assert robust_point_to_point_scatter(mag) == pytest.approx(0.01, rel=0.15)
    assert np.isnan(robust_point_to_point_scatter([1.0, 2.0]))


def test_noise_ratio_is_the_factor_to_rescale_the_errors_by():
    rng = np.random.default_rng(4)
    # thin cloud over the last third: the predicted errors follow it
    sigma = np.where(np.arange(300) < 200, 0.01, 0.04)
    mag = rng.normal(0, sigma)
    assert noise_ratio(mag, sigma) == pytest.approx(1.0, rel=0.1)
    assert noise_ratio(mag, sigma / 2) == pytest.approx(2.0, rel=0.1)
    # the whole-night std over the median error is set by the cloudy part
    assert point_to_point_scatter(mag) / np.median(sigma) > 2.0
    # a few bad frames and a jump across a gap stay outliers
    bad = mag.copy()
    bad[::50] += 0.5
    bad[150:] += 0.3
    assert noise_ratio(bad, sigma) == pytest.approx(1.0, rel=0.15)
    # points without a usable error are skipped; too few left -> NaN
    err = sigma.astype(float)
    err[:10], err[10:20] = 0.0, np.nan
    assert noise_ratio(mag, err) == pytest.approx(1.0, rel=0.1)
    assert np.isnan(noise_ratio([0.0, 0.1, 0.2], [0.01, 0.0, 0.01]))


def test_variability_index_flags_the_variable_comp():
    rng = np.random.default_rng(2)
    n_time, n_comp = 300, 12
    base = np.full((n_time, n_comp), 5e4)
    noise_level = 0.004
    flux = base * (1 + rng.normal(0, noise_level, size=base.shape))
    # comp 3 is a variable star: add a slow 3% sinusoid
    flux[:, 3] *= 1 + 0.03 * np.sin(np.linspace(0, 4 * np.pi, n_time))
    sky = np.full_like(flux, 50.0)
    n_pix = np.full(n_time, 80.0)
    n_ann = np.full(n_time, 600.0)
    scint = np.zeros(n_time)

    index = comparison_variability_index(flux, sky, n_pix, n_ann, scint, PARAMS)
    assert index.shape == (n_comp,)
    stable = np.delete(index, 3)
    assert index[3] > 3 * np.median(stable)
    assert np.median(stable) < 2.0


def test_red_noise_beta_white_vs_correlated():
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 0.2, 400)                # one night, days
    white = rng.normal(0, 0.01, size=t.size)
    mask = np.ones(t.size, dtype=bool)
    beta_w, sig_w = red_noise_beta(t, 1.0 + white, mask, bin_size=0.005, window=0.05)
    assert beta_w == pytest.approx(1.0, abs=0.5)

    # inject correlated noise on ~the bin timescale
    red = 0.02 * np.sin(2 * np.pi * t / 0.012)
    beta_r, sig_r = red_noise_beta(t, 1.0 + white + red, mask,
                                   bin_size=0.005, window=0.05)
    assert beta_r > beta_w + 0.5
    assert sig_r > sig_w
    # degenerate input
    assert red_noise_beta(t[:4], white[:4], np.ones(4, bool), 0.005, 0.05) == (1.0, 0.0)


def test_differential_error_budget():
    n_time, n_comp = 100, 8
    target_flux = np.full(n_time, 2e4)
    target_sky = np.full(n_time, 80.0)
    comp_flux = np.full((n_comp, n_time), 1e5)
    comp_sky = np.full((n_comp, n_time), 80.0)
    weights = np.ones(n_comp)
    n_pix = np.full(n_time, 60.0)
    n_ann = np.full(n_time, 500.0)
    scint = np.full(n_time, 0.001)

    rel, terms = differential_error_budget(
        target_flux, target_sky, comp_flux, comp_sky, weights,
        n_pix, n_ann, scint, PARAMS,
    )
    assert rel.shape == (n_time,)
    # total is the quadrature sum of the terms
    total = terms["target"] + terms["ensemble"] + terms["scint"]
    assert rel ** 2 == pytest.approx(total)
    # the faint target dominates over the bright 8-star ensemble
    assert np.all(terms["target"] > terms["ensemble"])
    # ensemble term averages down vs a single comp of the same brightness
    single = ccd_relative_variance(1e5, 60.0, 500.0, 80.0, PARAMS)
    assert terms["ensemble"][0] == pytest.approx(single / n_comp)
    # bad weights are ignored, not propagated
    w2 = weights.copy()
    w2[0] = np.nan
    w2[1] = -5.0
    rel2, terms2 = differential_error_budget(
        target_flux, target_sky, comp_flux, comp_sky, w2,
        n_pix, n_ann, scint, PARAMS,
    )
    assert terms2["ensemble"][0] == pytest.approx(single / (n_comp - 2))
    # all-zero weights -> no ensemble term rather than a division blow-up
    rel3, terms3 = differential_error_budget(
        target_flux, target_sky, comp_flux, comp_sky, np.zeros(n_comp),
        n_pix, n_ann, scint, PARAMS,
    )
    assert np.all(terms3["ensemble"] == 0.0)
