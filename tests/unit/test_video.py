"""The movie's aperture overlay follows the recorded aperture_kind, not the
ephemeris trail (they disagree for a round, target-tracked object)."""

from __future__ import annotations

import numpy as np

from mophot.viz.video import _annulus_px, _cutout_panel, _is_capsule


def test_aperture_kind_overrides_the_ephemeris_trail():
    trailed_row = {"trail_px": 5.0}          # ephemeris says the object trails

    # a target-tracked (round) object: photometry chose a circle -> circle,
    # even though the ephemeris trail is long (the reported bug)
    ap = {("f.fits", "NEA"): "circle"}
    assert _is_capsule("f.fits", "NEA", trailed_row, ap) is False

    # a sidereal (trailed) object: photometry chose a capsule -> capsule
    ap = {("f.fits", "NEA"): "capsule"}
    assert _is_capsule("f.fits", "NEA", trailed_row, ap) is True


def test_falls_back_to_ephemeris_without_the_table():
    trailed = {"trail_px": 5.0}
    round_ = {"trail_px": 0.2}
    # no targets table (old work dir) -> the pre-aperture_kind behaviour
    assert _is_capsule("f.fits", "NEA", trailed, None) is True
    assert _is_capsule("f.fits", "NEA", round_, None) is False
    # a target missing from the table also falls back
    assert _is_capsule("f.fits", "NEA", trailed, {("g.fits", "NEA"): "circle"}) \
        is True


def test_cutout_annulus_geometry_matches_photometry():
    """The overlay radii reproduce detect.annulus_radii (circle) and the
    stadium annulus of apertures.stadium_photometry (capsule)."""
    fwhm, max_r, out = 4.0, 6.0, 8.0

    # circle: inner is max(widest aperture, 5*fwhm); outer keeps >=3*fwhm width
    r_in, r_out = _annulus_px(max_r, fwhm, out, is_capsule=False)
    assert r_in == max(max_r, 5 * fwhm)                 # 20.0
    assert r_out == max(out * fwhm, r_in + 3 * fwhm)    # 32.0
    assert r_in < r_out

    # capsule: the inner edge is the widest cap radius itself
    c_in, c_out = _annulus_px(max_r, fwhm, out, is_capsule=True)
    assert c_in == max_r                                # 6.0
    assert c_out == max(out * fwhm, max_r + 3 * fwhm)   # 32.0
    assert c_in < c_out


def test_cutout_draws_comp_capsules_when_field_trailed():
    """The cutout draws comparison stars as capsules when the field trailed
    (comp_vec given), matching how they were measured, and as circles when it
    did not."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    data = np.full((80, 80), 100.0)
    row = {"x": 40.0, "y": 40.0, "x_refined": 40.0, "y_refined": 40.0,
           "refined": True, "x0": 35.0, "y0": 40.0, "x1": 45.0, "y1": 40.0}
    comps = np.array([[30.0, 45.0], [50.0, 35.0]])      # both inside the window

    fig, ax = plt.subplots()
    _cutout_panel(ax, data, row, 4.0, 3.0, "C0", "t", False,
                  comps_xy=comps, comp_vec=(5.0, 0.0))
    assert sum(isinstance(p, Polygon) for p in ax.patches) == 2   # capsule comps
    plt.close(fig)

    fig, ax = plt.subplots()
    _cutout_panel(ax, data, row, 4.0, 3.0, "C0", "t", False, comps_xy=comps)
    # round target aperture + two circular comps, no capsule polygons
    assert sum(isinstance(p, Polygon) for p in ax.patches) == 0
    assert sum(isinstance(p, Circle) for p in ax.patches) == 3
    plt.close(fig)
