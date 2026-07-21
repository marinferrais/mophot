"""The movie's aperture overlay follows the recorded aperture_kind, not the
ephemeris trail (they disagree for a round, target-tracked object)."""

from __future__ import annotations

from mophot.viz.video import _is_capsule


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
