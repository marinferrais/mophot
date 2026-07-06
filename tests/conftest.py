"""Shared fixtures: a toy night (tiny FITS frames + minimal config)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits


@pytest.fixture
def toy_night(tmp_path):
    """Three tiny FITS frames and a minimal night.toml; returns the config path.

    The Phase 3 synthetic scene generator (DESIGN.md §14) replaces the blank
    frames; for the skeleton the pipeline only needs files that exist.
    """
    data = tmp_path / "data"
    data.mkdir()
    for i in range(3):
        hdu = fits.PrimaryHDU(np.zeros((16, 16), dtype=np.float32))
        hdu.header["OBJECT"] = "1997 NC1"
        hdu.header["DATE-OBS"] = f"2026-06-25T0{i}:10:00"
        hdu.header["EXPTIME"] = 30.0
        hdu.header["FILTER"] = "R"
        hdu.writeto(data / f"toy_{i:04d}.fits")

    config = tmp_path / "night.toml"
    config.write_text(
        "[paths]\n"
        f"files = '{(data / 'toy_*.fits').as_posix()}'\n"
        'work_dir = "work"\n'
        "\n"
        "[target]\n"
        'id = "1997 NC1"\n',
        encoding="utf-8",
    )
    return config


@pytest.fixture
def work_dir(toy_night):
    return toy_night.parent / "work"
