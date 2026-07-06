"""Pure measurement library (Phases 2-3).

- ``detect``: source detection, FWHM, ellipticity;
- ``apertures``: circle + capsule (stadium) ladders, masked-annulus sky
  (port of ``phot_diff.trail``);
- ``forced``: forced target photometry at the track position.

Pure library: import-safe, side-effect-free functions on arrays; no imports
from ``steps``/``store``/``cli``, no file access (DESIGN.md §11).
"""

from __future__ import annotations
