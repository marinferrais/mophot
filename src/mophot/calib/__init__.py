"""Pure calibration library (Phases 2 and 4).

- ``catalogs``: catalog providers + band transforms (port of ``phot_diff.catalog``);
- ``zeropoint``: weighted/robust ZP fits (port of ``phot_diff.zeropoint``);
- ``ensemble``: comparison-star selection, variability rejection, Broeg weights;
- ``ubercal``: chained self-calibration.

Pure library: no imports from ``steps``/``store``/``cli``, no file access
(DESIGN.md §11).
"""

from __future__ import annotations
