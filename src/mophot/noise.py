"""Photometric noise model (Phase 2).

Port of ``phot_diff.noise``: CCD noise model (source + sky + read noise +
dark) + scintillation, variability index, empirical error rescaling and
Pont-style red-noise beta (DESIGN.md §13).

Pure library: no file access, no imports from ``steps``/``store``/``cli``.
"""

from __future__ import annotations
