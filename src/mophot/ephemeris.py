"""Target track providers: Horizons (cached), user file, fixed (Phase 2).

Port of ``phot_diff.ephemeris`` (chunked Horizons queries, target and
observatory resolution) plus an on-disk cache under ``calib/cache/`` so
re-runs are offline (DESIGN.md §4.2, §12.1).
"""

from __future__ import annotations
