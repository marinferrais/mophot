"""Observatory/instrument registry (Phase 2).

Port of ``phot_diff.observatories`` + ``data/observatories.toml``: bundled
defaults merged with a user override file (flag / env / ``~/.config``),
header-alias resolution, filter -> band mapping, detector constants, and
per-observatory config defaults targeting the sectioned run config
(DESIGN.md §8), with precedence: explicit user value > per-observatory >
global > built-in.
"""

from __future__ import annotations
