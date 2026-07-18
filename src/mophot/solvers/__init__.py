"""Method matrix solvers.

The four user-facing methods are combinations of two orthogonal choices: comparison model (Broeg ensemble / per-frame catalog / all
persistent stars) x absolute anchor (none / single ZP / per-frame ZP).
Each solver is a small class consuming the calibrate-step tables through
one narrow ``solve(tables) -> curve`` protocol.
"""

from __future__ import annotations
