"""Step 6 — report: run summary, diagnostic plots, the frame video.

Phase 1 stub: writes ``report/summary.txt`` from the manifest (the
``summary_lines()`` equivalent). Phase 5 adds the plots and the video,
rendered exclusively from the persisted tables (DESIGN.md §4.6); the
``--no-plots`` / ``--no-video`` run flags are already carried on the
context for it.
"""

from __future__ import annotations

from ..logs import logger
from ..store import summary_lines
from .base import Context

NAME = "report"
NEEDS = ("lightcurve",)
PRODUCTS = ("report/summary.txt",)
SECTIONS = ("report",)

log = logger.getChild(NAME)


def run(ctx: Context) -> dict:
    manifest = ctx.store.load_manifest()
    lines = summary_lines(manifest, ctx.store.work_dir)
    path = ctx.store.prepare("report/summary.txt")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("summary written to %s (plots and video land in Phase 5)", path)
    return {"n_summary_lines": len(lines)}
