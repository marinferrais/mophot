"""Step protocol and the pipeline runner.

A step declares its ``name``, the steps it ``needs``, the ``products`` it
writes (paths relative to the work dir), the config ``sections`` it consumes
(hashed for staleness) and a ``run(ctx) -> metrics`` function. Steps never
share Python state — the files are the API (DESIGN.md §3).

The runner owns everything a step should not care about: staleness checks,
the log banner, warning capture, timing, and the manifest record.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from .. import __version__
from ..config import Config, config_hash
from ..logs import capture_warnings, logger, step_banner
from ..store import Store, freshness, upstream_hash


class StepError(Exception):
    """A step cannot run (missing inputs, no matching files, bad request)."""


@dataclass(frozen=True)
class Step:
    name: str
    needs: tuple[str, ...]
    # static paths, or a callable(config) -> paths for per-target products
    products: tuple[str, ...] | Callable
    sections: tuple[str, ...]  # config sections hashed for staleness
    run: Callable[["Context"], dict]


def products_of(step: Step, config: Config) -> tuple[str, ...]:
    """A step's product paths for this run (per-target steps depend on the
    configured target list, e.g. ``lightcurves/<slug>.ecsv``)."""
    return tuple(step.products(config)) if callable(step.products) else step.products


@dataclass
class Context:
    """What a step gets: the resolved config and the work-dir store."""

    config: Config
    store: Store
    # run-level options (report step, Phase 5)
    no_plots: bool = False
    no_video: bool = False


def execute(ctx: Context, step: Step, *, force: bool = False) -> str:
    """Run one step if stale (or forced); returns ``"done"`` or ``"fresh"``.

    Records the §9 manifest entry either way a run happens — including on
    failure, so ``status`` and the next ``run`` see what broke.
    """
    from . import STEPS  # runtime import: the registry imports this module

    log = logger.getChild(step.name)
    manifest = ctx.store.load_manifest()

    for need in step.needs:
        rec = manifest["steps"].get(need, {})
        missing = [p for p in products_of(STEPS[need], ctx.config)
                   if not ctx.store.path(p).exists()]
        if rec.get("status") != "done" or missing:
            raise StepError(
                f"step '{step.name}' needs '{need}' "
                f"({'missing ' + missing[0] if missing else 'not done'}) - "
                f"run 'mophot {need} <config>' or 'mophot run <config>' first"
            )

    cfg_hash = config_hash(ctx.config, step.sections)
    up_hash = upstream_hash(manifest, step.needs)
    if not force:
        fresh, reason = freshness(
            ctx.store, manifest,
            name=step.name, needs=step.needs,
            products=products_of(step, ctx.config), cfg_hash=cfg_hash,
        )
        if fresh:
            log.info("%s: fresh - skipped", step.name)
            return "fresh"
        log.debug("%s: stale (%s)", step.name, reason)

    step_banner(step.name, __version__, cfg_hash)
    started = _now()
    t0 = time.perf_counter()
    with capture_warnings() as warnings:
        try:
            metrics = step.run(ctx) or {}
        except Exception as exc:
            ctx.store.update_step(step.name, {
                "status": "failed",
                "started": started,
                "finished": _now(),
                "duration_s": round(time.perf_counter() - t0, 3),
                "config_hash": cfg_hash,
                "upstream_hash": up_hash,
                "error": str(exc),
                "warnings": list(warnings),
            })
            log.error("%s failed: %s", step.name, exc)
            raise

    duration = round(time.perf_counter() - t0, 3)
    ctx.store.update_step(step.name, {
        "status": "done",
        "started": started,
        "finished": _now(),
        "duration_s": duration,
        "config_hash": cfg_hash,
        "upstream_hash": up_hash,
        "inputs": [p for need in step.needs
                   for p in products_of(STEPS[need], ctx.config)],
        "outputs": list(products_of(step, ctx.config)),
        "metrics": metrics,
        "warnings": list(warnings),
    })
    headline = ", ".join(f"{k}={v}" for k, v in metrics.items()) or "no metrics"
    log.info("%s done in %.1fs - %s", step.name, duration, headline)
    return "done"


def run_pipeline(
    ctx: Context,
    *,
    from_step: str | None = None,
    only: str | None = None,
    force: bool = False,
) -> dict[str, str]:
    """Chain steps with the §10 semantics; returns {step: "done"|"fresh"}.

    - default: run every step, skipping fresh ones (staleness from §9);
    - ``--from STEP``: force STEP, let staleness cascade after it (steps
      before it are not touched, only checked and warned about if stale);
    - ``only``: run exactly that step, forced (the per-step subcommands);
    - ``--force``: ignore staleness, redo everything.
    """
    from . import STEPS

    order = list(STEPS)
    for name in (from_step, only):
        if name is not None and name not in STEPS:
            raise StepError(f"unknown step {name!r}; steps are: {', '.join(order)}")

    ctx.store.update_header(
        target=ctx.config.primary.id, observatory=ctx.config.ingest.observatory
    )

    if only:
        selected = [only]
    elif from_step:
        start = order.index(from_step)
        _warn_if_stale(ctx, [STEPS[n] for n in order[:start]], from_step)
        selected = order[start:]
    else:
        selected = order

    statuses: dict[str, str] = {}
    for name in selected:
        forced = force or name == only or name == from_step
        statuses[name] = execute(ctx, STEPS[name], force=forced)

    _replay_warnings(ctx, [n for n, s in statuses.items() if s == "done"])
    return statuses


def _warn_if_stale(ctx: Context, skipped: list[Step], from_step: str) -> None:
    """--from skips earlier steps even if stale; make that choice visible."""
    manifest = ctx.store.load_manifest()
    for step in skipped:
        fresh, reason = freshness(
            ctx.store, manifest,
            name=step.name, needs=step.needs,
            products=products_of(step, ctx.config),
            cfg_hash=config_hash(ctx.config, step.sections),
        )
        if not fresh:
            logger.warning(
                "--from %s skips '%s' although it is stale (%s); "
                "its existing products are used as-is",
                from_step, step.name, reason,
            )


def _replay_warnings(ctx: Context, executed: list[str]) -> None:
    """Re-log warnings collected by the executed steps, so nothing that
    scrolled by during a long run is lost at the end (§9)."""
    manifest = ctx.store.load_manifest()
    entries = [
        (name, w)
        for name in executed
        for w in manifest["steps"].get(name, {}).get("warnings", [])
    ]
    if entries:
        logger.warning("run finished with %d warning(s):", len(entries))
        for name, message in entries:
            logger.warning("  [%s] %s", name, message)


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")
