"""Command-line interface: ``mophot <command>`` (DESIGN.md §10).

Argparse and dispatch only — orchestration lives in ``steps.base``, science
in the libraries. This is also the only place logging is set up.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import TEMPLATE, Config, to_toml
from .store import LOG_NAME, MANIFEST_NAME, RESOLVED_CONFIG_NAME, Store, summary_lines

STEP_NAMES = ("ingest", "track", "subtract", "photometry", "calibrate",
              "lightcurve", "report")


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "init-config":
        return _init_config(args.path)
    if args.command == "status":
        return _status(args.path)
    if args.command in ("plots", "video"):
        # the report step, with the other rendering suppressed
        args.no_plots = args.command == "video"
        args.no_video = args.command == "plots"
        return _run(args, only="report")
    if args.command == "run":
        return _run(args, only=None)
    if args.command in STEP_NAMES:
        return _run(args, only=args.command)
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mophot",
        description="Moving-object photometry: step-based, resumable, fully logged",
    )
    parser.add_argument("--version", action="version", version=f"mophot {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("config", type=Path, help="night config TOML")
    common.add_argument(
        "-v", "--verbose", action="count", default=0,
        help="console logging: -v info, -vv debug (warnings always shown)",
    )
    common.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="SECTION.KEY=VALUE", help="override any config key (repeatable)",
    )
    common.add_argument(
        "--obs-config", type=Path, default=None, metavar="FILE",
        help="observatory registry override file (Phase 2)",
    )
    common.add_argument("--no-log", action="store_true", help="skip the run log file")

    p_init = sub.add_parser("init-config", help="write a template night config")
    p_init.add_argument("path", nargs="?", default=Path("night.toml"), type=Path)

    p_run = sub.add_parser(
        "run", parents=[common],
        help="run all steps, skipping fresh ones (staleness from the manifest)",
    )
    p_run.add_argument(
        "--from", dest="from_step", default=None, metavar="STEP",
        choices=STEP_NAMES, help=f"restart from a step ({', '.join(STEP_NAMES)})",
    )
    p_run.add_argument("--force", action="store_true",
                       help="ignore staleness, redo everything")
    p_run.add_argument("--no-plots", action="store_true", help="skip plots in report")
    p_run.add_argument("--no-video", action="store_true", help="skip video in report")

    step_help = {
        "ingest": "step 1: discover frames, header QC, frames table",
        "track": "step 2: target track, trail vectors, predicted mags",
        "subtract": "step 2b (optional): star-subtracted difference images",
        "photometry": "step 3: detection + multi-aperture + forced target photometry",
        "calibrate": "step 4: ensemble/catalog calibration, zero points",
        "lightcurve": "step 5: assemble lightcurve, flags, exports",
        "report": "step 6: summary, diagnostic plots, video",
    }
    for name in STEP_NAMES:
        sub.add_parser(name, parents=[common], help=step_help[name])

    sub.add_parser("plots", parents=[common],
                   help="re-render the diagnostic plots (runs the report step)")
    sub.add_parser("video", parents=[common],
                   help="re-render the diagnostic movie (runs the report step)")

    p_status = sub.add_parser("status", help="step states + key metrics")
    p_status.add_argument("path", nargs="?", default=Path("work"), type=Path,
                          help="work directory or night config TOML")
    return parser


def _init_config(path: Path) -> int:
    if path.exists():
        print(f"error: {path} already exists", file=sys.stderr)
        return 1
    path.write_text(TEMPLATE, encoding="utf-8")
    print(f"wrote {path} - edit [paths]/[target] and run: mophot run {path}")
    return 0


def _run(args: argparse.Namespace, only: str | None) -> int:
    from .logs import logger, setup, teardown
    from .steps import Context, StepError, run_pipeline

    try:
        config = Config.from_toml(args.config, overrides=args.overrides,
                                  obs_config=args.obs_config)
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    store = Store(config.work_dir).ensure()
    # freeze what this invocation actually ran with (§8)
    store.path(RESOLVED_CONFIG_NAME).write_text(to_toml(config), encoding="utf-8")

    handlers = setup(None if args.no_log else store.path(LOG_NAME), args.verbose)
    ctx = Context(
        config=config, store=store,
        no_plots=getattr(args, "no_plots", False),
        no_video=getattr(args, "no_video", False),
    )
    try:
        statuses = run_pipeline(
            ctx,
            from_step=getattr(args, "from_step", None),
            only=only,
            force=getattr(args, "force", False),
        )
    except StepError as exc:
        # reaches both the log file and the console (errors always shown)
        logger.error("%s", exc)
        return 1
    finally:
        teardown(handlers)

    n_done = sum(1 for s in statuses.values() if s == "done")
    n_fresh = len(statuses) - n_done
    fresh_note = f", {n_fresh} fresh (skipped)" if n_fresh else ""
    print(f"{n_done} step(s) run{fresh_note} - work dir: {store.work_dir}")
    print(f"details: mophot status {store.work_dir}")
    return 0


def _status(path: Path) -> int:
    if path.is_file():
        try:
            work_dir = Config.from_toml(path).work_dir
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        work_dir = path
    store = Store(work_dir)
    if not store.manifest_path.exists():
        print(f"error: no {MANIFEST_NAME} in {work_dir} - nothing has run yet",
              file=sys.stderr)
        return 1
    print("\n".join(summary_lines(store.load_manifest(), work_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
