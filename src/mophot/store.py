"""The work directory: step products, tables I/O, the manifest, staleness.

The files are the API between steps (DESIGN.md §3): plain astropy ECSV for
per-frame and per-star tables, ``manifest.json`` as the machine-readable
twin of the log. Every table's ``meta`` records pipeline version, writing
step, creation time, config hash and the inputs it derives from (§6).

Staleness (§9): a step re-runs iff it is missing, failed, its config
sections changed, or an upstream step is newer — decided from the manifest
records (config hash + a combined hash over the upstream records), never
from Python state.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha1
from pathlib import Path

from astropy.table import Table

from . import __version__

MANIFEST_NAME = "manifest.json"
LOG_NAME = "mophot.log"
RESOLVED_CONFIG_NAME = "night.toml.resolved"


@dataclass
class Store:
    """Paths, tables and the manifest of one run's work directory."""

    work_dir: Path

    def __post_init__(self):
        self.work_dir = Path(self.work_dir)

    def ensure(self) -> "Store":
        self.work_dir.mkdir(parents=True, exist_ok=True)
        return self

    def path(self, rel: str) -> Path:
        return self.work_dir / rel

    def prepare(self, rel: str) -> Path:
        """Path of a product with its parent directory created."""
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # -- tables ------------------------------------------------------------

    def write_table(
        self,
        table: Table,
        rel: str,
        *,
        step: str,
        config_hash: str,
        inputs: list[str] | None = None,
    ) -> Path:
        """Write an ECSV product with the §6 provenance metadata."""
        table.meta["mophot"] = {
            "pipeline": f"mophot {__version__}",
            "step": step,
            "created": _now(),
            "config_hash": config_hash,
            "inputs": list(inputs or []),
        }
        path = self.prepare(rel)
        table.write(path, format="ascii.ecsv", overwrite=True)
        return path

    def read_table(self, rel: str) -> Table:
        return Table.read(self.path(rel), format="ascii.ecsv")

    # -- manifest ----------------------------------------------------------

    @property
    def manifest_path(self) -> Path:
        return self.path(MANIFEST_NAME)

    def load_manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {
            "pipeline": f"mophot {__version__}",
            "target": "",
            "observatory": "",
            "steps": {},
        }

    def save_manifest(self, manifest: dict) -> None:
        self.prepare(MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, default=_json_default) + "\n",
            encoding="utf-8",
        )

    def update_step(self, name: str, record: dict) -> None:
        manifest = self.load_manifest()
        manifest["steps"][name] = record
        self.save_manifest(manifest)

    def update_header(self, *, target: str, observatory: str) -> None:
        """Refresh the manifest header. Empty values never clobber what a
        step already resolved (e.g. the observatory from the headers when
        the config carries no override and ingest is skipped as fresh)."""
        manifest = self.load_manifest()
        manifest["pipeline"] = f"mophot {__version__}"
        if target or "target" not in manifest:
            manifest["target"] = target
        if observatory or "observatory" not in manifest:
            manifest["observatory"] = observatory
        self.save_manifest(manifest)

    def set_manifest_key(self, key: str, value) -> None:
        """Set one top-level manifest key (e.g. the resolved instrument
        snapshot, the targets map) without touching the step records."""
        manifest = self.load_manifest()
        manifest[key] = value
        self.save_manifest(manifest)


# -- staleness ---------------------------------------------------------------


def upstream_hash(manifest: dict, needs: tuple[str, ...]) -> str:
    """Combined hash over the records of the needed steps.

    Includes each upstream's config hash and finish time, so a re-run (or a
    reconfiguration) of any upstream makes every step after it stale in turn.
    """
    parts = []
    for name in needs:
        rec = manifest["steps"].get(name, {})
        parts.append([name, rec.get("config_hash", ""), rec.get("finished", "")])
    digest = sha1(json.dumps(parts).encode("utf-8")).hexdigest()
    return digest[:6]


def freshness(
    store: Store,
    manifest: dict,
    *,
    name: str,
    needs: tuple[str, ...],
    products: tuple[str, ...],
    cfg_hash: str,
) -> tuple[bool, str]:
    """Whether a step's products are current, and if not, why (§9)."""
    rec = manifest["steps"].get(name)
    if rec is None:
        return False, "not run yet"
    if rec.get("status") != "done":
        return False, f"previous status: {rec.get('status', 'unknown')}"
    if rec.get("config_hash") != cfg_hash:
        return False, f"config changed ({rec.get('config_hash')} -> {cfg_hash})"
    if rec.get("upstream_hash") != upstream_hash(manifest, needs):
        return False, "upstream step re-ran or changed"
    for rel in products:
        if not store.path(rel).exists():
            return False, f"missing product {rel}"
    return True, "fresh"


# -- status ------------------------------------------------------------------


def summary_lines(manifest: dict, work_dir: Path | None = None) -> list[str]:
    """Human summary of the manifest — used by ``mophot status`` and by the
    report step's ``summary.txt``."""
    lines = [
        f"{manifest.get('pipeline', 'mophot')} - "
        f"target {manifest.get('target') or '(unset)'}"
        + (f" @ {manifest['observatory']}" if manifest.get("observatory") else ""),
    ]
    if work_dir is not None:
        lines.append(f"work: {work_dir}")
    steps = manifest.get("steps", {})
    if not steps:
        lines.append("no steps have run yet")
        return lines

    lines.append("")
    lines.append(f"{'step':<12} {'status':<8} {'finished':<20} {'duration':>9}  metrics")
    for name, rec in steps.items():
        finished = str(rec.get("finished", ""))[:19]
        duration = rec.get("duration_s")
        dur = f"{duration:.1f}s" if isinstance(duration, (int, float)) else ""
        metrics = ", ".join(f"{k}={v}" for k, v in rec.get("metrics", {}).items())
        if rec.get("status") == "failed" and rec.get("error"):
            metrics = f"error: {rec['error']}"
        lines.append(f"{name:<12} {rec.get('status', '?'):<8} {finished:<20} {dur:>9}  {metrics}")

    warnings = [(n, w) for n, r in steps.items() for w in r.get("warnings", [])]
    lines.append("")
    if warnings:
        lines.append(f"warnings ({len(warnings)}):")
        lines.extend(f"  [{n}] {w}" for n, w in warnings)
    else:
        lines.append("warnings: none")
    return lines


# -- helpers -----------------------------------------------------------------


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")


def _json_default(value):
    """Make numpy scalars/arrays (from step metrics) JSON-serializable."""
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return str(value)
