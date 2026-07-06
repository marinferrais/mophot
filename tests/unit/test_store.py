"""Store: table provenance, manifest records, staleness decisions."""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from mophot.store import Store, freshness, summary_lines, upstream_hash


def make_store(tmp_path):
    return Store(tmp_path / "work").ensure()


def done_record(cfg_hash="aaaaaa", up_hash=None, finished="2026-07-05T21:00:00"):
    record = {"status": "done", "config_hash": cfg_hash, "finished": finished}
    if up_hash is not None:
        record["upstream_hash"] = up_hash
    return record


def test_table_provenance_meta(tmp_path):
    store = make_store(tmp_path)
    table = Table({"file": ["a.fits", "b.fits"], "x": np.array([1.0, 2.0])})
    store.write_table(table, "frames.ecsv", step="ingest",
                      config_hash="abc123", inputs=["raw/*.fits"])

    back = store.read_table("frames.ecsv")
    meta = back.meta["mophot"]
    assert meta["step"] == "ingest"
    assert meta["config_hash"] == "abc123"
    assert meta["inputs"] == ["raw/*.fits"]
    assert meta["pipeline"].startswith("mophot ")
    assert list(back["file"]) == ["a.fits", "b.fits"]


def test_freshness_lifecycle(tmp_path):
    store = make_store(tmp_path)
    manifest = store.load_manifest()
    kwargs = dict(name="track", needs=("ingest",),
                  products=("track.ecsv",), cfg_hash="bbbbbb")

    fresh, reason = freshness(store, manifest, **kwargs)
    assert not fresh and reason == "not run yet"

    manifest["steps"]["ingest"] = done_record()
    up = upstream_hash(manifest, ("ingest",))
    manifest["steps"]["track"] = done_record(cfg_hash="bbbbbb", up_hash=up)

    # product file missing -> stale
    fresh, reason = freshness(store, manifest, **kwargs)
    assert not fresh and "missing product" in reason

    store.path("track.ecsv").write_text("stub", encoding="utf-8")
    fresh, reason = freshness(store, manifest, **kwargs)
    assert fresh

    # config change -> stale
    fresh, reason = freshness(store, manifest, **{**kwargs, "cfg_hash": "cccccc"})
    assert not fresh and "config changed" in reason

    # upstream re-ran (new finish time) -> stale
    manifest["steps"]["ingest"] = done_record(finished="2026-07-05T22:00:00")
    fresh, reason = freshness(store, manifest, **kwargs)
    assert not fresh and "upstream" in reason

    # failed step is never fresh
    manifest["steps"]["track"]["status"] = "failed"
    fresh, reason = freshness(store, manifest, **kwargs)
    assert not fresh and "failed" in reason


def test_manifest_round_trip_with_numpy_metrics(tmp_path):
    store = make_store(tmp_path)
    store.update_step("ingest", {
        "status": "done",
        "metrics": {"n_frames": np.int64(3), "median_fwhm": np.float64(3.4)},
        "warnings": [],
    })
    manifest = store.load_manifest()
    assert manifest["steps"]["ingest"]["metrics"] == {"n_frames": 3,
                                                      "median_fwhm": 3.4}


def test_summary_lines(tmp_path):
    store = make_store(tmp_path)
    store.update_header(target="705", observatory="I40")
    store.update_step("ingest", {
        "status": "done", "finished": "2026-07-05T21:14:02.123456",
        "duration_s": 1.2, "metrics": {"n_frames": 412},
        "warnings": ["frame 353: FWHM spike"],
    })
    text = "\n".join(summary_lines(store.load_manifest(), store.work_dir))
    assert "705" in text and "I40" in text
    assert "n_frames=412" in text
    assert "FWHM spike" in text
