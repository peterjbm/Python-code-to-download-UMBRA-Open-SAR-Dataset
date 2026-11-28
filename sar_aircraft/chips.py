"""Chip extraction around CFAR detections -> work/chips/<scene_id>/<chip_id>.npz + manifest.

Follows the DESIGN.md contract exactly:
  * 128 x 128 complex64 chips (key ``slc``), peak at index (64, 64)
  * chip_id = f"{scene_id}_{row:06d}_{col:06d}"
  * work/chips/manifest.csv with MANIFEST_COLUMNS; re-running a scene replaces its rows.

Extra per-scene outputs (not part of the contract, for convenience):
  * work/chips/<scene_id>/detections.csv  – all detection attributes (blob extents etc.)
  * work/chips/<scene_id>/cfar_config.json – CFAR parameters + timings
  * work/reports/quicklook_<scene_id>.png, work/reports/chips_<scene_id>.png

CLI::

    python -m sar_aircraft.chips --scene incheon            # curated name, scene_id or path
    python -m sar_aircraft.chips --scene work/sicd/X_SICD.nitf --max-detections 1500
    python -m sar_aircraft.chips --all                      # every SICD in work/sicd/
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .detect import CFARConfig, DetectionResult, detect_scene, save_quicklook
from .sicd_io import open_scene, scene_id_from_path

log = logging.getLogger(__name__)

MANIFEST_COLUMNS = [
    "chip_id", "scene_id", "path", "row", "col", "lat", "lon",
    "row_ss", "col_ss", "peak_db", "cfar_snr_db", "blob_area_px",
]


def chip_id_for(scene_id, row, col):
    return f"{scene_id}_{int(row):06d}_{int(col):06d}"


def chip_window(row, col, shape, size=None):
    """(r0, r1, c0, c1) of a chip with the peak at index (size//2, size//2); None if off-image."""
    size = size or config.CHIP_SIZE
    h = size // 2
    r0, c0 = int(row) - h, int(col) - h
    r1, c1 = r0 + size, c0 + size
    if r0 < 0 or c0 < 0 or r1 > shape[0] or c1 > shape[1]:
        return None
    return r0, r1, c0, c1


def read_manifest(path=None) -> pd.DataFrame:
    path = Path(path or config.MANIFEST_PATH)
    if not path.is_file():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(path, dtype={"chip_id": str, "scene_id": str, "path": str})


def merge_manifest(rows: pd.DataFrame, scene_id: str, path=None) -> pd.DataFrame:
    """Replace ``scene_id``'s rows in the manifest with ``rows`` (atomic write)."""
    path = Path(path or config.MANIFEST_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read_manifest(path)
    old = old[old["scene_id"] != scene_id]
    parts = [df for df in (old, rows[MANIFEST_COLUMNS]) if len(df)]
    new = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=MANIFEST_COLUMNS)
    new = new[MANIFEST_COLUMNS]
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    new.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return new


def extract_chips(scene, detections: pd.DataFrame, chips_dir=None, size=None,
                  manifest_path=None) -> pd.DataFrame:
    """Write one npz per detection and merge the scene's rows into the manifest.

    Detections too close to the border for a full chip are skipped. Returns the manifest
    rows written for this scene.
    """
    size = size or config.CHIP_SIZE
    chips_dir = Path(chips_dir or config.CHIPS_DIR)
    manifest_path = Path(manifest_path or (chips_dir / config.MANIFEST_PATH.name))
    sid = scene.scene_id
    sdir = chips_dir / sid
    sdir.mkdir(parents=True, exist_ok=True)

    keep, wins = [], []
    for i, d in enumerate(detections.itertuples(index=False)):
        w = chip_window(d.row, d.col, scene.shape, size)
        if w is not None:
            keep.append(i)
            wins.append(w)
    det = detections.iloc[keep].reset_index(drop=True)
    lat, lon = scene.pixel_to_latlon(det.row.values, det.col.values) if len(det) else ([], [])

    written = set()
    rows = []
    for k, (d, w) in enumerate(zip(det.itertuples(index=False), wins)):
        cid = chip_id_for(sid, d.row, d.col)
        if cid in written:
            continue
        slc = scene.read_block(*w).astype(np.complex64, copy=False)
        assert slc.shape == (size, size), slc.shape
        np.savez(sdir / f"{cid}.npz", slc=slc)
        written.add(cid)
        rows.append(dict(
            chip_id=cid, scene_id=sid, path=f"{sid}/{cid}.npz", row=int(d.row), col=int(d.col),
            lat=float(lat[k]), lon=float(lon[k]), row_ss=float(scene.row_ss),
            col_ss=float(scene.col_ss), peak_db=float(d.peak_db),
            cfar_snr_db=float(d.cfar_snr_db), blob_area_px=int(d.blob_area_px),
        ))
    # remove stale chips from a previous run of this scene
    for f in sdir.glob("*.npz"):
        if f.stem not in written:
            f.unlink()
    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    merge_manifest(out, sid, manifest_path)
    return out


def save_chip_grid(chips_dir, rows: pd.DataFrame, path, n=48, seed=0, title=""):
    """PNG grid of ``n`` random chips (dB magnitude)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chips_dir = Path(chips_dir)
    if not len(rows):
        return None
    sel = rows.sample(min(n, len(rows)), random_state=seed)
    ncol = 8
    nrow = math.ceil(len(sel) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.8, nrow * 1.9), dpi=100, squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, r in zip(axes.ravel(), sel.itertuples(index=False)):
        slc = np.load(chips_dir / r.path)["slc"]
        db = 20 * np.log10(np.abs(slc) + 1e-6)
        lo, hi = np.percentile(db, [5, 99.8])
        ax.imshow(db, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest",
                  aspect=r.row_ss / r.col_ss)
        ax.set_title(f"{r.cfar_snr_db:.0f}dB a{r.blob_area_px}", fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def resolve_scene_path(ref) -> Path:
    """Path, curated scene name/index, or scene_id -> local SICD path."""
    p = Path(str(ref))
    if p.is_file():
        return p
    from . import scenes as _scenes
    try:
        return _scenes.get_scene(ref).local_path()
    except KeyError:
        pass
    for cand in sorted(Path(config.SICD_DIR).glob("*.nitf")):
        if scene_id_from_path(cand) == str(ref):
            return cand
    raise FileNotFoundError(f"cannot find SICD for {ref!r} (looked in {config.SICD_DIR})")


def process_scene(ref, cfg: CFARConfig | None = None, reports=True, chips_dir=None):
    """Detect + chip one scene. Returns (manifest_rows, DetectionResult)."""
    path = resolve_scene_path(ref)
    chips_dir = Path(chips_dir or config.CHIPS_DIR)
    t0 = time.time()
    with open_scene(path) as scene:
        res: DetectionResult = detect_scene(scene, cfg)
        t1 = time.time()
        rows = extract_chips(scene, res.detections, chips_dir)
        t2 = time.time()
        sid = scene.scene_id
        sdir = chips_dir / sid
        res.detections.to_csv(sdir / "detections.csv", index=False)
        timings = dict(res.timings, chips_s=t2 - t1, total_s=t2 - t0,
                       max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        meta = dict(scene_id=sid, sicd=str(path), shape=list(scene.shape),
                    row_ss=scene.row_ss, col_ss=scene.col_ss, multilook=[res.dr, res.dc],
                    n_blobs_raw=res.n_blobs_raw, n_detections=len(res.detections),
                    n_chips=len(rows), cfar=res.config.to_dict(), timings=timings)
        (sdir / "cfar_config.json").write_text(json.dumps(meta, indent=2))
        if reports:
            rep = Path(config.REPORTS_DIR)
            rep.mkdir(parents=True, exist_ok=True)
            save_quicklook(res, rep / f"quicklook_{sid}.png", title=sid)
            save_chip_grid(chips_dir, rows, rep / f"chips_{sid}.png",
                           title=f"{sid}: 48 random chips (dB, rows=range)")
    log.info("%s: %d detections, %d chips, %.1fs total, max RSS %.0f MB", sid,
             len(res.detections), len(rows), timings["total_s"], timings["max_rss_mb"])
    return rows, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene", nargs="+", help="scene_id, curated name/index or SICD path")
    g.add_argument("--all", action="store_true", help="process every SICD in work/sicd/")
    ap.add_argument("--max-detections", type=int, default=None)
    ap.add_argument("--threshold-db", type=float, default=None)
    ap.add_argument("--method", choices=["os", "ca"], default=None)
    ap.add_argument("--no-reports", action="store_true", help="skip PNG quicklooks")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = CFARConfig()
    if args.max_detections is not None:
        cfg.max_detections = args.max_detections
    if args.threshold_db is not None:
        cfg.threshold_db = args.threshold_db
    if args.method:
        cfg.method = args.method
    refs = args.scene or sorted(str(p) for p in Path(config.SICD_DIR).glob("*.nitf"))
    for r in refs:
        rows, res = process_scene(r, cfg, reports=not args.no_reports)
        print(f"{rows.scene_id.iloc[0] if len(rows) else r}: {len(res.detections)} detections, "
              f"{len(rows)} chips, timings {json.dumps({k: round(v, 1) for k, v in res.timings.items()})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
