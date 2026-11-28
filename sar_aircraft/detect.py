"""Memory-safe CFAR candidate detection on SICD SLC magnitude.

Pipeline (all sizes are given in metres and converted with the SICD sample spacing):

1. **Multilook** – the scene is read in full-width row strips (bounded memory, a few
   hundred MB per strip) and |s|^2 is block-averaged to ~``ml_pixel_m`` pixels. A
   20k x 20k complex scene at 0.3 m becomes ~6k x 6k float32 (~150 MB). Every pixel of the
   full-resolution image is used exactly once, so no strip overlap is needed.
2. **Clutter estimate** – ``"os"`` (default): an order-statistic (median) clutter level from
   ``bg_tile_m`` tiles, smoothed with a median over ``bg_window_m`` and bilinearly upsampled.
   It is robust to targets/buildings occupying < ~half of the window, so no guard is needed.
   ``"ca"``: classic cell-averaging ring (background box minus guard box) in power.
3. **Test** – a ``smooth_m`` box-filtered power is compared with the clutter level in dB;
   pixels above ``threshold_db`` form the CFAR mask.
4. **Blobs** – 8-connected components after a small closing (``closing_m``) that merges the
   scatterers of one object. Blobs are kept if aircraft-ish: area in
   [``min_area_m2``, ``max_area_m2``], extent in [``min_extent_m``, ``max_extent_m``],
   length/width <= ``max_elongation`` (rejects edges, fences, light rows) and away from
   invalid (zero-filled) data. Oversized blobs (buildings, piers with docked aircraft) are
   re-segmented inside their footprint at ``threshold_db + k*level_step_db``
   (``n_levels`` levels) so compact bright parts can still be found.
5. **NMS** – greedy, by SNR, with ``nms_sep_m`` minimum separation; capped to
   ``max_detections``.
6. **Refine** – each peak is re-located on the full-resolution |s|^2 inside its multilook
   cell neighbourhood; ``peak_db`` is the full-res peak power (dB) and ``cfar_snr_db`` is
   that peak over the local clutter mean power (dB).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from scipy import ndimage

from .sicd_io import open_scene

log = logging.getLogger(__name__)

DETECTION_COLUMNS = [
    "row", "col", "peak_db", "cfar_snr_db", "blob_area_px",
    # extras (not part of the manifest contract, written to detections.csv only)
    "ml_snr_db", "bg_db", "blob_area_m2", "blob_extent_row_m", "blob_extent_col_m",
    "blob_length_m", "blob_width_m", "cfar_level",
]
_EPS = 1e-12


@dataclass
class CFARConfig:
    ml_pixel_m: float = 1.0        # multilook pixel size (metres)
    smooth_m: float = 4.0          # box smoothing of power before the test (metres)
    method: str = "os"             # "os" (median clutter) or "ca" (cell-averaging ring)
    bg_tile_m: float = 50.0        # os: tile size for local medians
    bg_window_m: float = 250.0     # os: median smoothing window of tile medians / ca: outer box
    guard_m: float = 90.0          # ca: guard box (must exceed target size)
    threshold_db: float = 8.0      # smoothed power over clutter, dB
    min_area_m2: float = 20.0      # blob area limits at the CFAR threshold
    max_area_m2: float = 3000.0
    min_extent_m: float = 3.0      # blob bbox max extent limits
    max_extent_m: float = 80.0
    max_elongation: float = 5.0    # blob length/width (second moments) upper limit
    closing_m: float = 2.0         # morphological closing radius merging an object's scatterers
    n_levels: int = 4              # hierarchical re-thresholding levels for oversized blobs
    level_step_db: float = 4.0     # threshold increment per level
    nms_sep_m: float = 15.0
    max_detections: int = 3000
    invalid_margin_m: float = 10.0  # drop blobs within this distance of zero-fill / edges
    # Umbra scenes have a faint (not zero) margin outside the illuminated area; its sharp edge
    # looks like a target. Areas this far below the scene median (smoothed over faint_smooth_m)
    # that connect to the image border / zero-fill are treated as invalid. Set to 0 to disable.
    faint_db: float = 20.0
    faint_smooth_m: float = 30.0
    faint_margin_m: float = 30.0  # also drop detections this close to that faint margin
    border_m: float = 0.0          # drop detections closer than this to the image edge
    strip_pixels: int = 32_000_000  # complex samples read per strip (~256 MB)

    def to_dict(self):
        return asdict(self)


@dataclass
class DetectionResult:
    detections: pd.DataFrame
    ml_power: np.ndarray            # multilooked power (float32)
    bg_power: np.ndarray            # clutter estimate on the multilook grid
    dr: int                          # multilook factor along rows
    dc: int                          # multilook factor along cols
    config: CFARConfig
    timings: dict = field(default_factory=dict)
    n_blobs_raw: int = 0


# --------------------------------------------------------------------------- helpers
def multilook_factors(row_ss, col_ss, ml_pixel_m):
    return max(1, int(round(ml_pixel_m / row_ss))), max(1, int(round(ml_pixel_m / col_ss)))


def multilook_power(scene, dr, dc, strip_pixels=32_000_000, progress=False):
    """Block-averaged |s|^2 of the whole scene, read in full-width strips."""
    nr, nc = scene.shape
    mr, mc = nr // dr, nc // dc
    out = np.zeros((mr, mc), np.float32)
    rows_per_strip = max(dr, (strip_pixels // max(nc, 1)) // dr * dr)
    for r0 in range(0, mr * dr, rows_per_strip):
        r1 = min(r0 + rows_per_strip, mr * dr)
        blk = scene.read_block(r0, r1, 0, mc * dc)
        p = blk.real.astype(np.float32) ** 2
        p += blk.imag.astype(np.float32) ** 2
        del blk
        p = p.reshape((r1 - r0) // dr, dr, mc, dc).mean(axis=(1, 3), dtype=np.float32)
        out[r0 // dr: r1 // dr] = p
        if progress:
            log.info("  multilook rows %d/%d", r1, nr)
    return out


def _odd(n):
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def clutter_os(power, valid, tile_px, window_tiles):
    """Median-of-tiles clutter level, median-smoothed and upsampled to ``power``'s grid."""
    mr, mc = power.shape
    ty, tx = max(1, tile_px[0]), max(1, tile_px[1])
    ny, nx = math.ceil(mr / ty), math.ceil(mc / tx)
    pad = np.full((ny * ty, nx * tx), np.nan, np.float32)
    pad[:mr, :mc] = np.where(valid, power, np.nan)
    tiles = pad.reshape(ny, ty, nx, tx).transpose(0, 2, 1, 3).reshape(ny, nx, ty * tx)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(tiles, axis=2)
            # mean/median ratio of the clutter (computed on tiles) converts the robust
            # median into a mean-power level comparable with the CA estimate.
            mean = np.nanmean(np.where(tiles <= 4 * med[..., None], tiles, np.nan), axis=2)
    good = np.isfinite(med) & (med > 0)
    if not good.any():
        return np.full_like(power, np.nan)
    ratio = float(np.nanmedian(mean[good] / med[good]))
    fill = float(np.nanmedian(med[good]))
    med = np.where(good, med, fill)
    # median smoothing over the background window (in tiles), in log domain
    lw = np.log(med)
    k = (_odd(window_tiles[0]), _odd(window_tiles[1]))
    lw = ndimage.median_filter(lw, size=k, mode="nearest")
    med = np.exp(lw) * ratio
    # bilinear upsample: tile centres -> pixel grid
    yy = (np.arange(mr) + 0.5) / ty - 0.5
    xx = (np.arange(mc) + 0.5) / tx - 0.5
    bg = ndimage.map_coordinates(
        med.astype(np.float32),
        np.meshgrid(yy, xx, indexing="ij", sparse=False),
        order=1, mode="nearest",
    )
    return bg.astype(np.float32)


def clutter_ca(power, valid, outer_px, guard_px):
    """Cell-averaging ring mean (outer box minus guard box) of valid pixels."""
    p = np.where(valid, power, 0).astype(np.float64)
    v = valid.astype(np.float64)
    so = ndimage.uniform_filter(p, outer_px, mode="constant") * (outer_px[0] * outer_px[1])
    sg = ndimage.uniform_filter(p, guard_px, mode="constant") * (guard_px[0] * guard_px[1])
    no = ndimage.uniform_filter(v, outer_px, mode="constant") * (outer_px[0] * outer_px[1])
    ng = ndimage.uniform_filter(v, guard_px, mode="constant") * (guard_px[0] * guard_px[1])
    n = no - ng
    with np.errstate(all="ignore"):
        bg = np.where(n > 1, (so - sg) / n, np.nan)
    return bg.astype(np.float32)


def _nms(rows_m, cols_m, scores, sep_m):
    """Greedy non-maximum suppression; returns kept indices ordered by score."""
    from scipy.spatial import cKDTree

    order = np.argsort(-scores, kind="stable")
    if len(order) == 0:
        return order
    pts = np.stack([rows_m, cols_m], 1)
    tree = cKDTree(pts)
    suppressed = np.zeros(len(scores), bool)
    keep = []
    for i in order:
        if suppressed[i]:
            continue
        keep.append(i)
        for j in tree.query_ball_point(pts[i], sep_m):
            suppressed[j] = True
    return np.asarray(keep, dtype=int)


_CAND_COLS = ["mr", "mc", "ml_snr", "area_px", "ext_r", "ext_c", "len_m", "wid_m", "level"]


class _Segmenter:
    """Hierarchical blob segmentation of the CFAR statistic.

    Blobs at ``threshold_db`` (after a small morphological closing that merges the
    scatterers of one object) are accepted if aircraft-sized; blobs that are too large
    (buildings, piers with docked aircraft, bright clutter fields) are re-segmented inside
    their own footprint at ``threshold_db + k * level_step_db`` so compact bright parts can
    still be found. Blobs too small, too elongated, or touching invalid data are dropped.
    """

    def __init__(self, snr, valid_core, pr, pc, cfg):
        self.snr, self.valid_core, self.pr, self.pc, self.cfg = snr, valid_core, pr, pc, cfg
        cr = max(0, int(round(cfg.closing_m / pr)))
        cc = max(0, int(round(cfg.closing_m / pc)))
        self.close_struct = np.ones((2 * cr + 1, 2 * cc + 1), bool) if (cr or cc) else None
        self.accepted = []
        self.n_blobs = 0

    def run(self):
        H, W = self.snr.shape
        self._level((slice(0, H), slice(0, W)), None, 0)

    def _level(self, win, region, level):
        cfg = self.cfg
        thr = cfg.threshold_db + level * cfg.level_step_db
        snr = self.snr[win]
        mask = snr > thr
        if self.close_struct is not None:
            mask = ndimage.binary_closing(mask, self.close_struct, border_value=0) | mask
        if region is not None:
            mask &= region
        lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
        self.n_blobs += n
        if not n:
            return
        objs = ndimage.find_objects(lab)
        vcore = self.valid_core[win]
        pr, pc = self.pr, self.pc
        for k, sl in enumerate(objs, start=1):
            blob = lab[sl] == k
            area = int(blob.sum())
            a_m2 = area * pr * pc
            if a_m2 < cfg.min_area_m2:
                continue
            er = (sl[0].stop - sl[0].start) * pr
            ec = (sl[1].stop - sl[1].start) * pc
            too_big = a_m2 > cfg.max_area_m2 or max(er, ec) > cfg.max_extent_m
            if too_big:
                if level + 1 < cfg.n_levels:
                    sub = (slice(win[0].start + sl[0].start, win[0].start + sl[0].stop),
                           slice(win[1].start + sl[1].start, win[1].start + sl[1].stop))
                    self._level(sub, blob, level + 1)
                continue
            if max(er, ec) < cfg.min_extent_m or not vcore[sl][blob].all():
                continue
            yy, xx = np.nonzero(blob)
            if area >= 3:
                cov = np.cov(np.stack([yy * pr, xx * pc]))
                ev = np.clip(np.linalg.eigvalsh(cov), 1e-6, None)
                length, width = math.sqrt(12 * ev[1]), math.sqrt(12 * ev[0])
            else:
                length, width = max(er, ec), min(er, ec)
            if length / max(width, 1e-6) > cfg.max_elongation:
                continue
            s_sub = np.where(blob, snr[sl], -np.inf)
            ir, ic = np.unravel_index(int(np.argmax(s_sub)), s_sub.shape)
            r = win[0].start + sl[0].start + ir
            c = win[1].start + sl[1].start + ic
            self.accepted.append((r, c, float(self.snr[r, c]), area, er, ec, length, width, level))


# --------------------------------------------------------------------------- main API
def detect_scene(scene, cfg: CFARConfig | None = None, progress=False) -> DetectionResult:
    """Run CFAR detection on a scene (path or opened scene). See module docstring."""
    cfg = cfg or CFARConfig()
    own = not hasattr(scene, "read_block")
    scene = open_scene(scene)
    try:
        return _detect(scene, cfg, progress)
    finally:
        if own:
            scene.close()


def faint_margin(P, valid, pr, pc, faint_db, smooth_m):
    """Mask of very faint areas connected to the image border or zero-fill.

    Requiring the connection keeps dark areas *inside* the scene (aprons, runways, water),
    where aircraft are, from being masked.
    """
    if not valid.any():
        return np.zeros_like(valid)
    size = (max(1, int(round(smooth_m / pr))), max(1, int(round(smooth_m / pc))))
    Ps = ndimage.uniform_filter(np.where(valid, P, 0).astype(np.float32), size)
    low = (Ps < np.median(P[valid]) * 10 ** (-faint_db / 10)) | ~valid
    lab, n = ndimage.label(low)
    if n == 0:
        return np.zeros_like(valid)
    edge = np.zeros(n + 1, bool)
    edge[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[~valid]]))] = True
    edge[0] = False
    return edge[lab] & valid


def _detect(scene, cfg, progress):
    t = {}
    t0 = time.time()
    nr, nc = scene.shape
    dr, dc = multilook_factors(scene.row_ss, scene.col_ss, cfg.ml_pixel_m)
    pr, pc = scene.row_ss * dr, scene.col_ss * dc  # ml pixel size in metres
    P = multilook_power(scene, dr, dc, cfg.strip_pixels, progress)
    t["multilook_s"] = time.time() - t0

    t1 = time.time()
    valid = P > 0
    if cfg.faint_db > 0:
        faint = faint_margin(P, valid, pr, pc, cfg.faint_db, cfg.faint_smooth_m)
        if faint.any() and cfg.faint_margin_m > 0:
            # smoothing pulls the mask edge inward; the bright edge itself lies ~15-25 m further in
            faint = ndimage.distance_transform_edt(~faint, sampling=(pr, pc)) < cfg.faint_margin_m
        valid &= ~faint
    # erode valid area so blobs touching zero-fill edges are dropped
    erode = max(1, int(round(cfg.invalid_margin_m / max(pr, pc))))
    valid_core = ndimage.binary_erosion(valid, iterations=erode, border_value=0)
    if cfg.method == "os":
        tile = (max(1, int(round(cfg.bg_tile_m / pr))), max(1, int(round(cfg.bg_tile_m / pc))))
        win = (cfg.bg_window_m / cfg.bg_tile_m,) * 2
        bg = clutter_os(P, valid, tile, win)
    elif cfg.method == "ca":
        outer = (_odd(cfg.bg_window_m / pr), _odd(cfg.bg_window_m / pc))
        guard = (_odd(cfg.guard_m / pr), _odd(cfg.guard_m / pc))
        bg = clutter_ca(P, valid, outer, guard)
    else:
        raise ValueError(f"unknown CFAR method {cfg.method!r}")
    sm = (_odd(cfg.smooth_m / pr), _odd(cfg.smooth_m / pc))
    S = ndimage.uniform_filter(P, sm, mode="nearest") if max(sm) > 1 else P
    with np.errstate(all="ignore"):
        snr = (10 * np.log10((S + _EPS) / (bg + _EPS))).astype(np.float32)
    snr[~valid] = -np.inf
    del S
    t["cfar_s"] = time.time() - t1

    t2 = time.time()
    seg = _Segmenter(snr, valid_core, pr, pc, cfg)
    seg.run()
    cand = pd.DataFrame(seg.accepted, columns=_CAND_COLS)
    nlab = seg.n_blobs
    t["blobs_s"] = time.time() - t2

    # NMS + border + cap
    if len(cand):
        cr = (cand.mr.values + 0.5) * dr
        cc = (cand.mc.values + 0.5) * dc
        bm = cfg.border_m
        inside = ((cr * scene.row_ss >= bm) & ((nr - cr) * scene.row_ss >= bm)
                  & (cc * scene.col_ss >= bm) & ((nc - cc) * scene.col_ss >= bm))
        cand = cand[inside].reset_index(drop=True)
    if len(cand):
        keep = _nms(cand.mr.values * pr, cand.mc.values * pc, cand.ml_snr.values, cfg.nms_sep_m)
        cand = cand.iloc[keep[: cfg.max_detections]].reset_index(drop=True)

    # full-resolution refinement
    t3 = time.time()
    out = []
    for rec in cand.itertuples(index=False):
        r0 = (rec.mr - 1) * dr; r1 = (rec.mr + 2) * dr
        c0 = (rec.mc - 1) * dc; c1 = (rec.mc + 2) * dc
        r0, c0 = max(r0, 0), max(c0, 0)
        blk = scene.read_block(r0, r1, c0, c1)
        if blk.size == 0:
            continue
        pw = blk.real.astype(np.float32) ** 2 + blk.imag.astype(np.float32) ** 2
        ir, ic = np.unravel_index(int(np.argmax(pw)), pw.shape)
        row, col = r0 + ir, c0 + ic
        peak_db = 10 * math.log10(float(pw[ir, ic]) + _EPS)
        b = bg[min(row // dr, bg.shape[0] - 1), min(col // dc, bg.shape[1] - 1)]
        bg_db = 10 * math.log10(float(b) + _EPS) if np.isfinite(b) else float("nan")
        out.append(dict(
            row=int(row), col=int(col), peak_db=peak_db, cfar_snr_db=peak_db - bg_db,
            blob_area_px=int(rec.area_px * dr * dc), ml_snr_db=rec.ml_snr, bg_db=bg_db,
            blob_area_m2=rec.area_px * pr * pc, blob_extent_row_m=rec.ext_r,
            blob_extent_col_m=rec.ext_c, blob_length_m=rec.len_m, blob_width_m=rec.wid_m,
            cfar_level=int(rec.level),
        ))
    det = pd.DataFrame(out, columns=DETECTION_COLUMNS)
    if len(det):
        det = det.drop_duplicates(["row", "col"]).reset_index(drop=True)
    t["refine_s"] = time.time() - t3
    t["total_s"] = time.time() - t0
    log.info("%s: %d blobs -> %d detections (%.1fs)", scene.scene_id, nlab, len(det), t["total_s"])
    return DetectionResult(det, P, bg, dr, dc, cfg, t, nlab)


# --------------------------------------------------------------------------- quicklook
def save_quicklook(result: DetectionResult, path, title="", max_px=2000):
    """Decimated dB magnitude with detections overlaid (PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = result.ml_power
    step = max(1, int(math.ceil(max(P.shape) / max_px)))
    if step > 1:
        h, w = (P.shape[0] // step) * step, (P.shape[1] // step) * step
        P = P[:h, :w].reshape(h // step, step, w // step, step).mean(axis=(1, 3))
    db = 10 * np.log10(P + _EPS)
    finite = db[P > 0]
    lo, hi = (np.percentile(finite, [1, 99.9]) if finite.size else (0, 1))
    lo = max(lo, hi - 30)
    fig_w = 14
    fig_h = max(4, fig_w * db.shape[0] / db.shape[1])
    fig, ax = plt.subplots(figsize=(fig_w, min(fig_h, 30)), dpi=110)
    ax.imshow(db, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    d = result.detections
    if len(d):
        y = d.row.values / result.dr / step
        x = d.col.values / result.dc / step
        norm = matplotlib.colors.Normalize(*np.percentile(d.cfar_snr_db.values, [5, 95]))
        cmap = plt.get_cmap("autumn")
        ax.scatter(x, y, s=16, facecolors="none", edgecolors=cmap(norm(d.cfar_snr_db.values)),
                   linewidths=0.8)
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                     fraction=0.02, label="cfar_snr_db")
    ax.set_title(f"{title}  ({len(d)} detections; rows=range, cols=azimuth)")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
