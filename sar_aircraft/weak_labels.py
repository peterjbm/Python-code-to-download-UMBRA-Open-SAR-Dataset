"""Rule-based weak labels from target geometry.

What these labels are -- and are not
------------------------------------
Umbra's open data has no aircraft annotations, so these labels are *heuristics* computed from
the shape of the bright return around each CFAR peak (see :mod:`sar_aircraft.geometry`). They
encode priors, not ground truth:

* Aircraft: overall extent ~8-80 m, the two dimensions comparable (wingspan ~ length), a
  structured, partially filled footprint (fuselage + wings => cross/plus layout, low-to-medium
  fill ratio, rough bilateral symmetry), several distinct strong scatterers.
* Vehicles / point targets: extent < 8 m.
* Linear structures (building edges, fences, runway/approach light rows, kerbs): high elongation.
* Buildings / hangars / urban blocks: large, solid (high fill), bright over a big fraction of the
  chip, and usually touching the chip border.

Known failure modes: aircraft whose wings are specular (dark) look like a short bar and get
``unknown``/``non_aircraft``; parked groups of vehicles, ground equipment next to an aircraft,
jet bridges and small structures with cross-like returns can be called ``aircraft``; aircraft
larger than the chip are truncated (``touches_border``) and mostly end up ``unknown``. Lengths are
slant-plane unless a ``graze_deg`` manifest column exists (range extent is then underestimated by
cos(graze)), so ``size_class`` near a bound is unreliable. The rules emit ``unknown`` instead of
guessing; ``confidence`` is a heuristic score, *not* a calibrated probability. Treat every metric
computed against weak labels as "agreement with the heuristic", and use
:mod:`sar_aircraft.review` to obtain human labels for evaluation.

``confidence`` semantics: confidence in the emitted ``is_aircraft`` label (0..1). For
``unknown`` rows it is 0. The continuous ``aircraft_score`` is written to the side file
``work/chips/weak_features.csv`` (with all geometry) for sorting/review.

CLI::

    python -m sar_aircraft.weak_labels [--scene S] [--limit N] [--workers 4] [--montage]

reads ``work/chips/manifest.csv`` + chips, writes/merges ``work/chips/labels.csv`` (never
overwriting rows whose ``label_source == "human"``), writes ``work/chips/weak_features.csv`` and
optionally montages ``work/reports/weak_<class>.png``.
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .geometry import measure_context, measure_target

LABEL_COLUMNS = ["chip_id", "is_aircraft", "size_class", "length_m", "width_m", "label_source",
                 "confidence"]
IS_AIRCRAFT_VALUES = ("aircraft", "non_aircraft", "unknown")

# ---- rule thresholds (metres / dB) ----
MIN_AIRCRAFT_LEN_M = 8.0      # below: vehicle-sized
MIN_CONFIDENT_AIRCRAFT_LEN_M = 10.0  # 8-10 m compact clusters: vehicles and light aircraft look alike
MAX_BG_REL_DB = 0.5           # aircraft label needs surroundings no brighter than scene median + this
MAX_AIRCRAFT_LEN_M = 80.0
VEHICLE_LEN_M = 5.0
MIN_SNR_DB = 10.0
LINEAR_ELONGATION = 4.0
MAX_BRIGHT_FRAC = 0.35
AIRCRAFT_SCORE_MIN = 0.6
NON_AIRCRAFT_SCORE_MAX = 0.25


def size_class_from_length(length_m: float) -> str:
    """'small' (<20 m), 'medium' (20-40 m), 'large' (>=40 m) per config.SIZE_BOUNDS_M; '' if NaN."""
    if length_m is None or not np.isfinite(length_m):
        return ""
    lo, hi = config.SIZE_BOUNDS_M
    return "small" if length_m < lo else ("medium" if length_m < hi else "large")


def _ramp(x, x0, x1):
    """0 at x0, 1 at x1 (linear, clipped); works for x0 > x1 (descending)."""
    if not np.isfinite(x):
        return 0.0
    return float(np.clip((x - x0) / (x1 - x0), 0.0, 1.0))


def aircraft_score(g: dict) -> float:
    """Soft 0..1 score of how aircraft-like the measured geometry is (weighted geometric mean).

    Optional context keys: ``bg_rel_db`` (local clutter level minus the scene median; aprons and
    taxiways are darker than roofs/vegetation) and ``cluster_touches_border`` (object chained
    into a bright structure larger than the context window).
    """
    if not g.get("found"):
        return 0.0
    L, W = g["length_m"], g["width_m"]
    terms = {
        # size: ramps in 6->10 m, out 75->90 m
        "size": min(_ramp(L, 6.0, 10.0), _ramp(L, 90.0, 75.0)),
        # wingspan-like second dimension of at least ~5 m
        "width": _ramp(W, 2.5, 6.0),
        # comparable dimensions
        "aspect": _ramp(g["elongation"], 4.0, 2.0),
        # structured (not solid) footprint
        "fill": min(_ramp(g["fill_ratio"], 0.03, 0.1), _ramp(g["fill_ratio"], 0.75, 0.45)),
        "cross": 0.4 + 0.6 * float(np.clip(g["cross_score"], 0, 1)),
        "symmetry": 0.3 + 0.7 * _ramp(g["symmetry"], 0.3, 0.7),
        "scatterers": 0.2 + 0.8 * _ramp(g["n_scatterers"], 1.0, 4.0),
        "contrast": _ramp(g["peak_snr_db"], 8.0, 15.0),
        "dark_bg": 0.3 + 0.7 * _ramp(g.get("bg_rel_db", 0.0), 3.0, -2.0)
        if np.isfinite(g.get("bg_rel_db", np.nan)) else 0.65,
        "isolated": 0.35 if g.get("cluster_touches_border", False) else 1.0,
    }
    weights = {"size": 2, "width": 1.5, "aspect": 1.5, "fill": 1, "cross": 1, "symmetry": 1,
               "scatterers": 1, "contrast": 1, "dark_bg": 1.5, "isolated": 1.5}
    tot = sum(weights.values())
    logs = sum(w * math.log(max(terms[k], 1e-3)) for k, w in weights.items())
    return float(math.exp(logs / tot))


def weak_label(g: dict) -> dict:
    """Map a geometry dict to {is_aircraft, confidence, size_class, aircraft_score, rule}.

    ``size_class`` uses ``g['size_length_m']`` if present (e.g. the detector's full-resolution
    blob length), else the measured ``length_m``. Rules, in order:

    1. nothing bright near the centre / peak < 10 dB over clutter -> non_aircraft (0.5)
    1b. context window < 90 % inside the image -> unknown (scene edge)
    2. > 35 % of the window bright -> non_aircraft (bright extended area, urban/building)
    3. object reaches the context-window border: solid -> non_aircraft, elongated -> non_aircraft,
       otherwise unknown (size unknowable)
    4. length < 5 m and no larger cluster around it -> non_aircraft (point / vehicle, 0.8);
       length < 8 m -> non_aircraft (vehicle-sized, 0.65) unless it sits in a 10-75 m cluster
       or is chained into a larger structure (could be one bright part of an aircraft) -> unknown
    5. elongation > 4 and width < 6 m -> non_aircraft (linear feature)
    6. length > 80 m -> non_aircraft
    7. aircraft_score >= 0.6 -> aircraft (confidence = score), unless the object is chained into a
       larger bright structure (``cluster_touches_border``), sits on a background brighter than
       the scene median + 0.5 dB (roofs, solar farms, vegetation; aprons are dark), or is under
       10 m (vehicles vs light aircraft are indistinguishable) -> unknown
    8. aircraft_score <= 0.25 -> non_aircraft; otherwise unknown.
    """
    score = aircraft_score(g)

    def out(label, conf, rule, size=""):
        return dict(is_aircraft=label, confidence=round(float(conf), 3), size_class=size,
                    aircraft_score=round(score, 4), rule=rule)

    if not g.get("found"):
        return out("non_aircraft", 0.5, "no_target_near_centre")
    L, el = g["length_m"], g["elongation"]
    cl = g.get("cluster_length_m", np.nan)
    cl = cl if cl is not None and np.isfinite(cl) else L
    if g["peak_snr_db"] < MIN_SNR_DB:
        return out("non_aircraft", 0.5, "low_contrast")
    vf = g.get("valid_frac", 1.0)
    if vf is not None and np.isfinite(vf) and vf < 0.9:
        return out("unknown", 0.0, "near_scene_edge")
    if g.get("bright_frac", 0) > MAX_BRIGHT_FRAC:
        return out("non_aircraft", 0.6, "bright_extended_area")
    if g["touches_border"]:
        if g["fill_ratio"] > 0.5:
            return out("non_aircraft", 0.6, "solid_structure_exceeds_window")
        if el > LINEAR_ELONGATION:
            return out("non_aircraft", 0.6, "linear_structure_exceeds_window")
        return out("unknown", 0.0, "exceeds_window")
    if L < VEHICLE_LEN_M and cl < MIN_AIRCRAFT_LEN_M:
        return out("non_aircraft", 0.8, "point_or_vehicle")
    if L < MIN_AIRCRAFT_LEN_M:
        if (10.0 <= cl <= MAX_AIRCRAFT_LEN_M) or g.get("cluster_touches_border", False):
            # bright part of something larger (e.g. one wing flash of a parked aircraft in a row)
            return out("unknown", 0.0, "fragment_of_larger_object")
        return out("non_aircraft", 0.65, "vehicle_sized")
    if el > LINEAR_ELONGATION and g["width_m"] < 6.0:
        return out("non_aircraft", min(0.9, 0.5 + 0.05 * el), "linear")
    if L > MAX_AIRCRAFT_LEN_M:
        return out("non_aircraft", 0.6, "too_large")
    if score >= AIRCRAFT_SCORE_MIN:
        if g.get("cluster_touches_border", False):
            return out("unknown", 0.0, "aircraft_like_but_embedded")
        bg_rel = g.get("bg_rel_db", np.nan)
        if bg_rel is not None and np.isfinite(bg_rel) and bg_rel > MAX_BG_REL_DB:
            return out("unknown", 0.0, "aircraft_like_bright_bg")
        if L < MIN_CONFIDENT_AIRCRAFT_LEN_M:
            return out("unknown", 0.0, "aircraft_like_small")
        size_L = g.get("size_length_m", np.nan)
        size_L = size_L if size_L is not None and np.isfinite(size_L) else L
        return out("aircraft", score, "aircraft_like", size_class_from_length(size_L))
    if score <= NON_AIRCRAFT_SCORE_MAX:
        return out("non_aircraft", 0.5 + 0.4 * (NON_AIRCRAFT_SCORE_MAX - score) / NON_AIRCRAFT_SCORE_MAX,
                   "not_aircraft_like")
    return out("unknown", 0.0, "ambiguous")


# ---------------------------------------------------------------- labels.csv I/O and merging

def read_labels(path: Path | str = None) -> pd.DataFrame:
    path = Path(path or config.LABELS_PATH)
    if not path.exists():
        return pd.DataFrame(columns=LABEL_COLUMNS)
    df = pd.read_csv(path, dtype={"chip_id": str, "is_aircraft": str, "size_class": str,
                                  "label_source": str}, keep_default_na=False,
                     na_values={"length_m": [""], "width_m": [""], "confidence": [""]})
    for c in LABEL_COLUMNS:
        if c not in df.columns:
            df[c] = "" if c in ("is_aircraft", "size_class", "label_source") else np.nan
    return df[LABEL_COLUMNS]


def merge_labels(existing: pd.DataFrame, new: pd.DataFrame, *, override_human: bool = False) -> pd.DataFrame:
    """Merge ``new`` rows into ``existing`` keyed by chip_id.

    Rows in ``existing`` from a person (label_source 'human', or 'cluster' = a person's decision
    for a whole cluster) are kept unless ``override_human`` (used by the human import, where newer
    human decisions replace older ones). Human rows keep their
    length/width measurements from the existing table if the new row lacks them.
    """
    existing = existing[LABEL_COLUMNS].copy() if len(existing) else pd.DataFrame(columns=LABEL_COLUMNS)
    new = new[LABEL_COLUMNS].copy()
    if not len(existing):
        out = new
    else:
        ex = existing.set_index("chip_id")
        nw = new.drop_duplicates("chip_id", keep="last").set_index("chip_id")
        if override_human:
            replace = nw.index
        else:
            human = set(ex.index[ex["label_source"].isin(["human", "cluster"])])
            replace = [c for c in nw.index if c not in human]
        nw = nw.loc[list(replace)]
        both = nw.index.intersection(ex.index)
        for col in ("length_m", "width_m"):
            miss = nw.loc[both, col].isna()
            nw.loc[both[miss.values], col] = ex.loc[both[miss.values], col]
        out = pd.concat([ex.drop(index=both), nw]).reset_index().rename(columns={"index": "chip_id"})
    out = out[LABEL_COLUMNS].sort_values("chip_id").reset_index(drop=True)
    return out


def write_labels(df: pd.DataFrame, path: Path | str = None) -> Path:
    path = Path(path or config.LABELS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df[LABEL_COLUMNS].copy()
    df["size_class"] = df["size_class"].fillna("")
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, float_format="%.4g")
    tmp.replace(path)
    return path


# ---------------------------------------------------------------- running over the manifest

def load_chip(chips_dir: Path, rel_path: str) -> np.ndarray:
    with np.load(Path(chips_dir) / rel_path) as z:
        return z["slc"]


_SCENES: dict = {}


def find_sicd(scene_id: str, sicd_dir: Path | str | None = None) -> Path | None:
    d = Path(sicd_dir or config.SICD_DIR)
    p = d / f"{scene_id}_SICD.nitf"
    if p.exists():
        return p
    hits = sorted(d.glob(f"{scene_id}*.nitf")) if d.exists() else []
    return hits[0] if hits else None


def read_context(scene_id: str, row: int, col: int, row_ss: float, col_ss: float,
                 context_m: float, sicd_dir=None):
    """Read a ~context_m x context_m complex window centred on (row, col) from the SICD.

    Returns (block, valid) with the detection at (H//2, W//2), or None if the SICD is not on disk.
    """
    path = find_sicd(scene_id, sicd_dir)
    if path is None:
        return None
    from .sicd_io import open_scene  # sarpy only needed in this mode
    key = str(path)
    if key not in _SCENES:
        _SCENES[key] = open_scene(path)
    sc = _SCENES[key]
    hr = max(64, int(math.ceil(context_m / 2 / row_ss)))
    hc = max(64, int(math.ceil(context_m / 2 / col_ss)))
    nr, nc = sc.shape
    r0, r1, c0, c1 = row - hr, row + hr, col - hc, col + hc
    blk = sc.read_block(max(r0, 0), min(r1, nr), max(c0, 0), min(c1, nc))
    out = np.zeros((2 * hr, 2 * hc), np.complex64)
    valid = np.zeros(out.shape, bool)
    rr0, cc0 = max(r0, 0) - r0, max(c0, 0) - c0
    out[rr0:rr0 + blk.shape[0], cc0:cc0 + blk.shape[1]] = blk
    valid[rr0:rr0 + blk.shape[0], cc0:cc0 + blk.shape[1]] = True
    valid &= out != 0  # SICD no-data (outside the valid image polygon) is zero-filled
    return out, valid


def _label_row(args):
    chips_dir, row, context_m, sicd_dir = args
    try:
        graze = row.get("graze_deg", None)
        graze = float(graze) if graze is not None and pd.notna(graze) else None
        ctx = None
        if context_m:
            ctx = read_context(row["scene_id"], int(row["row"]), int(row["col"]),
                               float(row["row_ss"]), float(row["col_ss"]), context_m, sicd_dir)
        if ctx is not None:
            g = measure_context(ctx[0], float(row["row_ss"]), float(row["col_ss"]), valid=ctx[1],
                                graze_deg=graze)
            g["geom_source"] = "sicd_context"
        else:
            slc = load_chip(chips_dir, row["path"])
            g = measure_target(slc, float(row["row_ss"]), float(row["col_ss"]), graze_deg=graze)
            g["geom_source"] = "chip"
    except Exception as e:  # corrupt / missing chip: never fabricate a label
        g = {"found": False, "reason": f"error: {e}", "geom_source": "error"}
    rec = {"chip_id": row["chip_id"], "scene_id": row["scene_id"]}
    rec.update({k: v for k, v in g.items() if not k.startswith("_")})
    return rec


def load_detection_extras(chips_dir: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    """Join per-scene ``<scene>/detections.csv`` (detector's full-res blob stats) on scene/row/col."""
    frames = []
    for sid in manifest["scene_id"].unique():
        p = Path(chips_dir) / str(sid) / "detections.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["scene_id"] = sid
            frames.append(d)
    if not frames:
        return pd.DataFrame(columns=["chip_id"])
    det = pd.concat(frames, ignore_index=True)
    keep = [c for c in ("blob_length_m", "blob_width_m", "blob_area_m2", "bg_db", "ml_snr_db")
            if c in det.columns]
    det = det.drop_duplicates(["scene_id", "row", "col"])
    j = manifest[["chip_id", "scene_id", "row", "col"]].merge(det[["scene_id", "row", "col"] + keep],
                                                             on=["scene_id", "row", "col"], how="inner")
    return j[["chip_id"] + keep]


def apply_rules(feat: pd.DataFrame) -> pd.DataFrame:
    """Add scene-relative context and the weak label columns to a geometry table."""
    feat = feat.drop(columns=[c for c in ("is_aircraft", "confidence", "size_class", "aircraft_score",
                                          "rule", "bg_rel_db", "size_length_m") if c in feat])
    if "bg_db" in feat and feat["bg_db"].notna().any():
        bg = feat["bg_db"]                      # detector's local background estimate
    else:
        bg = feat.get("clutter_db", pd.Series(np.nan, index=feat.index))
    feat["bg_rel_db"] = bg - bg.groupby(feat["scene_id"]).transform("median")
    if "blob_length_m" in feat:
        feat["size_length_m"] = feat["blob_length_m"]
    labs = [weak_label(r) for r in feat.to_dict("records")]
    lab = pd.DataFrame(labs, index=feat.index)
    for c in lab.columns:
        feat[c] = lab[c]
    return feat


def label_manifest(manifest: pd.DataFrame, chips_dir: Path, workers: int = 4,
                   context_m: float | None = 100.0, sicd_dir=None) -> pd.DataFrame:
    """Return a per-chip DataFrame of geometry + weak label for every manifest row.

    With ``context_m`` set and the scene's SICD on disk, geometry is measured on a
    ``context_m``-metre window read from the SICD around the detection (chips are too small for
    most aircraft); otherwise on the 128 px chip itself. ``geom_source`` records which.
    """
    man = manifest.sort_values(["scene_id", "row", "col"])
    rows = [(Path(chips_dir), r, context_m, sicd_dir) for r in man.to_dict("records")]
    if workers > 1 and len(rows) > 50:
        with ProcessPoolExecutor(workers) as ex:
            recs = list(ex.map(_label_row, rows, chunksize=32))
    else:
        recs = [_label_row(r) for r in rows]
    feat = pd.DataFrame(recs)
    extras = load_detection_extras(chips_dir, manifest)
    if len(extras):
        feat = feat.merge(extras, on="chip_id", how="left")
    return apply_rules(feat)


def features_to_labels(feat: pd.DataFrame) -> pd.DataFrame:
    """labels.csv rows. length_m/width_m prefer the detector's full-resolution blob dimensions
    (``blob_length_m``/``blob_width_m``) and fall back to our context/chip geometry."""
    L = feat.get("length_m", pd.Series(np.nan, index=feat.index))
    W = feat.get("width_m", pd.Series(np.nan, index=feat.index))
    if "blob_length_m" in feat:
        L = feat["blob_length_m"].where(feat["blob_length_m"].notna(), L)
        W = feat["blob_width_m"].where(feat["blob_width_m"].notna(), W)
    df = pd.DataFrame({
        "chip_id": feat["chip_id"],
        "is_aircraft": feat["is_aircraft"],
        "size_class": feat["size_class"].fillna(""),
        "length_m": L,
        "width_m": W,
        "label_source": "weak",
        "confidence": feat["confidence"],
    })
    return df[LABEL_COLUMNS]


def render_montage(feat: pd.DataFrame, manifest: pd.DataFrame, chips_dir: Path, label: str,
                   out_path: Path, n: int = 48, ncols: int = 8, seed: int = 0,
                   tile: int = 192, context_m: float = 48.0) -> Path | None:
    """PNG montage of up to ``n`` random chips with weak label ``label``.

    Each tile is a square ``context_m`` window (metric, isotropic) read from the SICD when it is
    on disk -- the detection is at the centre -- else the 128 px chip itself.
    """
    from PIL import Image, ImageDraw
    from .review import chip_to_uint8, context_to_uint8

    sub = feat[feat["is_aircraft"] == label]
    if not len(sub):
        return None
    sub = sub.sample(min(n, len(sub)), random_state=seed).sort_values("confidence", ascending=False)
    man = manifest.set_index("chip_id")
    pad, txt = 2, 14
    nrows = int(math.ceil(len(sub) / ncols))
    img = Image.new("L", (ncols * (tile + pad), nrows * (tile + pad + txt)), 0)
    draw = ImageDraw.Draw(img)
    for i, r in enumerate(sub.itertuples()):
        m = man.loc[r.chip_id]
        u8 = context_to_uint8(m["scene_id"], m["row"], m["col"], m["row_ss"], m["col_ss"],
                              context_m, tile)
        if u8 is None:
            u8 = np.asarray(Image.fromarray(chip_to_uint8(load_chip(chips_dir, m["path"])))
                            .resize((tile, tile), Image.BILINEAR))
        x, y = (i % ncols) * (tile + pad), (i // ncols) * (tile + pad + txt)
        img.paste(Image.fromarray(u8), (x, y))
        L = getattr(r, "length_m", float("nan"))
        draw.text((x + 2, y + tile), f"{L:.0f}m {r.confidence:.2f} {str(r.rule)[:14]}", fill=255)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(config.MANIFEST_PATH))
    ap.add_argument("--labels", default=str(config.LABELS_PATH))
    ap.add_argument("--scene", action="append", help="only these scene_id(s)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--montage", action="store_true", help="write work/reports/weak_<class>.png")
    ap.add_argument("--context-m", type=float, default=100.0,
                    help="measure on a window of this size (m) read from the SICD if on disk; 0 = chip only")
    ap.add_argument("--sicd-dir", default=None)
    ap.add_argument("--relabel", action="store_true",
                    help="re-apply the rules to the cached work/chips/weak_features.csv (no geometry)")
    args = ap.parse_args(argv)

    manifest_path = Path(args.manifest)
    chips_dir = manifest_path.parent
    man = pd.read_csv(manifest_path)
    if args.scene:
        man = man[man["scene_id"].isin(args.scene)]
    if args.limit:
        man = man.head(args.limit)
    if not len(man):
        print("no chips to label", file=sys.stderr)
        return 1
    feat_path = chips_dir / "weak_features.csv"
    if args.relabel and feat_path.exists():
        cached = pd.read_csv(feat_path)
        feat = apply_rules(cached[cached["chip_id"].isin(man["chip_id"])])
    else:
        feat = label_manifest(man, chips_dir, workers=args.workers, context_m=args.context_m,
                              sicd_dir=args.sicd_dir)
    if feat_path.exists() and (args.scene or args.limit):
        old = pd.read_csv(feat_path)
        feat_all = pd.concat([old[~old["chip_id"].isin(feat["chip_id"])], feat])
    else:
        feat_all = feat
    feat_all = feat_all[feat_all["chip_id"].isin(set(pd.read_csv(manifest_path, usecols=["chip_id"])["chip_id"]))]
    feat_all.to_csv(feat_path, index=False, float_format="%.4g")

    merged = merge_labels(read_labels(args.labels), features_to_labels(feat))
    # drop stale weak rows for chips no longer in the manifest (human rows are always kept)
    all_ids = set(pd.read_csv(manifest_path, usecols=["chip_id"])["chip_id"])
    merged = merged[merged["chip_id"].isin(all_ids) | (merged["label_source"] == "human")]
    write_labels(merged, args.labels)
    n_human = int((merged["label_source"] == "human").sum())
    print(f"labelled {len(feat)} chips -> {args.labels} ({n_human} human rows preserved)")
    tab = pd.crosstab(feat["scene_id"], feat["is_aircraft"], margins=True)
    print(tab.to_string())
    print("geometry source:", feat["geom_source"].value_counts().to_dict())
    print("\nrules:\n" + feat["rule"].value_counts().to_string())
    ac = feat[feat["is_aircraft"] == "aircraft"]
    if len(ac):
        print("\naircraft size classes:\n" + ac["size_class"].value_counts().to_string())
    if args.montage:
        for lab in IS_AIRCRAFT_VALUES:
            p = render_montage(feat, man, chips_dir, lab, config.REPORTS_DIR / f"weak_{lab}.png")
            if p:
                print("montage:", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
