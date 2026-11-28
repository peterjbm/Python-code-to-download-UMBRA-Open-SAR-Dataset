"""Labeled-chip tables, feature/tensor computation and a torch Dataset with SAR-valid augmentation.

Label resolution
    ``labels.csv`` may hold several rows for one chip; a ``human`` row always wins over ``weak``
    (then the highest ``confidence``). Rows with ``is_aircraft == "unknown"`` are dropped.
    Job ``is_aircraft``: target = index in ``config.IS_AIRCRAFT_CLASSES`` (0 non_aircraft, 1 aircraft).
    Job ``size_class``: aircraft rows with a valid ``size_class`` only; target = index in
    ``config.SIZE_CLASSES``.

Augmentation (why not 90 degree rotations)
    In an SLC the two axes are physically different: rows are *range* (time delay; layover points
    toward the sensor, shadows fall away from it, resolution set by bandwidth) and columns are
    *azimuth* (Doppler / look angle; resolution set by the aperture). A 90 degree rotation swaps
    them and produces images no sensor could have collected; a range flip reverses near/far range
    and therefore the layover/shadow direction. Valid choices used here:

    * **azimuth flip** (mirror along columns) = the same scene imaged with the opposite
      along-track direction. In the spectrum this maps f -> -f, so the sub-aperture channels are
      **reversed in order** and the azimuth phase difference is conjugated (sin channel negated).
    * **small translations** (<= ``max_shift`` px, circular): detection centring is imperfect.
    * **amplitude scaling**: per-chip dB normalisation removes absolute gain, so we jitter the
      normalised dB contrast (x0.9-1.1) and offset (+-1 dB) to cover calibration/SCR variability.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import features as F

JOBS = ("is_aircraft", "size_class")


def class_names(job: str) -> list[str]:
    return list(config.IS_AIRCRAFT_CLASSES) if job == "is_aircraft" else list(config.SIZE_CLASSES)


# --------------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------------
def resolve_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per chip: human beats cluster beats weak, then higher confidence."""
    lab = labels.copy()
    lab["label_source"] = lab.get("label_source", "weak").fillna("weak").astype(str).str.strip().str.lower()
    lab["_prio"] = lab["label_source"].map({"human": 2, "cluster": 1}).fillna(0).astype(int)
    lab["_conf"] = pd.to_numeric(lab.get("confidence", np.nan), errors="coerce").fillna(0.0)
    lab = lab.sort_values(["chip_id", "_prio", "_conf"], ascending=[True, False, False])
    return lab.drop_duplicates("chip_id", keep="first").drop(columns=["_prio", "_conf"])


def load_table(job: str, work_dir: Path | str | None = None, manifest_path=None, labels_path=None) -> pd.DataFrame:
    """Manifest joined with resolved labels and an integer ``target`` column for ``job``."""
    work_dir = Path(work_dir) if work_dir is not None else config.WORK_DIR
    manifest_path = Path(manifest_path) if manifest_path else work_dir / "chips" / "manifest.csv"
    labels_path = Path(labels_path) if labels_path else work_dir / "chips" / "labels.csv"
    man = pd.read_csv(manifest_path)
    lab = resolve_labels(pd.read_csv(labels_path, dtype={"size_class": str, "is_aircraft": str}))
    lab = lab.drop(columns=[c for c in ("scene_id", "path") if c in lab.columns])
    df = man.merge(lab, on="chip_id", how="inner")
    df["is_aircraft"] = df["is_aircraft"].fillna("unknown").astype(str).str.strip().str.lower()
    df = df[df["is_aircraft"].isin(config.IS_AIRCRAFT_CLASSES)].copy()
    if job == "is_aircraft":
        df["target"] = df["is_aircraft"].map({c: i for i, c in enumerate(config.IS_AIRCRAFT_CLASSES)})
    elif job == "size_class":
        df["size_class"] = df["size_class"].fillna("").astype(str).str.strip().str.lower()
        df = df[(df["is_aircraft"] == "aircraft") & df["size_class"].isin(config.SIZE_CLASSES)].copy()
        df["target"] = df["size_class"].map({c: i for i, c in enumerate(config.SIZE_CLASSES)})
    else:
        raise ValueError(f"unknown job {job!r}")
    df["target"] = df["target"].astype(int)
    df["chips_dir"] = str(Path(manifest_path).parent)
    return df.reset_index(drop=True)


def load_slc(chips_dir: Path | str, rel_path: str) -> np.ndarray:
    with np.load(Path(chips_dir) / rel_path) as z:
        return z["slc"].astype(np.complex64)


# --------------------------------------------------------------------------------------------
# features / tensors (parallel + cached)
# --------------------------------------------------------------------------------------------
def _feat_worker(args):
    chips_dir, rel, row_ss, col_ss, k, groups = args
    return F.handcrafted_features(load_slc(chips_dir, rel), k=k, row_ss=row_ss, col_ss=col_ss, groups=groups)


def _tensor_worker(args):
    chips_dir, rel, k, ds, rm, rss, css = args
    return F.to_tensor(load_slc(chips_dir, rel), k=k, downsample=ds, resample_m=rm, row_ss=rss, col_ss=css)


def _cache_path(cache_dir, kind, df, params) -> Path | None:
    if cache_dir is None:
        return None
    h = hashlib.sha1((",".join(df["chip_id"]) + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16]
    return Path(cache_dir) / f"{kind}_{h}.npz"


def _map(fn, items, workers):
    if workers <= 1 or len(items) < 64:
        return [fn(a) for a in items]
    import multiprocessing as mp
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:  # fork + torch threads can deadlock
        return list(ex.map(fn, items, chunksize=32))


def feature_matrix(df: pd.DataFrame, k: int = 4, groups=F.DEFAULT_GROUPS, use_geometry: bool = False,
                   workers: int = 4, cache_dir=None) -> pd.DataFrame:
    """Handcrafted features (one row per chip). ``use_geometry`` appends label-derived
    ``geo_length_m``/``geo_width_m`` -- circular w.r.t. weak labels, report separately."""
    groups = tuple(g for g in groups if g != "geo")
    cp = _cache_path(cache_dir, "feat", df, {"k": k, "groups": groups, "v": 1})
    if cp is not None and cp.exists():
        z = np.load(cp, allow_pickle=True)
        X = pd.DataFrame(z["X"], columns=list(z["cols"]))
    else:
        items = [(r.chips_dir, r.path, getattr(r, "row_ss", np.nan), getattr(r, "col_ss", np.nan), k, groups)
                 for r in df.itertuples()]
        X = pd.DataFrame(_map(_feat_worker, items, workers))
        if cp is not None:
            cp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cp, X=X.to_numpy(np.float64), cols=np.array(X.columns))
    if use_geometry:
        for c in F.GEOMETRY_COLUMNS:
            X[f"geo_{c}"] = pd.to_numeric(df[c], errors="coerce").to_numpy() if c in df else np.nan
    return X


def tensor_array(df: pd.DataFrame, k: int = 4, downsample: int = 2, workers: int = 4, cache_dir=None,
                 resample_m: float | None = None) -> np.ndarray:
    """Stacked ``features.to_tensor`` arrays; ``resample_m`` -> common metric pixel (uses row_ss/col_ss)."""
    cp = _cache_path(cache_dir, "tensor", df, {"k": k, "ds": downsample, "rm": resample_m, "v": 1})
    if cp is not None and cp.exists():
        return np.load(cp)["T"]
    items = [(r.chips_dir, r.path, k, downsample, resample_m, float(getattr(r, "row_ss", 1.0)),
              float(getattr(r, "col_ss", 1.0))) for r in df.itertuples()]
    T = np.stack(_map(_tensor_worker, items, workers))
    if cp is not None:
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cp, T=T)
    return T


def aux_array(df: pd.DataFrame) -> np.ndarray:
    """Per-chip scalars for the CNN head: sample spacing (m), so pixel extent can become metres."""
    cols = [pd.to_numeric(df[c], errors="coerce").fillna(1.0).to_numpy() if c in df else np.ones(len(df))
            for c in ("row_ss", "col_ss")]
    return np.stack(cols, 1).astype(np.float32)


def confidence_weights(df: pd.DataFrame, floor: float = 0.1) -> np.ndarray:
    """Per-sample weight from labels.csv ``confidence`` (human labels -> 1.0; NaN -> 1.0)."""
    c = pd.to_numeric(df.get("confidence", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(float)
    c = np.where(np.isfinite(c), c, 1.0)
    if "label_source" in df:
        c = np.where(df["label_source"].to_numpy() == "human", 1.0, c)
    return np.clip(c, floor, 1.0).astype(np.float32)


def class_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    """Balanced inverse-frequency weights (mean weight over samples = 1)."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.where(cnt > 0, len(y) / (n_classes * np.maximum(cnt, 1)), 0.0)
    return w.astype(np.float32)


# --------------------------------------------------------------------------------------------
# torch dataset
# --------------------------------------------------------------------------------------------
def augment_tensor(t: np.ndarray, rng: np.random.Generator, k: int = 4, max_shift: int = 3,
                   phase: bool = True) -> np.ndarray:
    """SAR-valid augmentation of one ``features.to_tensor`` array (see module docstring)."""
    t = t.copy()
    if rng.random() < 0.5:  # azimuth flip
        t = t[:, :, ::-1].copy()
        t[1:1 + k] = t[1:1 + k][::-1].copy()  # look order reverses (f -> -f)
        if phase:
            t[-1] = -t[-1]  # phase difference conjugated
    if max_shift:
        dr, dc = rng.integers(-max_shift, max_shift + 1, size=2)
        t = np.roll(t, (int(dr), int(dc)), axis=(1, 2))
    g = rng.uniform(0.9, 1.1)
    off = rng.uniform(-0.05, 0.05)  # +-1 dB in /20 units
    t[: 1 + k] = t[: 1 + k] * g + off
    return t


try:
    import torch
    from torch.utils.data import Dataset

    class ChipTensorDataset(Dataset):
        def __init__(self, tensors: np.ndarray, y: np.ndarray, aux: np.ndarray | None = None,
                     augment: bool = False, k: int = 4, seed: int = 0, phase: bool = True,
                     weights: np.ndarray | None = None):
            self.t = tensors
            self.w = np.ones(len(y), np.float32) if weights is None else np.asarray(weights, np.float32)
            self.y = np.asarray(y, dtype=np.int64)
            self.aux = aux if aux is not None else np.zeros((len(y), 0), np.float32)
            self.augment, self.k, self.phase = augment, k, phase
            self.rng = np.random.default_rng(seed)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            t = self.t[i]
            if self.augment:
                t = augment_tensor(t, self.rng, k=self.k, phase=self.phase)
            return torch.from_numpy(np.ascontiguousarray(t)), torch.from_numpy(self.aux[i]), int(self.y[i]), float(self.w[i])
except ImportError:  # pragma: no cover - torch optional for the GBM path
    ChipTensorDataset = None


# --------------------------------------------------------------------------------------------
# synthetic SLC chips (tests / demos; no network, no other modules)
# --------------------------------------------------------------------------------------------
def _spectral_image(points, size: int, band: float, rng) -> np.ndarray:
    """Band-limited SLC of point scatterers. ``points``: (row, col, amp_img, fc, sigma) where the
    azimuth (column) frequency response is exp(-0.5((f-fc)/sigma)^2) (sigma=inf -> isotropic)."""
    f = np.fft.fftshift(np.fft.fftfreq(size))
    win = (np.abs(f) < band / 2) * (0.54 + 0.46 * np.cos(2 * np.pi * f / band))
    S = np.zeros((size, size), complex)
    norm = win.sum() ** 2 / size ** 2
    for r, c, a, fc, sig in points:
        resp = np.ones(size) if not np.isfinite(sig) else np.exp(-0.5 * ((f - fc) / sig) ** 2)
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi))
        S += (a / norm * ph) * np.outer(win * np.exp(-2j * np.pi * f * r), win * resp * np.exp(-2j * np.pi * f * c))
    return np.fft.ifft2(np.fft.ifftshift(S))


def _clutter(size, band, rng, power=1.0):
    f = np.fft.fftshift(np.fft.fftfreq(size))
    win = (np.abs(f) < band / 2) * (0.54 + 0.46 * np.cos(2 * np.pi * f / band))
    w2 = np.outer(win, win)
    S = (rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))) * w2
    img = np.fft.ifft2(np.fft.ifftshift(S))
    return img * np.sqrt(power / np.mean(np.abs(img) ** 2))


def synthetic_chip(kind: str, rng: np.random.Generator, size: int = 128, ss: float = 0.5,
                   length_m: float | None = None, band: float = 0.8) -> np.ndarray:
    """``kind`` in {aircraft, speckle, iso_blob, line, iso_points}. Aircraft = cross/plus layout
    (fuselage + wings + tail) of strong *anisotropic* scatterers (each bright only over part of the
    azimuth aperture, random look centre); non-aircraft targets are isotropic."""
    c0 = size / 2 + rng.uniform(-2, 2, 2)
    pts = []
    if kind == "aircraft":
        L = (length_m if length_m else rng.uniform(12, 55)) / ss
        span = L * rng.uniform(0.8, 1.1)
        th = rng.uniform(0, np.pi)
        u_dir = np.array([np.cos(th), np.sin(th)])
        v_dir = np.array([-np.sin(th), np.cos(th)])
        coords = [u_dir * t for t in np.linspace(-L / 2, L / 2, max(4, int(L / 3)))]
        coords += [u_dir * (0.1 * L) + v_dir * t for t in np.linspace(-span / 2, span / 2, max(4, int(span / 3)))]
        coords += [u_dir * (-0.45 * L) + v_dir * t for t in np.linspace(-0.18 * span, 0.18 * span, 3)]
        for xy in coords:
            a = 10 ** (rng.uniform(15, 28) / 20)
            pts.append((c0[0] + xy[0], c0[1] + xy[1], a, rng.uniform(-0.3, 0.3), rng.uniform(0.04, 0.1)))
    elif kind == "iso_blob":
        rad = rng.uniform(3, 14) / ss
        for _ in range(int(rng.integers(80, 200))):
            rr, ang = rad * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
            pts.append((c0[0] + rr * np.cos(ang), c0[1] + rr * np.sin(ang), 10 ** (rng.uniform(10, 20) / 20), 0, np.inf))
    elif kind == "line":
        th = rng.uniform(0, np.pi)
        Ln = rng.uniform(20, 60) / ss
        for t in np.linspace(-Ln / 2, Ln / 2, int(Ln / 2)):
            pts.append((c0[0] + t * np.cos(th), c0[1] + t * np.sin(th), 10 ** (rng.uniform(15, 25) / 20), 0, np.inf))
    elif kind == "iso_points":
        for _ in range(int(rng.integers(1, 6))):
            pts.append((c0[0] + rng.normal(0, 4), c0[1] + rng.normal(0, 4), 10 ** (rng.uniform(18, 30) / 20), 0, np.inf))
    elif kind == "speckle":
        pts.append((c0[0], c0[1], 10 ** (rng.uniform(12, 20) / 20), 0, np.inf))
    else:
        raise ValueError(kind)
    img = _clutter(size, band, rng) + _spectral_image(pts, size, band, rng)
    return img.astype(np.complex64)


def make_synthetic_workdir(work_dir: Path | str, n_scenes: int = 3, n_per_scene: int = 60, seed: int = 0,
                           ss: float = 0.5, frac_aircraft: float = 0.4, frac_human: float = 0.2,
                           frac_unknown: float = 0.05) -> Path:
    """Write ``chips/<scene>/<chip>.npz``, ``chips/manifest.csv`` and ``chips/labels.csv``."""
    rng = np.random.default_rng(seed)
    chips = Path(work_dir) / "chips"
    man, lab = [], []
    non_kinds = ["speckle", "iso_blob", "line", "iso_points"]
    for s in range(n_scenes):
        scene = f"synth_scene_{s:02d}"
        (chips / scene).mkdir(parents=True, exist_ok=True)
        for j in range(n_per_scene):
            row, col = int(rng.integers(0, 20000)), int(rng.integers(0, 20000))
            cid = f"{scene}_{row:06d}_{col:06d}"
            is_ac = rng.random() < frac_aircraft
            L = float(rng.choice([rng.uniform(10, 18), rng.uniform(22, 38), rng.uniform(43, 58)])) if is_ac else np.nan
            slc = synthetic_chip("aircraft" if is_ac else str(rng.choice(non_kinds)), rng, ss=ss, length_m=L)
            np.savez_compressed(chips / scene / f"{cid}.npz", slc=slc)
            pdb = float(10 * np.log10(np.abs(slc).max() ** 2))
            man.append(dict(chip_id=cid, scene_id=scene, path=f"{scene}/{cid}.npz", row=row, col=col,
                            lat=np.nan, lon=np.nan, row_ss=ss, col_ss=ss, peak_db=pdb, cfar_snr_db=pdb,
                            blob_area_px=0))
            size = ""
            if is_ac:
                size = "small" if L < config.SIZE_BOUNDS_M[0] else ("medium" if L < config.SIZE_BOUNDS_M[1] else "large")
            label = "aircraft" if is_ac else "non_aircraft"
            if rng.random() < frac_unknown:
                label, size = "unknown", ""
            lab.append(dict(chip_id=cid, is_aircraft=label, size_class=size,
                            length_m=L * rng.uniform(0.9, 1.1) if is_ac else rng.uniform(1, 30),
                            width_m=L * rng.uniform(0.7, 1.0) if is_ac else rng.uniform(1, 10),
                            label_source="human" if rng.random() < frac_human else "weak",
                            confidence=round(float(rng.uniform(0.5, 1.0)), 3)))
    pd.DataFrame(man).to_csv(chips / "manifest.csv", index=False)
    pd.DataFrame(lab).to_csv(chips / "labels.csv", index=False)
    return Path(work_dir)
