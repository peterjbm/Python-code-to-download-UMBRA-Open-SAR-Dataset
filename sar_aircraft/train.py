"""Train + evaluate a classifier with scene-level cross-validation.

CLI::

    python -m sar_aircraft.train --job {is_aircraft,size_class} --model {gbm,cnn}
        [--epochs 40] [--use-geometry] [--folds 5] [--feature-groups amp,sa,rs,ph,tx,shape]
        [--work-dir work] [--seed 0] [--max-chips N] [--tag NAME]

Procedure
    1. Load manifest + labels (human overrides weak, ``unknown`` dropped; Job B = aircraft only).
    2. Groups for splitting = ``scene_id``. If only ONE scene is present, a spatially blocked split
       (``scene_id`` + ``tile_px`` x ``tile_px`` tiles of the full-scene row/col) is used instead and a
       loud warning is printed (nearby chips can still share clutter/targets across tile borders).
    3. Out-of-fold (OOF) predictions with ``StratifiedGroupKFold`` over the groups: no group is ever
       in both train and test. Inside each training fold one more group-split carves out a
       validation set for early stopping (GBM: best boosting iteration by val log-loss; CNN: best
       epoch by val loss, patience ``--patience``).
    4. OOF predictions are evaluated (``evaluate.py``) -> ``work/reports/<name>_*``.
    5. A final model is fit on all chips (again with a grouped validation split for early
       stopping) and saved to ``work/models/<name>.(joblib|pt)`` + ``<name>.json`` (config + OOF
       metrics). ``<name> = <job>_<model>[_geom][_<tag>]``.

``--use-geometry`` (GBM only) appends label-derived ``length_m``/``width_m``. The weak labels are
computed from exactly this geometry, so with weak labels this makes the task close to circular --
it is off by default and should be reported side by side with the default. For the same reason
the trainer never reads ``work/chips/weak_features.csv`` (aircraft_score etc.) or the
``detections.csv`` blob_* / bg_db columns. The image-derived ``shape_`` feature group overlaps what
the weak rules measure; ``--feature-groups sa,rs,ph`` gives a "physics only" (sub-aperture +
phase) model that is the least circular check.

Samples are weighted by balanced class weight x labels.csv ``confidence`` (human = 1.0).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config
from . import datasets as D
from . import features as F
from . import models as M
from .evaluate import evaluate_predictions


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------------------------
def make_groups(df: pd.DataFrame, tile_px: int = 4096) -> tuple[np.ndarray, str]:
    scenes = df["scene_id"].astype(str)
    if scenes.nunique() >= 2:
        return scenes.to_numpy(), "scene"
    tiles = (df["row"] // tile_px).astype(int).astype(str) + "_" + (df["col"] // tile_px).astype(int).astype(str)
    msg = ("!" * 78 + "\n!!! ONLY ONE SCENE PRESENT: falling back to a SPATIALLY BLOCKED split "
           f"({tile_px}x{tile_px} px tiles).\n!!! Train/test chips come from the same collect; metrics "
           "will be optimistic vs. a scene-level split.\n" + "!" * 78)
    log(msg)
    return (scenes + "_t" + tiles).to_numpy(), "spatial_block"


def group_split(y, groups, n_splits, seed):
    """List of (train_idx, test_idx); groups never straddle. Falls back to stratified K-fold
    only if there is a single group (logged)."""
    ug = np.unique(groups)
    n_splits = int(min(n_splits, len(ug)))
    if n_splits < 2:
        log("WARNING: single group -> plain stratified split (no group separation possible)")
        n = int(max(2, min(n_splits if n_splits >= 2 else 5, np.bincount(y).min() if len(np.unique(y)) > 1 else 2)))
        return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def inner_val_split(y, groups, seed):
    """(fit_idx, val_idx) for early stopping, grouped, ~20-33% val."""
    ug = np.unique(groups)
    if len(ug) >= 2:
        tr, va = group_split(y, groups, min(5, len(ug)), seed)[0]
        return tr, va
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    k = max(1, len(y) // 5)
    return np.sort(idx[k:]), np.sort(idx[:k])


# --------------------------------------------------------------------------------------------
# GBM
# --------------------------------------------------------------------------------------------
def _full_proba(model, X, n_classes):
    p = model.predict_proba(X)
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_.astype(int)] = p
    return out


def fit_gbm(X, y, groups, n_classes, seed, max_iter=300, threads=2, sw=None):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(threads):  # OpenMP spin-waiting is very slow on a shared, loaded CPU
        return _fit_gbm(X, y, groups, n_classes, seed, max_iter, sw)


def _fit_gbm(X, y, groups, n_classes, seed, max_iter=300, sw=None):
    """Sample weight = balanced class weight x label confidence (``sw``)."""
    sw = np.ones(len(y)) if sw is None else sw
    fit, val = inner_val_split(y, groups, seed)
    w = D.class_weights(y[fit], n_classes)[y[fit]] * sw[fit]
    m = M.make_gbm(n_classes, max_iter=max_iter, seed=seed)
    m.fit(X[fit], y[fit], sample_weight=w)
    vmask = np.isin(y[val], m.classes_)
    yv = np.searchsorted(m.classes_, y[val][vmask])
    best = M.best_gbm_iteration(m, X[val][vmask], yv, n_classes) if vmask.sum() else max_iter
    final = M.make_gbm(n_classes, max_iter=best, seed=seed)
    final.fit(X, y, sample_weight=D.class_weights(y, n_classes)[y] * sw)
    return final, {"best_iter": int(best)}


# --------------------------------------------------------------------------------------------
# CNN
# --------------------------------------------------------------------------------------------
def fit_cnn(T, A, y, groups, n_classes, seed, epochs=40, patience=8, batch_size=64, lr=2e-3,
            k=4, verbose=True, sw=None):
    """Loss = class-weighted cross-entropy x per-sample label confidence (``sw``)."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)
    fit, val = inner_val_split(y, groups, seed)
    model = M.SmallSARNet(T.shape[1], n_classes, n_aux=A.shape[1])
    cw = torch.tensor(D.class_weights(y[fit], n_classes))
    crit = nn.CrossEntropyLoss(weight=cw, reduction="none")
    sw = np.ones(len(y), np.float32) if sw is None else np.asarray(sw, np.float32)
    crit_val = nn.CrossEntropyLoss(weight=torch.tensor(D.class_weights(y, n_classes)), reduction="sum")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    # >= ~8 optimizer steps per epoch so BatchNorm running statistics converge on small sets
    batch_size = int(min(batch_size, max(16, len(fit) // 8)))
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(D.ChipTensorDataset(T[fit], y[fit], A[fit], augment=True, k=k, seed=seed,
                                          weights=sw[fit]),
                    batch_size=batch_size, shuffle=True, generator=g, drop_last=len(fit) > batch_size)
    Tv, Av, yv = torch.from_numpy(T[val]), torch.from_numpy(A[val]), torch.from_numpy(y[val].astype(np.int64))
    best, best_state, best_ep, bad, hist = np.inf, None, 0, 0, []
    # BatchNorm running stats are unstable in the first epochs on small data (val loss spikes),
    # so early stopping is only allowed after a burn-in.
    min_epochs = min(epochs, max(10, epochs // 2))
    for ep in range(epochs):
        model.train()
        tl = 0.0
        for xb, ab, yb, wb in dl:
            opt.zero_grad()
            loss = (crit(model(xb, ab), yb) * wb.float()).sum() / (cw[yb] * wb.float()).sum()
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb)
        sched.step()
        recalibrate_bn(model, T[fit], A[fit])
        with torch.no_grad():
            vl = float(crit_val(model(Tv, Av), yv)) / max(len(yv), 1)
        hist.append({"epoch": ep + 1, "train_loss": tl / len(fit), "val_loss": vl})
        if vl < best - 1e-4 or best_state is None or ep < 4:
            best, best_ep, bad = vl, ep + 1, 0
            best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose:
            log(f"    epoch {ep + 1:3d} train_loss={tl / len(fit):.4f} val_loss={vl:.4f}")
        if bad >= patience and ep + 1 >= min_epochs:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_ep, "best_val_loss": best, "history": hist}


def recalibrate_bn(model, T, A, batch=256):
    """Re-estimate BatchNorm running statistics with an exact average over ``T`` (train mode,
    no grad). With few optimizer steps per epoch the EMA running stats lag far behind the
    weights, which makes eval-mode predictions (and val-loss early stopping) meaningless."""
    import torch
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
    model.train()
    with torch.no_grad():
        for i in range(0, len(T), batch):
            model(torch.from_numpy(T[i:i + batch]), torch.from_numpy(A[i:i + batch]))
    for m, mo in zip(bns, saved):
        m.momentum = mo
    model.eval()


def predict_cnn(model, T, A, batch=256):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(T), batch):
            out.append(torch.softmax(model(torch.from_numpy(T[i:i + batch]), torch.from_numpy(A[i:i + batch])), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, model.head[-1].out_features))


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------
def run(job: str, model: str, work_dir=None, epochs: int = 40, use_geometry: bool = False, folds: int = 5,
        feature_groups=F.DEFAULT_GROUPS, k: int = 4, downsample: int = 2, seed: int = 0, workers: int = 4,
        patience: int = 8, batch_size: int = 128, tile_px: int = 4096, max_chips: int | None = None,
        tag: str | None = None, resample_m: float | None = None, threads: int = 2, confidence_weighting: bool = True, plots: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    work_dir = Path(work_dir) if work_dir is not None else config.WORK_DIR
    if model == "cnn" and use_geometry:
        log("NOTE: --use-geometry only affects the GBM; ignored for the CNN.")
        use_geometry = False
    names = D.class_names(job)
    nc = len(names)
    df = D.load_table(job, work_dir)
    if max_chips and len(df) > max_chips:
        df = df.groupby("target", group_keys=False).apply(
            lambda g: g.sample(max(1, int(round(max_chips * len(g) / len(df)))), random_state=seed)).reset_index(drop=True)
    y = df["target"].to_numpy()
    counts = {names[i]: int((y == i).sum()) for i in range(nc)}
    log(f"[{job}/{model}] {len(df)} labeled chips from {df.scene_id.nunique()} scene(s); classes {counts}; "
        f"label_source {df.label_source.value_counts().to_dict()}")
    if len(np.unique(y)) < 2:
        raise SystemExit(f"need >= 2 classes for {job}, got {counts}")
    groups, split_mode = make_groups(df, tile_px)
    sw = D.confidence_weights(df) if confidence_weighting else np.ones(len(df), np.float32)
    cache = work_dir / "cache"
    tf = time.time()
    if model == "gbm":
        Xdf = D.feature_matrix(df, k=k, groups=feature_groups, use_geometry=use_geometry, workers=workers, cache_dir=cache)
        X = Xdf.to_numpy(np.float64)
        feat_info = {"feature_names": list(Xdf.columns), "n_features": X.shape[1]}
    else:
        import torch
        torch.set_num_threads(max(1, threads))
        T = D.tensor_array(df, k=k, downsample=downsample, workers=workers, cache_dir=cache,
                           resample_m=resample_m)
        A = D.aux_array(df)
        feat_info = {"channels": F.tensor_channel_names(k), "tensor_shape": list(T.shape[1:])}
    t_feat = time.time() - tf
    log(f"  features: {t_feat:.1f}s")

    splits = group_split(y, groups, folds, seed)
    proba = np.full((len(df), nc), np.nan)
    fold_info = []
    tt = time.time()
    for fi, (tr, te) in enumerate(splits):
        log(f"  fold {fi + 1}/{len(splits)}: train {len(tr)} ({len(np.unique(groups[tr]))} groups), "
            f"test {len(te)} ({len(np.unique(groups[te]))} groups)")
        if model == "gbm":
            m, info = fit_gbm(X[tr], y[tr], groups[tr], nc, seed, threads=threads, sw=sw[tr])
            proba[te] = _full_proba(m, X[te], nc)
        else:
            m, info = fit_cnn(T[tr], A[tr], y[tr], groups[tr], nc, seed, epochs=epochs, patience=patience,
                              batch_size=batch_size, k=k, verbose=verbose, sw=sw[tr])
            proba[te] = predict_cnn(m, T[te], A[te])
            info = {kk: v for kk, v in info.items() if kk != "history"}
        fold_info.append({"fold": fi, "test_groups": sorted(map(str, np.unique(groups[te]))), **info})
    t_cv = time.time() - tt

    name = f"{job}_{model}" + ("_geom" if use_geometry else "") + (f"_{tag}" if tag else "")
    reports = work_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame({"chip_id": df.chip_id, "scene_id": df.scene_id, "label_source": df.label_source,
                         "y_true": y, "y_pred": proba.argmax(1)})
    for i, n in enumerate(names):
        pred[f"prob_{n}"] = proba[:, i]
    pred_path = reports / f"{name}_oof_predictions.csv"
    pred.to_csv(pred_path, index=False)
    metrics = evaluate_predictions(pred, job, reports / name, plots=plots, verbose=verbose)

    # final model on everything
    tfin = time.time()
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    if model == "gbm":
        import joblib
        fm, finfo = fit_gbm(X, y, groups, nc, seed, threads=threads, sw=sw)
        mpath = models_dir / f"{name}.joblib"
        joblib.dump({"model": fm, "feature_names": feat_info["feature_names"], "classes": names, "k": k,
                     "feature_groups": list(feature_groups), "use_geometry": use_geometry}, mpath)
        n_params = None
    else:
        import torch
        fm, finfo = fit_cnn(T, A, y, groups, nc, seed, epochs=epochs, patience=patience,
                            batch_size=batch_size, k=k, verbose=False, sw=sw)
        mpath = models_dir / f"{name}.pt"
        torch.save({"state_dict": fm.state_dict(), "in_ch": T.shape[1], "n_classes": nc, "n_aux": A.shape[1],
                    "classes": names, "k": k, "downsample": downsample, "resample_m": resample_m, "channels": feat_info["channels"]}, mpath)
        n_params = M.count_params(fm)
        finfo = {kk: v for kk, v in finfo.items() if kk != "history"}
    t_final = time.time() - tfin

    summary = {
        "name": name, "job": job, "model": model, "classes": names, "class_counts": counts,
        "n_chips": int(len(df)), "n_scenes": int(df.scene_id.nunique()), "split_mode": split_mode,
        "n_folds": len(splits), "confidence_weighting": confidence_weighting, "use_geometry": use_geometry, "feature_groups": list(feature_groups),
        "k_subapertures": k, "downsample": downsample, "resample_m": resample_m, "epochs": epochs, "patience": patience, "seed": seed,
        "n_params": n_params, **feat_info, "folds": fold_info, "final_fit": finfo,
        "timing_s": {"features": round(t_feat, 1), "cv": round(t_cv, 1), "final_fit": round(t_final, 1),
                     "total": round(time.time() - t0, 1)},
        "label_source_counts": df.label_source.value_counts().to_dict(),
        "metrics_oof": {kk: metrics[kk] for kk in ("overall", "by_label_source", "by_scene") if kk in metrics},
        "weak_label_warning": metrics.get("warning"),
        "paths": {"model": str(mpath), "predictions": str(pred_path), "metrics": f"{reports / name}_metrics.json",
                  "plots": metrics.get("plots", [])},
    }
    Path(models_dir / f"{name}.json").write_text(json.dumps(summary, indent=2, default=str))
    log(f"  saved {mpath} ({summary['timing_s']['total']}s total)")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, choices=D.JOBS)
    ap.add_argument("--model", required=True, choices=["gbm", "cnn"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--use-geometry", action="store_true", help="GBM: add label-derived length_m/width_m (circular w/ weak labels)")
    ap.add_argument("--feature-groups", default=",".join(F.DEFAULT_GROUPS),
                    help=f"comma list from {F.FEATURE_GROUPS[:-1]}")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k", type=int, default=4, help="number of azimuth sub-apertures")
    ap.add_argument("--downsample", type=int, default=2, help="CNN input pooling (2 -> 64x64)")
    ap.add_argument("--resample-m", type=float, default=None,
                    help="CNN: resample chips to this metric pixel (m) and crop/pad to 64x64 (consistent scale across scenes)")
    ap.add_argument("--tile-px", type=int, default=4096, help="tile size for the single-scene spatial split")
    ap.add_argument("--no-confidence-weighting", action="store_true", help="ignore labels.csv confidence")
    ap.add_argument("--max-chips", type=int, default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--workers", type=int, default=4, help="processes for feature extraction")
    ap.add_argument("--threads", type=int, default=2,
                    help="BLAS/OpenMP/torch threads for training (2 is fastest on a shared 4-core box)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)
    groups = tuple(g.strip() for g in a.feature_groups.split(",") if g.strip())
    s = run(a.job, a.model, work_dir=a.work_dir, epochs=a.epochs, use_geometry=a.use_geometry, folds=a.folds,
            feature_groups=groups, k=a.k, downsample=a.downsample, seed=a.seed, workers=a.workers,
            patience=a.patience, batch_size=a.batch_size, tile_px=a.tile_px, max_chips=a.max_chips, tag=a.tag,
            resample_m=a.resample_m, threads=a.threads,
            confidence_weighting=not a.no_confidence_weighting)
    print(json.dumps({"name": s["name"], "overall": s["metrics_oof"]["overall"], "timing_s": s["timing_s"],
                      "n_params": s["n_params"]}, indent=2))


if __name__ == "__main__":
    main()
