"""Metrics + plots for (out-of-fold) predictions, broken down by label source and scene.

Input is a predictions CSV written by ``train`` with columns
``chip_id, scene_id, label_source, y_true, y_pred, prob_<class>...``.

CLI::

    python -m sar_aircraft.evaluate --pred work/reports/is_aircraft_gbm_oof_predictions.csv --job is_aircraft

Writes ``<prefix>_metrics.json``, ``<prefix>_confusion.png`` (and ``<prefix>_roc.png`` for Job A)
under ``work/reports/``.

IMPORTANT: when the evaluation labels are ``weak`` (rule-based, from geometry), the numbers
measure *agreement with the heuristic labeller*, not accuracy w.r.t. real aircraft. Only the
``by_label_source.human`` block approximates true accuracy (and only if humans labeled a
representative sample).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from . import config
from .datasets import class_names

WEAK_WARNING = ("WARNING: evaluation labels include WEAK (rule-based, geometry-derived) labels. "
                "Metrics on weak labels measure agreement with the heuristic, NOT true accuracy.")


def compute_metrics(y_true, y_pred, proba: np.ndarray | None, names: list[str]) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    labels = list(range(len(names)))
    out = {"n": int(len(y_true)), "support": {n: int((y_true == i).sum()) for i, n in enumerate(names)}}
    if len(y_true) == 0:
        return out
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out["accuracy"] = float(accuracy_score(y_true, y_pred))
    present = [i for i in labels if (y_true == i).any()]
    out["macro_f1"] = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    out["balanced_accuracy"] = float(np.mean([r[i] for i in present]))
    out["per_class"] = {names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                   "support": int(s[i])} for i in labels}
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    out["chance_macro_f1_majority"] = float(
        f1_score(y_true, np.full_like(y_true, np.bincount(y_true).argmax()), labels=present,
                 average="macro", zero_division=0))
    if proba is not None and len(present) == len(names):
        try:
            if len(names) == 2:
                out["roc_auc"] = float(roc_auc_score(y_true, proba[:, 1]))
            else:
                out["roc_auc_ovr_macro"] = float(roc_auc_score(y_true, proba, multi_class="ovr", labels=labels))
        except ValueError:
            pass
    return out


def _proba(df: pd.DataFrame, names) -> np.ndarray | None:
    cols = [f"prob_{n}" for n in names]
    return df[cols].to_numpy(float) if all(c in df for c in cols) else None


def evaluate_predictions(pred: pd.DataFrame, job: str, out_prefix: Path | str | None = None,
                         plots: bool = True, verbose: bool = True) -> dict:
    names = class_names(job)
    res = {"job": job, "classes": names, "overall": compute_metrics(pred.y_true, pred.y_pred, _proba(pred, names), names)}
    src = pred.get("label_source", pd.Series(["weak"] * len(pred))).fillna("weak")
    res["label_source_counts"] = src.value_counts().to_dict()
    res["by_label_source"] = {s: compute_metrics(g.y_true, g.y_pred, _proba(g, names), names)
                              for s, g in pred.assign(label_source=src).groupby("label_source")}
    if "scene_id" in pred:
        res["by_scene"] = {s: compute_metrics(g.y_true, g.y_pred, _proba(g, names), names)
                           for s, g in pred.groupby("scene_id")}
    res["weak_label_warning"] = bool((src == "weak").any())
    if res["weak_label_warning"]:
        res["warning"] = WEAK_WARNING
        if verbose:
            print(WEAK_WARNING, file=sys.stderr)
    if out_prefix is not None:
        out_prefix = Path(out_prefix)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        Path(f"{out_prefix}_metrics.json").write_text(json.dumps(res, indent=2))
        if plots:
            res["plots"] = _plots(pred, names, out_prefix)
            Path(f"{out_prefix}_metrics.json").write_text(json.dumps(res, indent=2))
    if verbose:
        print(format_summary(res))
    return res


def _plots(pred, names, prefix) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    cm = np.array(confusion_matrix(pred.y_true, pred.y_pred, labels=list(range(len(names)))))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(len(names)), names, rotation=20)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("label")
    ax.set_title(Path(prefix).name, fontsize=9)
    fig.tight_layout()
    p = f"{prefix}_confusion.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)
    proba = _proba(pred, names)
    if len(names) == 2 and proba is not None and pred.y_true.nunique() == 2:
        fig, ax = plt.subplots(figsize=(4, 4))
        src = pred.get("label_source", pd.Series(["weak"] * len(pred))).fillna("weak")
        for s in ["all"] + sorted(src.unique()):
            g = pred if s == "all" else pred[src == s]
            if g.y_true.nunique() < 2:
                continue
            fpr, tpr, _ = roc_curve(g.y_true, g[f"prob_{names[1]}"])
            ax.plot(fpr, tpr, label=f"{s} (AUC {roc_auc_score(g.y_true, g[f'prob_{names[1]}']):.3f}, n={len(g)})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_title(Path(prefix).name, fontsize=9)
        fig.tight_layout()
        p = f"{prefix}_roc.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        paths.append(p)
    return paths


def format_summary(res: dict) -> str:
    def line(name, m):
        if not m.get("n") or "macro_f1" not in m:
            return f"  {name:<28} n={m.get('n', 0)}"
        auc = m.get("roc_auc", m.get("roc_auc_ovr_macro"))
        return (f"  {name:<28} n={m['n']:<6} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
                f"balAcc={m['balanced_accuracy']:.3f}" + (f" AUC={auc:.3f}" if auc is not None else "")
                + f"  (majority-class macroF1={m['chance_macro_f1_majority']:.3f})")
    out = [f"[{res['job']}] classes={res['classes']}", line("overall", res["overall"])]
    for k, m in res.get("by_label_source", {}).items():
        out.append(line(f"label_source={k}", m))
    for k, m in res.get("by_scene", {}).items():
        out.append(line(f"scene={k[:20]}", m))
    if "per_class" in res["overall"]:
        for c, m in res["overall"]["per_class"].items():
            out.append(f"    {c:<14} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="predictions CSV from sar_aircraft.train")
    ap.add_argument("--job", required=True, choices=["is_aircraft", "size_class"])
    ap.add_argument("--out-prefix", default=None, help="default: work/reports/<pred stem>")
    a = ap.parse_args(argv)
    pred = pd.read_csv(a.pred)
    prefix = a.out_prefix or str(config.REPORTS_DIR / Path(a.pred).stem.replace("_oof_predictions", ""))
    evaluate_predictions(pred, a.job, prefix)


if __name__ == "__main__":
    main()
