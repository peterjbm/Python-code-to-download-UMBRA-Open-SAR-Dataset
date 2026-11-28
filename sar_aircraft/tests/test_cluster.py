"""Tests for unsupervised clustering and cluster-level label import (no network)."""
import numpy as np
import pandas as pd

from sar_aircraft import cluster as C
from sar_aircraft import datasets as D
from sar_aircraft.weak_labels import LABEL_COLUMNS, merge_labels, read_labels, write_labels


def test_per_scene_normalisation_removes_scene_offset():
    rng = np.random.default_rng(0)
    n = 300
    kind = rng.integers(0, 2, 2 * n)            # true target type
    scene = np.repeat(["a", "b"], n)
    X = pd.DataFrame({f"f{i}": kind * 2.0 + rng.normal(0, 0.5, 2 * n) for i in range(4)})
    X += np.where(scene == "b", 10.0, 0.0)[:, None]  # big scene-level offset
    for groups, expect_scene in ((None, True), (scene, False)):
        Z, _ = C.embed(X, groups=groups, n_components=3)
        lab, _, _ = C.cluster(Z, 2)
        agree_scene = max(np.mean(lab == (scene == "b")), np.mean(lab != (scene == "b")))
        agree_kind = max(np.mean(lab == kind), np.mean(lab != kind))
        if expect_scene:
            assert agree_scene > 0.95       # global normalisation clusters by scene
        else:
            assert agree_kind > 0.9         # per-scene normalisation recovers target type


def _write(tmp_path):
    cl = pd.DataFrame({"chip_id": [f"c{i}" for i in range(10)], "scene_id": "s",
                       "cluster": [0] * 5 + [1] * 5, "dist": [0, 1, 2, 3, 9, 0, 1, 2, 3, 9]})
    cl.to_csv(tmp_path / "clusters.csv", index=False)
    lab = pd.DataFrame({"chip_id": cl.chip_id, "is_aircraft": "unknown", "size_class": "",
                        "length_m": 30.0, "width_m": 25.0, "label_source": "weak", "confidence": 0.0})
    lab.loc[lab.chip_id == "c1", ["is_aircraft", "label_source", "confidence"]] = ["non_aircraft", "human", 1.0]
    lab.loc[lab.chip_id == "c0", ["size_class"]] = "medium"
    write_labels(lab[LABEL_COLUMNS], tmp_path / "labels.csv")
    pd.DataFrame({"cluster": [0, 1], "is_aircraft": ["aircraft", "mixed"]}).to_csv(tmp_path / "dec.csv", index=False)


def test_import_labels_core_members_only_and_keeps_human(tmp_path):
    _write(tmp_path)
    out = C.import_cluster_labels(tmp_path / "dec.csv", tmp_path / "clusters.csv", tmp_path / "labels.csv",
                                  core_pct=70)
    o = out.set_index("chip_id")
    assert o.loc["c1", "label_source"] == "human" and o.loc["c1", "is_aircraft"] == "non_aircraft"
    assert (o.loc[["c0", "c2"], "label_source"] == "cluster").all()
    assert (o.loc[["c0", "c2"], "is_aircraft"] == "aircraft").all()
    assert o.loc["c0", "size_class"] == "medium"          # size kept for aircraft
    assert o.loc["c4", "label_source"] == "weak"           # far from centre: not labelled
    assert (o.loc[[f"c{i}" for i in range(5, 10)], "label_source"] == "weak").all()  # mixed skipped
    assert read_labels(tmp_path / "labels.csv").shape[0] == 10


def test_weak_relabel_keeps_cluster_rows_and_priority(tmp_path):
    _write(tmp_path)
    out = C.import_cluster_labels(tmp_path / "dec.csv", tmp_path / "clusters.csv", tmp_path / "labels.csv")
    weak = out.assign(is_aircraft="non_aircraft", label_source="weak", confidence=0.9)
    merged = merge_labels(out, weak).set_index("chip_id")
    assert merged.loc["c0", "label_source"] == "cluster" and merged.loc["c1", "label_source"] == "human"
    both = pd.concat([out.assign(label_source="weak", confidence=1.0), out[out.label_source == "cluster"]])
    res = D.resolve_labels(both).set_index("chip_id")
    assert res.loc["c0", "label_source"] == "cluster"      # cluster beats weak even at lower confidence
