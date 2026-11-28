"""End-to-end training on synthetic SLC chips (tmp work dir; no network, no other agents' code)."""
import json

import numpy as np
import pandas as pd
import pytest

from sar_aircraft import datasets as D
from sar_aircraft import train as TR
from sar_aircraft.evaluate import compute_metrics


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return D.make_synthetic_workdir(tmp_path_factory.mktemp("work"), n_scenes=3, n_per_scene=45, seed=1)


def test_load_table_filters_and_overrides(work):
    lab = pd.read_csv(work / "chips" / "labels.csv")
    cid = lab.loc[lab.is_aircraft == "non_aircraft", "chip_id"].iloc[0]
    # add a conflicting human row -> must win over the weak one
    extra = pd.DataFrame([dict(chip_id=cid, is_aircraft="aircraft", size_class="large", length_m=50,
                               width_m=40, label_source="human", confidence=1.0)])
    p = work / "chips" / "labels_override.csv"
    pd.concat([lab, extra]).to_csv(p, index=False)
    df = D.load_table("is_aircraft", work, labels_path=p)
    assert "unknown" not in set(df.is_aircraft)
    assert df.chip_id.is_unique
    row = df[df.chip_id == cid].iloc[0]
    assert row.is_aircraft == "aircraft" and row.label_source == "human" and row.target == 1
    dfb = D.load_table("size_class", work)
    assert set(dfb.is_aircraft) == {"aircraft"} and set(dfb.target) <= {0, 1, 2}


def test_feature_matrix_geometry_flag(work):
    df = D.load_table("is_aircraft", work).head(10)
    X0 = D.feature_matrix(df, workers=1)
    X1 = D.feature_matrix(df, use_geometry=True, workers=1)
    assert not any(c.startswith("geo_") for c in X0.columns)
    assert {"geo_length_m", "geo_width_m"} <= set(X1.columns)
    T = D.tensor_array(df, workers=1)
    assert T.shape == (10, 8, 64, 64)


def test_scene_split_has_no_leakage(work):
    df = D.load_table("is_aircraft", work)
    groups, mode = TR.make_groups(df)
    assert mode == "scene"
    for tr, te in TR.group_split(df.target.to_numpy(), groups, 5, 0):
        assert not set(groups[tr]) & set(groups[te])


def test_single_scene_falls_back_to_spatial_blocks(work, capsys):
    df = D.load_table("is_aircraft", work)
    df = df[df.scene_id == df.scene_id.iloc[0]]
    groups, mode = TR.make_groups(df, tile_px=8000)
    assert mode == "spatial_block" and len(set(groups)) > 1
    assert "ONLY ONE SCENE" in capsys.readouterr().err


def test_gbm_both_jobs_beat_chance(work):
    for job in ("is_aircraft", "size_class"):
        s = TR.run(job, "gbm", work_dir=work, folds=3, plots=False, verbose=False)
        m = s["metrics_oof"]["overall"]
        assert m["macro_f1"] > m["chance_macro_f1_majority"] + 0.2, (job, m)
        assert (work / "models" / f"{job}_gbm.joblib").exists()
        meta = json.loads((work / "models" / f"{job}_gbm.json").read_text())
        assert meta["split_mode"] == "scene" and meta["use_geometry"] is False
        assert meta["weak_label_warning"]  # weak labels present -> warning recorded


def test_cnn_is_aircraft_beats_chance(work):
    s = TR.run("is_aircraft", "cnn", work_dir=work, folds=3, epochs=14, patience=4, plots=True, verbose=False)
    m = s["metrics_oof"]["overall"]
    assert m["macro_f1"] > m["chance_macro_f1_majority"] + 0.15, m
    assert m["roc_auc"] > 0.75
    assert 50_000 < s["n_params"] < 300_000
    assert (work / "models" / "is_aircraft_cnn.pt").exists()
    assert (work / "reports" / "is_aircraft_cnn_confusion.png").exists()
    assert (work / "reports" / "is_aircraft_cnn_roc.png").exists()


def test_compute_metrics_basic():
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], np.array([[.9, .1], [.4, .6], [.2, .8], [.1, .9]]),
                        ["non_aircraft", "aircraft"])
    assert m["accuracy"] == 0.75 and m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
