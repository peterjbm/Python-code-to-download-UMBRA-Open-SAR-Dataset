import numpy as np
import pandas as pd

from sar_aircraft import weak_labels as wl
from sar_aircraft.geometry import measure_target
from sar_aircraft.tests import labeling_synth as s


def label(chip, ss=(0.4, 0.4)):
    return wl.weak_label(measure_target(chip, *ss))


def test_aircraft_labelled_with_size():
    r = label(s.aircraft_chip(30, 28))
    assert r["is_aircraft"] == "aircraft" and r["size_class"] == "medium" and r["confidence"] >= 0.6
    r = label(s.aircraft_chip(14, 12, ss=(0.3, 0.3), fus_w=1.5, chord=2, tail_span=4, tail_chord=1),
              (0.3, 0.3))
    assert r["is_aircraft"] == "aircraft" and r["size_class"] == "small"


def test_vehicle_line_building_not_aircraft():
    assert label(s.vehicle_chip())["is_aircraft"] == "non_aircraft"
    assert label(s.line_chip())["is_aircraft"] == "non_aircraft"
    assert label(s.building_chip())["is_aircraft"] == "non_aircraft"


def test_size_class_bounds():
    assert wl.size_class_from_length(19.9) == "small"
    assert wl.size_class_from_length(20.0) == "medium"
    assert wl.size_class_from_length(40.0) == "large"
    assert wl.size_class_from_length(float("nan")) == ""


def _row(cid, lab, src, conf=0.5):
    return dict(chip_id=cid, is_aircraft=lab, size_class="", length_m=10.0, width_m=5.0,
                label_source=src, confidence=conf)


def test_merge_preserves_human(tmp_path):
    p = tmp_path / "labels.csv"
    wl.write_labels(pd.DataFrame([_row("a", "aircraft", "human", 1.0), _row("b", "unknown", "weak")]), p)
    new = pd.DataFrame([_row("a", "non_aircraft", "weak"), _row("b", "non_aircraft", "weak"),
                        _row("c", "non_aircraft", "weak")])
    m = wl.merge_labels(wl.read_labels(p), new).set_index("chip_id")
    assert m.loc["a", "label_source"] == "human" and m.loc["a", "is_aircraft"] == "aircraft"
    assert m.loc["b", "is_aircraft"] == "non_aircraft" and "c" in m.index
    assert list(wl.read_labels(p).columns) == wl.LABEL_COLUMNS


def _make_dataset(root, n_each=2):
    chips = root / "chips"
    rows = []
    makers = [lambda i: s.aircraft_chip(30, 28, seed=i), lambda i: s.vehicle_chip(seed=10 + i),
              lambda i: s.line_chip(seed=20 + i)]
    for k, mk in enumerate(makers):
        for i in range(n_each):
            scene = f"scene{i % 2}"
            cid = f"{scene}_{k:06d}_{i:06d}"
            (chips / scene).mkdir(parents=True, exist_ok=True)
            np.savez(chips / scene / f"{cid}.npz", slc=mk(i))
            rows.append(dict(chip_id=cid, scene_id=scene, path=f"{scene}/{cid}.npz", row=k, col=i,
                             lat=np.nan, lon=np.nan, row_ss=0.4, col_ss=0.4, peak_db=50.0,
                             cfar_snr_db=20.0, blob_area_px=50))
    pd.DataFrame(rows).to_csv(chips / "manifest.csv", index=False)
    return chips


def test_cli_end_to_end(tmp_path):
    chips = _make_dataset(tmp_path)
    labels = chips / "labels.csv"
    wl.write_labels(pd.DataFrame([dict(_row("scene0_000001_000000", "aircraft", "human", 1.0),
                                       size_class="small")]), labels)
    assert wl.main(["--manifest", str(chips / "manifest.csv"), "--labels", str(labels),
                    "--workers", "1"]) == 0
    df = wl.read_labels(labels).set_index("chip_id")
    assert len(df) == 6
    assert df.loc["scene0_000001_000000", "label_source"] == "human"  # preserved
    assert df.loc["scene0_000000_000000", "is_aircraft"] == "aircraft"
    assert df.loc["scene1_000002_000001", "is_aircraft"] == "non_aircraft"
    assert set(df["is_aircraft"]) <= {"aircraft", "non_aircraft", "unknown"}
    assert (chips / "weak_features.csv").exists()


def test_context_rules():
    base = measure_target(s.aircraft_chip(30, 28), 0.4, 0.4)
    assert wl.weak_label(base)["is_aircraft"] == "aircraft"
    assert wl.weak_label(dict(base, cluster_touches_border=True))["is_aircraft"] == "unknown"
    assert wl.weak_label(dict(base, bg_rel_db=3.0))["is_aircraft"] == "unknown"
    assert wl.weak_label(dict(base, valid_frac=0.5))["rule"] == "near_scene_edge"
    r = wl.weak_label(dict(base, size_length_m=45.0))
    assert r["size_class"] == "large"


def test_detection_extras_join(tmp_path):
    chips = _make_dataset(tmp_path)
    man = pd.read_csv(chips / "manifest.csv")
    det = man[man.scene_id == "scene0"][["row", "col"]].assign(blob_length_m=50.0, blob_width_m=40.0,
                                                               bg_db=-40.0)
    det.to_csv(chips / "scene0" / "detections.csv", index=False)
    feat = wl.label_manifest(man, chips, workers=1, context_m=None)
    lab = wl.features_to_labels(feat).set_index("chip_id")
    s0 = man[man.scene_id == "scene0"].chip_id
    assert (lab.loc[s0, "length_m"] == 50.0).all()
    ac = feat[(feat.scene_id == "scene0") & (feat.is_aircraft == "aircraft")]
    assert (ac["size_class"] == "large").all()
