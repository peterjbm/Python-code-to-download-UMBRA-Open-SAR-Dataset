import json
import re

import pandas as pd

from sar_aircraft import review, weak_labels as wl
from sar_aircraft.tests.test_weak_labels import _make_dataset


def test_html_and_import_roundtrip(tmp_path):
    chips = _make_dataset(tmp_path)
    man, labels = chips / "manifest.csv", chips / "labels.csv"
    wl.main(["--manifest", str(man), "--labels", str(labels), "--workers", "1"])
    out = review.generate_review_html(tmp_path / "review.html", manifest_path=man, labels_path=labels)
    page = out.read_text()
    assert "Export labels CSV" in page and "localStorage" in page and "data:image/png;base64" in page
    items = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", page, re.S).group(1))
    assert len(items) == 6 and items[0]["weak"] == "aircraft"  # aircraft sorted first
    small = review.generate_review_html(tmp_path / "r2.html", manifest_path=man, labels_path=labels,
                                        limit=3, scenes=["scene0"])
    items2 = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", small.read_text(), re.S).group(1))
    assert len(items2) == 3 and all(it["scene"] == "scene0" for it in items2)

    # simulate the CSV the page exports
    ids = [it["id"] for it in items]
    exp = tmp_path / "human.csv"
    pd.DataFrame({"chip_id": ids[:3], "is_aircraft": ["aircraft", "non_aircraft", "unknown"],
                  "size_class": ["large", "small", ""]}).to_csv(exp, index=False)
    assert review.main(["import", str(exp), "--labels", str(labels)]) == 0
    df = wl.read_labels(labels).set_index("chip_id")
    assert len(df) == 6
    assert (df.loc[ids[:3], "label_source"] == "human").all()
    assert (df.loc[ids[:3], "confidence"] == 1.0).all()
    assert df.loc[ids[0], "size_class"] == "large" and df.loc[ids[1], "size_class"] == ""
    assert pd.notna(df.loc[ids[0], "length_m"])  # weak measurement kept
    # re-running weak labelling must not clobber human rows
    wl.main(["--manifest", str(man), "--labels", str(labels), "--workers", "1"])
    df2 = wl.read_labels(labels).set_index("chip_id")
    assert df2.loc[ids[1], "is_aircraft"] == "non_aircraft" and df2.loc[ids[1], "label_source"] == "human"


def test_import_rejects_bad_values(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"chip_id": ["x"], "is_aircraft": ["plane"], "size_class": [""]}).to_csv(p, index=False)
    try:
        review.import_human_labels(p, tmp_path / "labels.csv")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
