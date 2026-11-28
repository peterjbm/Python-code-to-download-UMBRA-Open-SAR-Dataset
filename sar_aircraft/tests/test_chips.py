"""Chip extraction + manifest contract (DESIGN.md) on synthetic data."""
import numpy as np
import pandas as pd

from sar_aircraft import config
from sar_aircraft.chips import (MANIFEST_COLUMNS, chip_id_for, chip_window, extract_chips,
                                read_manifest)
from sar_aircraft.detect import CFARConfig, detect_scene
from sar_aircraft.sicd_io import ArrayScene, scene_id_from_path

from .test_detect import make_scene


def test_manifest_columns_match_design():
    assert MANIFEST_COLUMNS == ["chip_id", "scene_id", "path", "row", "col", "lat", "lon",
                                "row_ss", "col_ss", "peak_db", "cfar_snr_db", "blob_area_px"]


def test_scene_id_and_chip_id():
    assert scene_id_from_path("work/sicd/2023-06-17-01-31-23_UMBRA-06_SICD.nitf") == \
        "2023-06-17-01-31-23_UMBRA-06"
    assert chip_id_for("s", 12, 3456) == "s_000012_003456"


def test_chip_window_border():
    n = config.CHIP_SIZE
    assert chip_window(64, 64, (200, 200)) == (0, n, 0, n)
    assert chip_window(63, 100, (200, 200)) is None
    assert chip_window(100, 200 - 64, (200, 200)) == (36, 164, 72, 200)
    assert chip_window(100, 200 - 63, (200, 200)) is None


def test_extract_chips_contract_and_idempotent(tmp_path):
    sc, targets = make_scene()
    sc._latlon_fn = lambda r, c: (10 + np.asarray(r) * 1e-6, 20 + np.asarray(c) * 1e-6)
    det = detect_scene(sc, CFARConfig()).detections
    # add a detection too close to the border: must be skipped
    edge = det.iloc[[0]].copy()
    edge["row"], edge["col"] = 5, 5
    det2 = pd.concat([det, edge], ignore_index=True)
    mpath = tmp_path / "manifest.csv"
    # pre-existing rows of another scene must survive
    other = pd.DataFrame([dict(chip_id="o_000001_000001", scene_id="other", path="other/x.npz",
                               row=1, col=1, lat=np.nan, lon=np.nan, row_ss=1, col_ss=1,
                               peak_db=0, cfar_snr_db=0, blob_area_px=1)])
    other.to_csv(mpath, index=False)

    rows = extract_chips(sc, det2, chips_dir=tmp_path, manifest_path=mpath)
    assert len(rows) == len(det)
    m = read_manifest(mpath)
    assert list(m.columns) == MANIFEST_COLUMNS
    assert (m.scene_id == "other").sum() == 1
    mine = m[m.scene_id == sc.scene_id]
    assert len(mine) == len(det)
    for r in mine.itertuples():
        assert r.chip_id == f"{r.scene_id}_{r.row:06d}_{r.col:06d}"
        assert r.path == f"{r.scene_id}/{r.chip_id}.npz"
        with np.load(tmp_path / r.path) as z:
            slc = z["slc"]
        assert slc.dtype == np.complex64 and slc.shape == (128, 128)
        h = config.CHIP_SIZE // 2
        np.testing.assert_array_equal(slc, sc.data[r.row - h: r.row + h, r.col - h: r.col + h])
        # peak at chip centre
        assert np.isclose(10 * np.log10(abs(slc[h, h]) ** 2), r.peak_db, atol=1e-3)
        assert r.row_ss == 0.3 and r.col_ss == 0.3
        assert np.isclose(r.lat, 10 + r.row * 1e-6) and np.isclose(r.lon, 20 + r.col * 1e-6)
        assert r.blob_area_px > 0

    # re-running replaces this scene's rows (no duplicates) and removes stale chips
    rows2 = extract_chips(sc, det.iloc[:2], chips_dir=tmp_path, manifest_path=mpath)
    m2 = read_manifest(mpath)
    assert len(m2) == 1 + 2 and m2.chip_id.is_unique
    assert len(list((tmp_path / sc.scene_id).glob("*.npz"))) == 2
    assert set(rows2.chip_id) == set(m2[m2.scene_id == sc.scene_id].chip_id)


def test_no_latlon_gives_nan(tmp_path):
    sc, _ = make_scene()
    det = detect_scene(sc, CFARConfig()).detections
    rows = extract_chips(sc, det, chips_dir=tmp_path)
    assert rows.lat.isna().all() and rows.lon.isna().all()
    assert (tmp_path / "manifest.csv").is_file()
