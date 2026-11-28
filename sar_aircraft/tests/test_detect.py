"""CFAR detection on a synthetic complex clutter scene (no network, no SICD)."""
import numpy as np
import pytest

from sar_aircraft.detect import CFARConfig, DETECTION_COLUMNS, detect_scene, multilook_power
from sar_aircraft.sicd_io import ArrayScene

SS = 0.3  # metres


def aircraft_mask(shape, r, c, length_m, span_m, ss=SS, width_m=3.0):
    """Cross-shaped 'aircraft' (fuselage along rows, wings along cols)."""
    rr, cc = np.ogrid[: shape[0], : shape[1]]
    fus = (np.abs(rr - r) * ss <= length_m / 2) & (np.abs(cc - c) * ss <= width_m / 2)
    wing = (np.abs(rr - r) * ss <= width_m / 2) & (np.abs(cc - c) * ss <= span_m / 2)
    return fus | wing


def make_scene(seed=0, n=1200, targets=None, amp_db=18.0):
    rng = np.random.default_rng(seed)
    clutter = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
    data = clutter.astype(np.complex64)
    targets = targets or [(300, 300, 30, 28), (300, 850, 45, 40), (850, 300, 20, 18),
                          (850, 850, 60, 55)]
    a = 10 ** (amp_db / 20)
    for r, c, L, S in targets:
        m = aircraft_mask(data.shape, r, c, L, S)
        k = int(m.sum())
        # bright scatterers with random phase, a few dominant points
        data[m] += (a * np.exp(1j * rng.uniform(0, 2 * np.pi, k))).astype(np.complex64)
        data[r, c] += a * 4
    return ArrayScene(data, SS, SS, scene_id="synthetic_scene"), targets


def test_multilook_matches_direct():
    rng = np.random.default_rng(1)
    sc = ArrayScene(rng.standard_normal((301, 302)) + 1j * rng.standard_normal((301, 302)))
    P = multilook_power(sc, 3, 2, strip_pixels=302 * 9)  # forces several strips
    direct = (np.abs(sc.data[:300, :302]) ** 2).reshape(100, 3, 151, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(P, direct, rtol=1e-5)


@pytest.mark.parametrize("method", ["os", "ca"])
def test_cfar_finds_aircraft(method):
    sc, targets = make_scene()
    res = detect_scene(sc, CFARConfig(method=method))
    det = res.detections
    assert list(det.columns) == DETECTION_COLUMNS
    assert len(det) >= len(targets)
    for r, c, L, S in targets:
        d = np.hypot((det.row - r) * SS, (det.col - c) * SS)
        assert d.min() < max(L, S) / 2, (r, c, d.min())
        best = det.loc[d.idxmin()]
        assert best.cfar_snr_db > 15
        assert best.blob_area_px > 100
    # few false alarms in pure clutter
    near = np.zeros(len(det), bool)
    for r, c, L, S in targets:
        near |= np.hypot((det.row - r) * SS, (det.col - c) * SS) < max(L, S)
    assert (~near).sum() <= 2


def test_nms_separation_and_cap():
    sc, _ = make_scene()
    cfg = CFARConfig(nms_sep_m=15.0)
    det = detect_scene(sc, cfg).detections
    pts = np.stack([det.row * SS, det.col * SS], 1)
    dd = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))
    np.fill_diagonal(dd, np.inf)
    assert dd.min() >= 15.0 - 2.0  # allow full-res refinement shift
    capped = detect_scene(sc, CFARConfig(max_detections=2)).detections
    assert len(capped) == 2
    # the cap keeps the strongest
    assert capped.ml_snr_db.min() >= det.ml_snr_db.sort_values().iloc[-2] - 1e-6


def test_pure_clutter_has_no_detections():
    rng = np.random.default_rng(3)
    n = 800
    data = ((rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2))
    det = detect_scene(ArrayScene(data, SS, SS), CFARConfig()).detections
    assert len(det) == 0


def test_invalid_zero_fill_is_ignored():
    sc, targets = make_scene()
    sc.data[:, :150] = 0  # zero-filled strip like SICD invalid area
    det = detect_scene(sc, CFARConfig()).detections
    assert (det.col >= 150).all()
    assert len(det) >= len(targets)
