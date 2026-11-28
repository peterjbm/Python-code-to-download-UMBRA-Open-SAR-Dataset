"""Feature tests on synthetic complex chips (no network, no other agents' modules)."""
import numpy as np
import pytest

from sar_aircraft import datasets as D
from sar_aircraft import features as F


def _chips(kind, n, seed):
    rng = np.random.default_rng(seed)
    return [D.synthetic_chip(kind, rng) for _ in range(n)]


def test_amplitude_db_shape_and_range():
    s = _chips("aircraft", 1, 0)[0]
    a = F.amplitude_db(s)
    assert a.shape == (128, 128) and a.dtype == np.float32
    assert -1.5 <= a.min() and a.max() <= 3.0
    assert abs(np.median(a)) < 0.05  # median-referenced


def test_subaperture_shapes_and_energy():
    s = _chips("speckle", 1, 1)[0]
    subs = F.subaperture_slcs(s, k=4, axis=1)
    assert subs.shape == (4, 128, 128) and subs.dtype == np.complex64
    amps = F.subaperture_amplitudes(subs)
    np.testing.assert_allclose((amps ** 2).reshape(4, -1).mean(1), 1.0, rtol=1e-3)
    assert F.subaperture_slcs(s, k=2, axis=0).shape == (2, 128, 128)


def test_isotropic_point_is_coherent_and_flat_across_looks():
    """A single isotropic point: every look sees the same amplitude (after the per-look
    normalisation, which removes the spectral taper using the clutter); looks are coherent."""
    rng = np.random.default_rng(3)
    s = (D._clutter(128, 0.8, rng, power=1.0) + D._spectral_image([(64, 64, 300.0, 0, np.inf)], 128, 0.8, rng))
    subs = F.subaperture_slcs(s.astype(np.complex64), k=4)
    a = F.subaperture_amplitudes(subs)[:, 64, 64]
    assert a.std() / a.mean() < 0.15
    assert F.mean_adjacent_coherence(subs)[64, 64] > 0.9


def test_handcrafted_features_finite_and_grouped():
    s = _chips("aircraft", 1, 4)[0]
    f = F.handcrafted_features(s, row_ss=0.5, col_ss=0.5)
    for g in F.DEFAULT_GROUPS:
        assert any(k.startswith(g + "_") for k in f), g
    assert all(np.isfinite(v) for v in f.values())
    f2 = F.handcrafted_features(s, groups=("sa",))
    assert all(k.startswith("sa_") for k in f2)


def test_subaperture_features_separate_anisotropic_from_isotropic():
    """Aircraft (anisotropic scatterers) have higher look-to-look amplitude variation over the
    bright region than isotropic targets (points, lines, distributed blobs)."""
    ac = [F.handcrafted_features(s)["sa_cv_bright_mean"] for s in _chips("aircraft", 12, 10)]
    iso = [F.handcrafted_features(s)["sa_cv_bright_mean"]
           for kind in ("iso_points", "line", "iso_blob") for s in _chips(kind, 6, 11)]
    assert np.mean(ac) > np.mean(iso) + 0.15
    # rank separation (AUC) on this single feature
    auc = np.mean([a > b for a in ac for b in iso])
    assert auc > 0.85


@pytest.mark.parametrize("ds,hw", [(1, 128), (2, 64)])
def test_to_tensor_shape(ds, hw):
    s = _chips("aircraft", 1, 5)[0]
    t = F.to_tensor(s, k=4, downsample=ds)
    names = F.tensor_channel_names(4)
    assert t.shape == (len(names), hw, hw) and t.dtype == np.float32
    assert np.isfinite(t).all()
    np.testing.assert_allclose(t[-2] ** 2 + t[-1] ** 2, 1.0, atol=1e-3)  # unit phasor


def test_to_tensor_metric_resample():
    s = _chips("aircraft", 1, 6)[0]
    t = F.to_tensor(s, resample_m=0.5, row_ss=0.12, col_ss=0.3, out_size=64)
    assert t.shape == (8, 64, 64) and np.isfinite(t).all()


def test_azimuth_flip_augmentation_reverses_looks():
    """Mirroring the SLC in azimuth must equal reversing the sub-aperture channels of its tensor."""
    rng = np.random.default_rng(7)
    s = D.synthetic_chip("aircraft", rng)
    t = F.to_tensor(s, downsample=1)
    tf = F.to_tensor(s[:, ::-1].copy(), downsample=1)
    looks = t[:, :, ::-1][1:5]
    corr_rev = np.corrcoef(looks[::-1].ravel(), tf[1:5].ravel())[0, 1]
    corr_same = np.corrcoef(looks.ravel(), tf[1:5].ravel())[0, 1]
    assert corr_rev > 0.8 and corr_rev > corr_same + 0.3
    aug = D.augment_tensor(t, np.random.default_rng(0), k=4, max_shift=0)
    assert aug.shape == t.shape
