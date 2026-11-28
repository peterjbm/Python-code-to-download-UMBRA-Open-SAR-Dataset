import numpy as np
import pytest

from sar_aircraft.geometry import measure_target
from sar_aircraft.tests import labeling_synth as s


@pytest.mark.parametrize("length,span,ss,angle", [
    (30.0, 28.0, (0.4, 0.4), 0.0),
    (30.0, 28.0, (0.4, 0.4), 37.0),
    (20.0, 18.0, (0.25, 0.35), 70.0),
    (14.0, 12.0, (0.3, 0.3), 120.0),
])
def test_cross_aircraft_size(length, span, ss, angle):
    chip = s.aircraft_chip(length, span, ss=ss, angle_deg=angle,
                           **({} if length > 15 else dict(fus_w=1.5, chord=2, tail_span=4, tail_chord=1)))
    g = measure_target(chip, *ss)
    assert g["found"] and not g["touches_border"]
    assert abs(g["length_m"] - max(length, span)) / max(length, span) < 0.2
    assert abs(g["width_m"] - min(length, span)) / min(length, span) < 0.2
    assert g["cross_score"] > 0.6 and g["symmetry"] > 0.75
    assert g["fill_ratio"] < 0.6
    d = (g["orientation_deg"] - angle) % 90
    assert min(d, 90 - d) < 6


def test_vehicle_and_line():
    v = measure_target(s.vehicle_chip(), 0.4, 0.4)
    assert v["found"] and v["length_m"] < 7
    ln = measure_target(s.line_chip(), 0.4, 0.4)
    assert ln["elongation"] > 8 and abs(ln["length_m"] - 40) < 8


def test_building_touches_border():
    b = measure_target(s.building_chip(), 0.4, 0.4)
    assert b["touches_border"] and b["bright_frac"] > 0.3


def test_pure_clutter_and_bad_input():
    rng = np.random.default_rng(5)
    clutter = (rng.standard_normal((128, 128)) + 1j * rng.standard_normal((128, 128))).astype(np.complex64)
    g = measure_target(clutter, 0.4, 0.4)
    assert (not g["found"]) or g["n_pixels"] < 20
    assert measure_target(clutter, float("nan"), 0.4)["found"] is False


def test_graze_projection_scales_range():
    chip = s.line_chip(angle_deg=0.0)  # line along rows (range)
    g0 = measure_target(chip, 0.4, 0.4)
    g60 = measure_target(chip, 0.4, 0.4, graze_deg=60.0)
    assert g60["length_m"] == pytest.approx(2 * g0["length_m"], rel=0.05)


def test_context_measurement_and_apodization():
    from sar_aircraft.geometry import apodize, measure_context
    # aircraft larger than a 128 px chip at 0.12 m row spacing: context mode measures it fully
    ss = (0.12, 0.3)
    blk = s.make_chip(s.aircraft_mask(30, 28), ss=ss, size=512, seed=3)
    g = measure_context(blk, *ss)
    assert g["found"] and not g["touches_border"]
    assert abs(g["length_m"] - 30) / 30 < 0.2 and g["valid_frac"] == 1.0
    chip = blk[256 - 64:256 + 64, 256 - 64:256 + 64]
    assert measure_target(chip, *ss)["touches_border"]
    # apodisation suppresses sinc sidelobes of a point target in a band-limited image
    pt = np.zeros((128, 128), complex)
    pt[64, 64] = 1.0
    F = np.fft.fftshift(np.fft.fft2(pt))
    F[:13] = F[-13:] = 0
    F[:, :13] = F[:, -13:] = 0
    img = np.fft.ifft2(np.fft.ifftshift(F))
    side = lambda a: np.abs(a[64, 70:90]).max() / np.abs(a[64, 64])
    assert side(apodize(img)) < 0.3 * side(img)
