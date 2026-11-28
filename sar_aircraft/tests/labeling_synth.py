"""Synthetic complex chips for labeling tests (no network)."""
import numpy as np


def _speckle(rng, shape, amp):
    return (amp / np.sqrt(2)) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def make_chip(mask_fn, ss=(0.4, 0.4), size=128, clutter=1.0, target_db=20.0, seed=0, angle_deg=0.0,
              scatterers=()):
    """Clutter speckle + target speckle inside mask_fn(x_m, y_m) (coords centred on the chip)."""
    rng = np.random.default_rng(seed)
    r = (np.arange(size) - size // 2) * ss[0]
    c = (np.arange(size) - size // 2) * ss[1]
    R, C = np.meshgrid(r, c, indexing="ij")
    a = np.deg2rad(angle_deg)
    u = R * np.cos(a) + C * np.sin(a)      # along "fuselage"
    v = -R * np.sin(a) + C * np.cos(a)
    m = mask_fn(u, v)
    slc = _speckle(rng, (size, size), clutter)
    slc = slc + m * _speckle(rng, (size, size), clutter * 10 ** (target_db / 20))
    for (su, sv, sdb) in scatterers:
        rr = int(round((su * np.cos(a) - sv * np.sin(a)) / ss[0])) + size // 2
        cc = int(round((su * np.sin(a) + sv * np.cos(a)) / ss[1])) + size // 2
        slc[rr - 1:rr + 2, cc - 1:cc + 2] += clutter * 10 ** (sdb / 20)
    return slc.astype(np.complex64)


def aircraft_mask(length=30.0, span=28.0, fus_w=3.0, chord=4.0, tail_span=10.0, tail_chord=2.0):
    def f(u, v):
        fus = (np.abs(u) <= length / 2) & (np.abs(v) <= fus_w / 2)
        wing_u = length * 0.05
        wing = (np.abs(u - wing_u) <= chord / 2) & (np.abs(v) <= span / 2)
        tail_u = -length / 2 + tail_chord
        tail = (np.abs(u - tail_u) <= tail_chord / 2) & (np.abs(v) <= tail_span / 2)
        return fus | wing | tail
    return f


def aircraft_chip(length=30.0, span=28.0, ss=(0.4, 0.4), angle_deg=0.0, seed=0, **kw):
    sc = [(length * 0.05, span * 0.25, 30), (length * 0.05, -span * 0.25, 30),
          (length / 2 - 1, 0, 28), (-length / 2 + 1, 0, 28)]
    return make_chip(aircraft_mask(length, span, **kw), ss=ss, angle_deg=angle_deg, seed=seed,
                     scatterers=sc)


def vehicle_chip(length=4.5, width=2.0, ss=(0.4, 0.4), seed=1):
    return make_chip(lambda u, v: (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2), ss=ss,
                     seed=seed, target_db=25)


def line_chip(length=40.0, width=0.8, ss=(0.4, 0.4), angle_deg=30.0, seed=2):
    return make_chip(lambda u, v: (np.abs(u) <= length / 2) & (np.abs(v) <= width / 2), ss=ss,
                     seed=seed, angle_deg=angle_deg, target_db=20)


def building_chip(ss=(0.4, 0.4), seed=3):
    """Large solid bright block bigger than the chip (hangar / building roof)."""
    return make_chip(lambda u, v: (u > -15) & (v > -10), ss=ss, seed=seed, target_db=15)
