"""Target shape measurements on a complex SAR chip.

Given a 128x128 complex SLC chip (centred on a CFAR peak) and its sample spacings, segment
the bright target near the chip centre and measure its size and shape.

Algorithm (:func:`measure_target`)
----------------------------------
0. The spectrum is Hann-tapered (:func:`apodize`) to suppress the -13 dB sinc sidelobes of
   uniformly weighted SICDs, which otherwise draw a fake "+" around every bright point.
1. Intensity ``|slc|^2`` is speckle-smoothed with a small boxcar (default 3x3) and converted to dB.
2. Clutter level = lower quartile of the smoothed dB image (robust even when a building fills half
   the chip); spread = p25 - p5 (clipped to 0.5..4 dB).
3. Threshold = ``max(clutter + max(k*sigma, min_contrast_db), peak - dyn_range_db)``.
4. SAR aircraft are not solid blobs: they appear as clusters of discrete scatterers (engines,
   wing roots, tail, fuselage glints). Bright pixels are therefore *grouped* by dilating the mask
   with a disc of ``group_radius_m`` metres; the group containing (or nearest to) the chip centre
   is the target. Measurements use the *undilated* bright pixels of that group.
5. Size: an oriented rectangle around the pixel coordinates in metres (row*row_ss, col*col_ss),
   aligned with the target's "cross axes" (see :func:`_cross_axes_rect`; a min-area rectangle
   rotates 45 deg on plus shapes). ``length_m`` = long side, ``width_m`` = short side.
   PCA moments are also reported (``pca_major_m`` = sqrt(12*lambda1), exact for a uniform bar).
6. Shape descriptors: fill ratio (pixel area / rectangle area), bilateral symmetry about either
   rectangle axis, a cross score (empty rectangle corners vs. filled central cross band),
   number of bright local maxima, peak-to-mean ratio, and ``touches_border``.

Caveats (read before trusting the numbers)
------------------------------------------
* Lengths are measured in the **SICD image plane (slant plane)** unless ``graze_deg`` is given.
  The range (row) axis is foreshortened by cos(graze) relative to the ground, so a slant-plane
  range extent underestimates ground extent by 1/cos(graze) (x1.15 at 30 deg, x2 at 60 deg).
* ``length_m`` is the larger dimension of the bright return, not necessarily the fuselage length:
  for an aircraft it is roughly max(fuselage length, wingspan). Weak returns (wing trailing edges,
  composite surfaces) and shadowing mean the measured extent is usually *smaller* than the true
  aircraft; multipath/layover can make it larger.
* A 128 px chip spans only ~25-65 m at typical Umbra spacing. Targets larger than the chip are
  truncated: ``touches_border`` flags this, and lengths are then lower bounds.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

_EPS = 1e-12


def smoothed_db(slc: np.ndarray, box: int = 3) -> np.ndarray:
    """Boxcar-smoothed intensity in dB (speckle reduction ~box^2 looks)."""
    inten = np.abs(np.asarray(slc)).astype(np.float64) ** 2
    if box > 1:
        inten = ndi.uniform_filter(inten, size=box, mode="reflect")
    return 10.0 * np.log10(inten + _EPS)


def _support_window(profile: np.ndarray, thresh_db: float = -10.0) -> np.ndarray:
    """Hann taper over the occupied band of a (circular) spectral power profile."""
    n = profile.size
    k = max(n // 16, 1)
    sm = np.convolve(np.concatenate([profile[-k:], profile, profile[:k]]), np.ones(k) / k, "same")[k:-k]
    shift = -int(np.argmin(sm))                     # put the spectral gap at index 0
    p = np.roll(sm, shift)
    on = np.nonzero(p > p.max() * 10 ** (thresh_db / 10))[0]
    w = np.zeros(n)
    if on.size < 4:
        return np.ones(n)
    a, b = on[0], on[-1] + 1
    w[a:b] = np.hanning(b - a + 2)[1:-1]
    return np.roll(w, -shift)


def apodize(slc: np.ndarray, thresh_db: float = -10.0) -> np.ndarray:
    """Hann-window the chip spectrum over its occupied band (sidelobe suppression).

    Umbra SICDs are delivered with (near-)uniform spectral weighting, so every bright point has
    -13 dB sinc sidelobes along the row and column axes. Those sidelobes form a "+" around
    strong scatterers -- exactly the cross shape we would otherwise call an aircraft. A Hann taper
    pushes sidelobes below -31 dB at the cost of ~1.6x wider mainlobe. Used for measurement and
    display only; the stored chip keeps the original complex samples.
    """
    s = np.asarray(slc)
    if s.ndim != 2 or min(s.shape) < 8:
        return s
    F = np.fft.fft2(s)
    P = np.abs(F) ** 2
    wr = _support_window(P.sum(1), thresh_db)
    wc = _support_window(P.sum(0), thresh_db)
    out = np.fft.ifft2(F * wr[:, None] * wc[None, :])
    # keep the clutter level comparable (window energy loss)
    g = np.sqrt((wr ** 2).mean() * (wc ** 2).mean()) or 1.0
    return (out / g).astype(np.complex64)


def _empty_result(**extra) -> dict:
    keys = ["length_m", "width_m", "orientation_deg", "area_m2", "fill_ratio", "elongation",
            "pca_major_m", "pca_minor_m", "pca_elongation", "n_scatterers", "peak_to_mean_db",
            "symmetry", "cross_score", "contrast_db", "peak_snr_db", "n_pixels"]
    out = {k: float("nan") for k in keys}
    out.update(found=False, touches_border=False, n_scatterers=0, n_pixels=0)
    out.update(extra)
    return out


def _cross_axes_rect(xy: np.ndarray, pix: float):
    """Oriented rectangle aligned with the target's *cross axes*.

    The axis angle minimises the quartic cross-moment E[u^2 v^2] of the centred coordinates. For a
    plus/cross shape (fuselage + wings) every pixel lies near one of the two axes, so this aligns
    with fuselage and wings, whereas a minimum-area rectangle would rotate 45 degrees and
    underestimate both. For bars/ellipses it coincides with the principal axes. Extents are
    0.5-99.5 percentile spans (+1 pixel) to be robust to isolated pixels.

    Returns (long, short, angle_deg_of_long_side_from_row_axis, u, v) with u along the long side,
    both centred on the rectangle centre.
    """
    ctr = xy.mean(0)
    d = xy - ctr
    ang = np.deg2rad(np.arange(0, 90, 1.0))
    c, s = np.cos(ang), np.sin(ang)
    u = d @ np.stack([c, s])
    v = d @ np.stack([-s, c])
    k = int(np.argmin(np.mean((u * v) ** 2, axis=0)))
    uk, vk = u[:, k], v[:, k]
    lo_u, hi_u = np.percentile(uk, [0.5, 99.5]) if uk.size > 200 else (uk.min(), uk.max())
    lo_v, hi_v = np.percentile(vk, [0.5, 99.5]) if vk.size > 200 else (vk.min(), vk.max())
    eu, ev = hi_u - lo_u + pix, hi_v - lo_v + pix
    if eu >= ev:
        long_, short, a = eu, ev, float(np.rad2deg(ang[k]))
        uu, vv, cu, cv = uk, vk, 0.5 * (lo_u + hi_u), 0.5 * (lo_v + hi_v)
    else:
        long_, short, a = ev, eu, float(np.rad2deg(ang[k])) + 90.0
        uu, vv, cu, cv = vk, -uk, 0.5 * (lo_v + hi_v), -0.5 * (lo_u + hi_u)
    return float(long_), float(short), a % 180.0, uu - cu, vv - cv


def _shape_scores(uu: np.ndarray, vv: np.ndarray, long_: float, short: float, cell: float):
    """Bilateral symmetry and cross score from points in the (centred) rectangle frame."""
    nu = int(math.ceil(0.5 * long_ / cell)) + 1
    nv = int(math.ceil(0.5 * short / cell)) + 1
    grid = np.zeros((2 * nu + 1, 2 * nv + 1), bool)
    iu = np.clip(np.round(uu / cell).astype(int) + nu, 0, 2 * nu)
    iv = np.clip(np.round(vv / cell).astype(int) + nv, 0, 2 * nv)
    grid[iu, iv] = True
    # fill one-cell holes created by rotation rasterisation
    grid = ndi.binary_closing(grid, structure=np.ones((2, 2)), border_value=0) | grid

    def sym(flipped):
        a, f = grid, flipped
        st = np.ones((3, 3), bool)
        num = (a & ndi.binary_dilation(f, st)).sum() + (f & ndi.binary_dilation(a, st)).sum()
        return float(num) / max(a.sum() + f.sum(), 1)

    symmetry = max(sym(grid[:, ::-1]), sym(grid[::-1, :]))

    a = (np.arange(2 * nu + 1) - nu) * cell / max(0.5 * long_, cell)
    b = (np.arange(2 * nv + 1) - nv) * cell / max(0.5 * short, cell)
    A, B = np.meshgrid(np.abs(a), np.abs(b), indexing="ij")
    inside = (A <= 1.0) & (B <= 1.0)
    corner = inside & (A > 0.5) & (B > 0.5)
    band = inside & ~corner
    cd = grid[corner].mean() if corner.any() else 0.0
    bd = grid[band].mean() if band.any() else 0.0
    cross = float(np.clip(1.0 - cd / (bd + 1e-6), 0.0, 1.0)) if bd > 0 else 0.0
    return symmetry, cross


def measure_target(slc: np.ndarray, row_ss: float, col_ss: float, *, graze_deg: float | None = None,
                   box: int = 3, k_sigma: float = 4.0, min_contrast_db: float = 8.0,
                   dyn_range_db: float = 25.0, group_radius_m: float = 2.0,
                   centre_search_px: int = 10, apodise: bool = True) -> dict:
    """Segment the target nearest the chip centre and return shape measurements (dict).

    Parameters
    ----------
    slc : complex array (H, W); row = range, col = azimuth.
    row_ss, col_ss : sample spacing in metres (SICD Grid.Row.SS / Grid.Col.SS).
    graze_deg : optional grazing angle; if given, row spacing is projected to ground
        (``row_ss / cos(graze)``). Otherwise measurements are slant-plane.

    Returns a dict with ``found`` (bool) and, if found: ``length_m, width_m, orientation_deg``
    (long axis, degrees from the row axis), ``area_m2, fill_ratio, elongation`` (length/width),
    ``pca_major_m, pca_minor_m, pca_elongation, n_scatterers, peak_to_mean_db, symmetry``
    (0..1), ``cross_score`` (0..1), ``contrast_db`` (mean target dB over clutter),
    ``peak_snr_db, n_pixels, touches_border, bright_frac`` (fraction of chip above threshold),
    ``n_groups`` (number of bright groups in the chip), ``bg_bright_frac`` (bright pixels outside
    the target group: high in urban/cluttered chips), ``group_frac`` (dilated group area / chip),
    ``clutter_db, threshold_db``.
    """
    slc = np.asarray(slc)
    if slc.ndim != 2 or not _ok_ss(row_ss, col_ss):
        return _empty_result(reason="bad_input")
    rss = _ground_row_ss(row_ss, graze_deg)
    inten = np.abs(apodize(slc) if apodise else slc).astype(np.float64) ** 2
    return measure_intensity(inten, rss, float(col_ss), box=box, k_sigma=k_sigma,
                             min_contrast_db=min_contrast_db, dyn_range_db=dyn_range_db,
                             group_radius_m=group_radius_m, centre_search_px=centre_search_px)


def measure_context(block: np.ndarray, row_ss: float, col_ss: float, *, valid: np.ndarray | None = None,
                    graze_deg: float | None = None, target_ss_m: float = 0.3,
                    cluster_radius_m: float = 3.5, **kw) -> dict:
    """Like :func:`measure_target` but on a larger complex window read from the SICD.

    The 128 px chip spans as little as ~15 m in range (e.g. 0.116 m row spacing), so most
    aircraft are truncated in it. Measuring on a ~100 m context window centred on the same peak
    gives real extents. The window is apodised, converted to intensity, and multilooked by integer
    factors towards ``target_ss_m`` spacing (speckle reduction + speed). ``valid`` marks pixels
    inside the image (windows at the scene edge are padded); padded pixels get the median level.
    The detection must be at index (H//2, W//2) of ``block``.

    Defaults differ from the chip mode: a tighter grouping radius (1.2 m) and higher contrast
    (10 dB) so neighbouring parked objects are not merged. Adds ``cluster_length_m`` and
    ``cluster_touches_border`` from a second, coarse grouping (``cluster_radius_m``) that tells
    whether the object is embedded in a larger bright structure.
    """
    block = np.asarray(block)
    if block.ndim != 2 or not _ok_ss(row_ss, col_ss):
        return _empty_result(reason="bad_input")
    rss = _ground_row_ss(row_ss, graze_deg)
    css = float(col_ss)
    inten = np.abs(apodize(block)).astype(np.float64) ** 2
    if valid is not None and not valid.all():
        inten[~valid] = np.median(inten[valid]) if valid.any() else 1.0
    fr = max(1, int(round(target_ss_m / rss)))
    fc = max(1, int(round(target_ss_m / css)))
    H, W = inten.shape
    # crop symmetrically about the centre so the centre stays at index H//2 after multilooking
    hr, hc = (H // 2) // fr * fr, (W // 2) // fc * fc
    cy, cx = H // 2, W // 2
    inten = inten[cy - hr:cy + hr, cx - hc:cx + hc]
    if fr > 1 or fc > 1:
        inten = inten.reshape(2 * hr // fr, fr, 2 * hc // fc, fc).mean(axis=(1, 3))
    kw.setdefault("box", 3 if max(fr, fc) == 1 else 2)
    kw.setdefault("centre_search_px", max(3, int(round(3.0 / max(rss * fr, css * fc)))))
    kw.setdefault("group_radius_m", 1.2)
    kw.setdefault("min_contrast_db", 10.0)
    out = measure_intensity(inten, rss * fr, css * fc, **kw)
    out["context_m"] = float(min(inten.shape[0] * rss * fr, inten.shape[1] * css * fc))
    out["valid_frac"] = float(valid.mean()) if valid is not None else 1.0
    # coarse grouping: is the object part of a larger bright structure (row of parked objects,
    # building, light row)? A generous radius chains neighbours spaced a few metres apart.
    kc = {k: v for k, v in kw.items() if k not in ("group_radius_m", "return_mask")}
    co = measure_intensity(inten, rss * fr, css * fc, group_radius_m=cluster_radius_m, **kc)
    out["cluster_length_m"] = co.get("length_m", float("nan"))
    out["cluster_touches_border"] = bool(co.get("touches_border", False))
    return out


def _ok_ss(row_ss, col_ss) -> bool:
    try:
        return bool(np.isfinite(row_ss) and np.isfinite(col_ss) and row_ss > 0 and col_ss > 0)
    except TypeError:
        return False


def _ground_row_ss(row_ss, graze_deg):
    rss = float(row_ss)
    if graze_deg is not None and np.isfinite(graze_deg):
        rss = rss / max(math.cos(math.radians(graze_deg)), 0.1)
    return rss


def _ellipse(ry: float, rx: float) -> np.ndarray:
    ry, rx = max(ry, 0.5), max(rx, 0.5)
    a, b = int(math.ceil(ry)), int(math.ceil(rx))
    y, x = np.ogrid[-a:a + 1, -b:b + 1]
    return (y / ry) ** 2 + (x / rx) ** 2 <= 1.0 + 1e-9


def measure_intensity(inten: np.ndarray, rss: float, css: float, *, box: int = 3,
                      k_sigma: float = 4.0, min_contrast_db: float = 8.0, dyn_range_db: float = 25.0,
                      group_radius_m: float = 2.0, centre_search_px: int = 10,
                      return_mask: bool = False) -> dict:
    """Core segmentation/measurement on an intensity image whose centre pixel is the detection.

    ``return_mask=True`` adds ``_mask`` (target pixels) and ``_db`` (smoothed dB) for debugging."""
    H, W = inten.shape
    if box > 1:
        inten = ndi.uniform_filter(inten, size=box, mode="reflect")
    db = 10.0 * np.log10(inten + _EPS)
    finite = np.isfinite(db)
    if not finite.any():
        return _empty_result(reason="empty")
    p5, p25 = np.percentile(db[finite], [5, 25])
    clutter = float(p25)                      # lower quartile: robust when the target is large
    sigma = float(np.clip(p25 - p5, 0.5, 4.0))  # ~1.3 sigma of smoothed speckle in dB
    cy, cx = H // 2, W // 2
    r0 = max(cy - 3, 0)
    c0 = max(cx - 3, 0)
    peak = float(db[r0:cy + 4, c0:cx + 4].max())
    thr = max(clutter + max(k_sigma * sigma, min_contrast_db), peak - dyn_range_db)
    mask = db > thr
    bright_frac = float(mask.mean())
    base = dict(clutter_db=clutter, threshold_db=thr, bright_frac=bright_frac,
                peak_snr_db=peak - clutter)
    if not mask.any():
        return _empty_result(reason="no_bright_pixels", n_groups=0, **base)

    grouped = ndi.binary_dilation(mask, structure=_ellipse(min(group_radius_m / rss, 30),
                                                           min(group_radius_m / css, 30)))
    lab, n_groups = ndi.label(grouped)
    gid = lab[cy, cx]
    if gid == 0:
        rr, cc = np.nonzero(lab)
        d = np.hypot((rr - cy) * rss, (cc - cx) * css) / min(rss, css)
        j = int(np.argmin(d))
        if d[j] > centre_search_px:
            return _empty_result(reason="no_target_near_centre", n_groups=int(n_groups), **base)
        gid = lab[rr[j], cc[j]]
    group = lab == gid
    tmask = mask & group
    rr, cc = np.nonzero(tmask)
    n = rr.size
    touches = bool(rr.min() == 0 or cc.min() == 0 or rr.max() == H - 1 or cc.max() == W - 1)

    xy = np.stack([rr * rss, cc * css], axis=1).astype(np.float64)
    pix = math.sqrt(rss * css)
    long_, short, ang, uu, vv = _cross_axes_rect(xy, pix)
    area = n * rss * css
    fill = area / max(long_ * short, _EPS)

    cov = np.cov(xy.T) if n > 1 else np.zeros((2, 2))
    ev = np.sort(np.clip(np.linalg.eigvalsh(cov), 0, None))[::-1]
    pmaj = math.sqrt(12 * ev[0] + pix ** 2)
    pmin = math.sqrt(12 * ev[1] + pix ** 2)

    symmetry, cross = _shape_scores(uu, vv, long_, short, cell=max(rss, css))

    inten = 10 ** (db / 10.0)
    lin = inten[tmask]
    peak_to_mean = 10 * math.log10(lin.max() / max(lin.mean(), _EPS))
    contrast = float(10 * math.log10(max(lin.mean(), _EPS)) - clutter)

    fp = _ellipse(min(1.0 / rss, 10), min(1.0 / css, 10))
    locmax = (db == ndi.maximum_filter(db, footprint=fp)) & (db > thr + 6.0) & group
    n_scat = int(locmax.sum())

    out = dict(found=True, length_m=long_, width_m=short, orientation_deg=ang, area_m2=float(area),
               fill_ratio=float(fill), elongation=float(long_ / max(short, _EPS)),
               pca_major_m=pmaj, pca_minor_m=pmin, pca_elongation=float(pmaj / max(pmin, _EPS)),
               n_scatterers=n_scat, peak_to_mean_db=float(peak_to_mean), symmetry=float(symmetry),
               cross_score=float(cross), contrast_db=contrast, n_pixels=int(n),
               touches_border=touches, n_groups=int(n_groups), reason="",
               bg_bright_frac=float((mask & ~group).mean()),
               group_frac=float(group.mean()))
    out.update(base)
    if return_mask:
        out["_mask"], out["_db"] = tmask, db
    return out
