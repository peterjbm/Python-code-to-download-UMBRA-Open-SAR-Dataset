"""SLC-aware features for SAR aircraft classification.

The chips are *complex* SICD samples (row = range, col = azimuth, see DESIGN.md), so besides the
detected amplitude we can exploit the phase history that is still encoded in the azimuth spectrum:

Sub-aperture decomposition
    The azimuth spectrum of a chip (FFT along columns) maps to the look angle across the synthetic
    aperture. Splitting the occupied part of the spectrum into ``K`` sub-bands (each Hann-windowed
    and demodulated to baseband) and inverse-FFTing each gives ``K`` lower-resolution
    "sub-aperture" images, each seeing the scene from a slightly different azimuth angle.

    * Distributed clutter (speckle): sub-aperture images are independent speckle realisations ->
      amplitude coefficient of variation (CV) across looks ~0.5 and low inter-look coherence.
    * Isotropic deterministic scatterers (poles, trihedrals): equal amplitude in every look ->
      CV ~0 and coherence ~1.
    * Man-made, *anisotropic* scatterers (aircraft fuselage/wing/engine facets, dihedrals): strong
      in a few looks only -> high CV, while still being coherent between neighbouring looks; and
      different scatterers of the same target peak in *different* looks (argmax entropy).

    The same split along range (``axis=0``) gives frequency sub-bands (a weaker effect at the
    bandwidths used here, but cheap to compute).

Feature groups (``handcrafted_features`` names are prefixed with the group):
    ``amp_``  amplitude statistics, ``sa_``  azimuth sub-aperture, ``rs_`` range sub-band,
    ``ph_``  phase-derived, ``tx_``  texture, ``shape_`` bright-region shape (image-derived, but
    note these overlap what the weak labeller looks at), ``geo_`` label-derived geometry
    (``length_m``/``width_m`` from labels.csv; EXCLUDED by default because the weak labels are a
    function of exactly this geometry -> circular).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

_EPS = 1e-12

FEATURE_GROUPS = ("amp", "sa", "rs", "ph", "tx", "shape", "geo")
DEFAULT_GROUPS = ("amp", "sa", "rs", "ph", "tx", "shape")
GEOMETRY_COLUMNS = ("length_m", "width_m")


# --------------------------------------------------------------------------------------------
# amplitude
# --------------------------------------------------------------------------------------------
def db(x_power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.asarray(x_power, dtype=np.float64) + _EPS)


def amplitude_db(slc: np.ndarray, normalize: bool = True, clip: tuple[float, float] = (-1.5, 3.0),
                 scale_db: float = 20.0) -> np.ndarray:
    """20*log10|slc|; if ``normalize``: (dB - chip median) / ``scale_db`` clipped to ``clip``.

    The median reference removes absolute calibration/gain differences between scenes; with
    ``scale_db=20`` a target 40 dB above the clutter median maps to 2.0.
    """
    a = db(np.abs(slc) ** 2)
    if not normalize:
        return a.astype(np.float32)
    a = (a - np.median(a)) / scale_db
    return np.clip(a, *clip).astype(np.float32)


# --------------------------------------------------------------------------------------------
# sub-aperture decomposition
# --------------------------------------------------------------------------------------------
def _spectral_support(p: np.ndarray, frac: float = 0.1) -> tuple[int, int]:
    """Occupied band [lo, hi) of a (centred) 1-D power spectrum, by a threshold on a smoothed copy."""
    n = p.size
    ps = ndimage.uniform_filter1d(p, size=max(3, n // 32), mode="wrap")
    idx = np.nonzero(ps > frac * ps.max())[0]
    if idx.size < 8:
        return 0, n
    return int(idx.min()), int(idx.max()) + 1


def apodize(slc: np.ndarray) -> np.ndarray:
    """Hann taper over the occupied spectral support in range and azimuth (sidelobe suppression).

    Umbra SICDs have (near-)flat spectral weighting, so every bright point carries -13 dB sinc
    sidelobes along rows/cols: a '+' that mimics an aircraft. Amplitude/texture/shape features and
    the amplitude/phase CNN channels use the apodized chip; sub-apertures are cut from the
    *un-apodized* spectrum and windowed per sub-band instead. (Self-contained equivalent of
    ``geometry.apodize``; kept here so features do not depend on the labeling module.)
    """
    s = np.asarray(slc, dtype=np.complex64)
    S = np.fft.fft2(s)
    for axis in (0, 1):
        n = s.shape[axis]
        p = np.fft.fftshift(np.mean(np.abs(S) ** 2, axis=1 - axis))
        m = np.arange(n)
        c = np.angle(np.sum(p * np.exp(2j * np.pi * m / n))) * n / (2 * np.pi) % n
        shift = int(round(n // 2 - c))
        lo, hi = _spectral_support(np.roll(p, shift))
        w = np.zeros(n)
        w[lo:hi] = np.hanning(hi - lo + 2)[1:-1]
        w = np.fft.ifftshift(np.roll(w, -shift))
        w /= np.sqrt(np.mean(w ** 2) / max((hi - lo) / n, 1e-6)) + _EPS  # keep clutter level
        S = S * (w[:, None] if axis == 0 else w[None, :])
    return np.fft.ifft2(S).astype(np.complex64)


def subaperture_slcs(slc: np.ndarray, k: int = 4, axis: int = 1, center: bool = True,
                     support: bool = True) -> np.ndarray:
    """Split the spectrum along ``axis`` into ``k`` sub-bands -> ``(k, H, W)`` complex images.

    Steps: FFT along ``axis`` -> fftshift -> (optionally) roll so the circular power centroid is at
    the centre (removes a Doppler-centroid offset) -> find occupied support -> ``k`` contiguous,
    equal-width Hann-windowed bands, each rolled to baseband (so a point target has a *constant*
    phase across its sub-aperture response and inter-look coherence is meaningful) -> IFFT.
    Sub-band ``0`` is the lowest frequency (one end of the aperture).
    """
    slc = np.asarray(slc, dtype=np.complex64)
    n = slc.shape[axis]
    S = np.fft.fftshift(np.fft.fft(slc, axis=axis), axes=axis)
    other = 1 - axis
    p = np.mean(np.abs(S) ** 2, axis=other)
    if center:
        m = np.arange(n)
        c = np.angle(np.sum(p * np.exp(2j * np.pi * m / n))) * n / (2 * np.pi) % n
        shift = int(round(n // 2 - c))
        S = np.roll(S, shift, axis=axis)
        p = np.roll(p, shift)
    lo, hi = _spectral_support(p) if support else (0, n)
    if hi - lo < 2 * k:
        lo, hi = 0, n
    edges = np.linspace(lo, hi, k + 1).round().astype(int)
    out = np.empty((k,) + slc.shape, dtype=np.complex64)
    for i in range(k):
        a, b = edges[i], edges[i + 1]
        w = np.zeros(n)
        w[a:b] = np.hanning(b - a + 2)[1:-1]
        shape = [1, 1]
        shape[axis] = n
        band = S * w.reshape(shape)
        band = np.roll(band, n // 2 - (a + b) // 2, axis=axis)  # demodulate to baseband
        out[i] = np.fft.ifft(np.fft.ifftshift(band, axes=axis), axis=axis)
    return out


def subaperture_amplitudes(subs: np.ndarray) -> np.ndarray:
    """|sub_k| with each look normalised to unit mean power over the chip (removes spectral
    weighting differences between looks)."""
    pw = np.abs(subs) ** 2
    pw = pw / (pw.reshape(pw.shape[0], -1).mean(axis=1)[:, None, None] + _EPS)
    return np.sqrt(pw)


def local_coherence(s1: np.ndarray, s2: np.ndarray, win: int = 5) -> np.ndarray:
    """|<s1 s2*>| / sqrt(<|s1|^2><|s2|^2>) with a ``win`` x ``win`` boxcar."""
    x = s1 * np.conj(s2)
    num = np.abs(ndimage.uniform_filter(x.real, win) + 1j * ndimage.uniform_filter(x.imag, win))
    den = np.sqrt(ndimage.uniform_filter(np.abs(s1) ** 2, win) * ndimage.uniform_filter(np.abs(s2) ** 2, win))
    return num / (den + _EPS)


def mean_adjacent_coherence(subs: np.ndarray, win: int = 5) -> np.ndarray:
    k = subs.shape[0]
    if k < 2:
        return np.ones(subs.shape[1:])
    return np.mean([local_coherence(subs[i], subs[i + 1], win) for i in range(k - 1)], axis=0)


def anisotropy_cv(amps: np.ndarray) -> np.ndarray:
    """Per-pixel coefficient of variation of the look amplitudes."""
    return amps.std(axis=0) / (amps.mean(axis=0) + _EPS)


# --------------------------------------------------------------------------------------------
# masks / helpers
# --------------------------------------------------------------------------------------------
def bright_mask(adb: np.ndarray, above_median_db: float = 10.0, below_peak_db: float = 25.0,
                min_px: int = 10) -> np.ndarray:
    """Bright target region from *un-normalised* dB: > max(median + 10 dB, peak - 25 dB)."""
    thr = max(np.median(adb) + above_median_db, adb.max() - below_peak_db)
    m = adb > thr
    if m.sum() < min_px:
        flat = adb.ravel()
        idx = np.argpartition(flat, -min_px)[-min_px:]
        m = np.zeros(flat.size, bool)
        m[idx] = True
        m = m.reshape(adb.shape)
    return m


def _stats(x: np.ndarray, m: np.ndarray) -> tuple[float, float, float]:
    v = x[m]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    return float(v.mean()), float(np.median(v)), float(np.percentile(v, 90))


def _entropy(labels: np.ndarray, k: int) -> float:
    if labels.size == 0:
        return np.nan
    p = np.bincount(labels, minlength=k) / labels.size
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(k))


def _glcm_lite(q: np.ndarray, levels: int, dr: int, dc: int) -> tuple[float, float, float]:
    a = q[max(0, -dr):q.shape[0] - max(0, dr), max(0, -dc):q.shape[1] - max(0, dc)]
    b = q[max(0, dr):, max(0, dc):][:a.shape[0], :a.shape[1]]
    g = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(float)
    g /= g.sum()
    i, j = np.indices(g.shape)
    contrast = float((g * (i - j) ** 2).sum())
    homog = float((g / (1.0 + np.abs(i - j))).sum())
    energy = float((g ** 2).sum())
    return contrast, homog, energy


# --------------------------------------------------------------------------------------------
# handcrafted feature vector
# --------------------------------------------------------------------------------------------
def handcrafted_features(slc: np.ndarray, k: int = 4, row_ss: float | None = None,
                         col_ss: float | None = None, groups=DEFAULT_GROUPS, apodize_amp: bool = True) -> dict[str, float]:
    """Feature dict for one chip. ``row_ss``/``col_ss`` (m) enable metric shape features.

    ``geo`` features are NOT computed here (they come from labels.csv, see ``datasets``).
    """
    groups = set(groups)
    raw = np.asarray(slc, dtype=np.complex64)
    slc = apodize(raw) if apodize_amp else raw
    pw = np.abs(slc).astype(np.float64) ** 2
    adb = db(pw)
    med = float(np.median(adb))
    m = bright_mask(adb)
    bg = ~ndimage.binary_dilation(m, iterations=3)
    if bg.sum() < 50:
        bg = ~m
    f: dict[str, float] = {}

    if "amp" in groups:
        inten = pw / (np.median(pw) + _EPS)
        top = np.sort(pw.ravel())[::-1]
        f.update({
            "amp_peak_rel_db": float(adb.max() - med),
            "amp_p99_rel_db": float(np.percentile(adb, 99) - med),
            "amp_p90_rel_db": float(np.percentile(adb, 90) - med),
            "amp_std_db": float(adb.std()),
            "amp_bright_mean_rel_db": float(adb[m].mean() - med),
            "amp_log_kurtosis": float(np.log10(np.mean(inten ** 2) / (np.mean(inten) ** 2 + _EPS) + _EPS)),
            "amp_top1pct_energy": float(top[: max(1, top.size // 100)].sum() / (top.sum() + _EPS)),
            "amp_n_peaks_15db": float(np.sum((adb == ndimage.maximum_filter(adb, 5)) & (adb > adb.max() - 15))),
        })

    if "sa" in groups:
        subs = subaperture_slcs(raw, k=k, axis=1)
        amps = subaperture_amplitudes(subs)
        cv = anisotropy_cv(amps)
        coh = mean_adjacent_coherence(subs)
        mx = amps.max(axis=0) / (amps.mean(axis=0) + _EPS)
        cvb, cvb_med, cvb90 = _stats(cv, m)
        cvg = float(np.median(cv[bg]))
        cohb, _, _ = _stats(coh, m)
        cohg = float(np.median(coh[bg]))
        # dominant-look distribution across bright pixels (different facets -> different looks)
        am = amps.argmax(axis=0)[m]
        # centroid of look energy (-1..1) per bright pixel: spread = scatterers with different look angles
        w = np.arange(k)[:, None] - (k - 1) / 2
        cen = (w * amps[:, m] ** 2).sum(0) / ((amps[:, m] ** 2).sum(0) + _EPS) / max((k - 1) / 2, 1)
        f.update({
            "sa_cv_bright_mean": cvb, "sa_cv_bright_median": cvb_med, "sa_cv_bright_p90": cvb90,
            "sa_cv_bg_median": cvg, "sa_cv_bright_minus_bg": cvb - cvg,
            "sa_maxratio_bright_mean": float(mx[m].mean()),
            "sa_coh_bright_mean": cohb, "sa_coh_bg_median": cohg, "sa_coh_bright_minus_bg": cohb - cohg,
            "sa_argmax_entropy": _entropy(am, k),
            "sa_look_centroid_std": float(cen.std()) if cen.size else np.nan,
            "sa_look_centroid_absmean": float(np.abs(cen).mean()) if cen.size else np.nan,
        })

    if "rs" in groups:
        rsubs = subaperture_slcs(raw, k=2, axis=0)
        ramps = subaperture_amplitudes(rsubs)
        rcv = anisotropy_cv(ramps)
        rcoh = local_coherence(rsubs[0], rsubs[1])
        f.update({
            "rs_cv_bright_mean": float(rcv[m].mean()),
            "rs_coh_bright_mean": float(rcoh[m].mean()),
            "rs_coh_bright_minus_bg": float(rcoh[m].mean() - np.median(rcoh[bg])),
        })

    if "ph" in groups:
        # azimuth / range phase-difference consistency (deterministic targets -> stable gradient)
        for name, x in (("az", slc[:, 1:] * np.conj(slc[:, :-1])), ("rg", slc[1:, :] * np.conj(slc[:-1, :]))):
            num = np.abs(ndimage.uniform_filter(x.real, 5) + 1j * ndimage.uniform_filter(x.imag, 5))
            den = ndimage.uniform_filter(np.abs(x), 5) + _EPS
            c = num / den
            mm = m[:, 1:] if name == "az" else m[1:, :]
            f[f"ph_grad_consistency_{name}_bright"] = float(c[mm].mean())
            f[f"ph_grad_consistency_{name}_bg"] = float(np.median(c[~mm]))

    if "tx" in groups:
        an = (adb - med) / 20.0
        gy, gx = np.gradient(ndimage.uniform_filter(an, 3))
        g = np.hypot(gx, gy)
        q = np.clip(((an + 0.5) / 2.5 * 8).astype(int), 0, 7)
        f.update({"tx_grad_mean": float(g.mean()), "tx_grad_std": float(g.std()),
                  "tx_grad_bright_mean": float(g[m].mean())})
        for nm, (dr, dc) in (("rg", (1, 0)), ("az", (0, 1))):
            c_, h_, e_ = _glcm_lite(q, 8, dr, dc)
            f.update({f"tx_glcm_contrast_{nm}": c_, f"tx_glcm_homog_{nm}": h_, f"tx_glcm_energy_{nm}": e_})

    if "shape" in groups:
        lab, n = ndimage.label(m)
        f["shape_n_components"] = float(n)
        f["shape_area_px"] = float(m.sum())
        f["shape_bright_frac"] = float(m.mean())
        rr, cc = np.nonzero(m)
        rs = float(row_ss) if row_ss and np.isfinite(row_ss) else 1.0
        cs = float(col_ss) if col_ss and np.isfinite(col_ss) else 1.0
        metric = bool(row_ss and col_ss and np.isfinite(row_ss) and np.isfinite(col_ss))
        if rr.size >= 3:
            xy = np.stack([rr * rs, cc * cs], 1)
            ev = np.sort(np.linalg.eigvalsh(np.cov(xy.T)))[::-1]
            major, minor = 4 * np.sqrt(max(ev[0], 0)), 4 * np.sqrt(max(ev[1], 0))
        else:
            major = minor = np.nan
        f["shape_elongation"] = float(major / (minor + 1e-6)) if np.isfinite(major) else np.nan
        f["shape_major_m"] = float(major) if metric else np.nan
        f["shape_minor_m"] = float(minor) if metric else np.nan
        f["shape_area_m2"] = float(m.sum() * rs * cs) if metric else np.nan
        f["shape_row_ss"] = float(row_ss) if row_ss else np.nan
        f["shape_col_ss"] = float(col_ss) if col_ss else np.nan
    return f


# --------------------------------------------------------------------------------------------
# CNN tensor
# --------------------------------------------------------------------------------------------
def _pool(x: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return x
    h, w = x.shape[-2] // f * f, x.shape[-1] // f * f
    x = x[..., :h, :w]
    return x.reshape(x.shape[:-2] + (h // f, f, w // f, f)).mean(axis=(-3, -1))


def tensor_channel_names(k: int = 4, phase: bool = True, coherence: bool = True) -> list[str]:
    names = ["amp_db"] + [f"subap_{i}" for i in range(k)]
    if coherence:
        names.append("subap_coherence")
    if phase:
        names += ["cos_dphi_az", "sin_dphi_az"]
    return names


def resample_to_metric(t: np.ndarray, row_ss: float, col_ss: float, pixel_m: float = 0.5,
                       out_size: int = 64) -> np.ndarray:
    """Resample a full-resolution ``(C, H, W)`` tensor to a common ground pixel of ``pixel_m``
    metres (bilinear), then centre-crop / pad (with each channel's median) to ``out_size``.

    Chip footprints differ a lot between collects (e.g. 0.12 m vs 0.30 m range spacing), so on the
    native grid the same aircraft spans very different pixel counts; this gives the CNN a
    consistent metric scale (needed for size classes). Phase channels are resampled as values
    (their texture, not exact phase, is what survives)."""
    zr, zc = row_ss / pixel_m, col_ss / pixel_m
    out = np.empty((t.shape[0], out_size, out_size), np.float32)
    for i, ch in enumerate(t):
        z = ndimage.zoom(ch, (zr, zc), order=1, mode="nearest")
        canvas = np.full((out_size, out_size), np.median(ch), np.float32)
        h, w = z.shape
        r0, c0 = max(0, (h - out_size) // 2), max(0, (w - out_size) // 2)
        z = z[r0:r0 + out_size, c0:c0 + out_size]
        h, w = z.shape
        pr, pc = (out_size - h) // 2, (out_size - w) // 2
        canvas[pr:pr + h, pc:pc + w] = z
        out[i] = canvas
    return out


def to_tensor(slc: np.ndarray, k: int = 4, downsample: int = 2, phase: bool = True,
              coherence: bool = True, resample_m: float | None = None, row_ss: float | None = None,
              col_ss: float | None = None, out_size: int = 64, apodize_amp: bool = True) -> np.ndarray:
    """Multi-channel float32 tensor ``(C, H/ds, W/ds)``.

    Channels (see ``tensor_channel_names``):
      0       amp_db: normalised dB amplitude of the apodized chip (power pooled before the log when downsampling)
      1..K    sub-aperture amplitudes (azimuth looks, each normalised to unit mean power, then dB
              relative to the full-res chip median /20, clipped) -- the look-angle dependence
      K+1     mean adjacent-look coherence (0..1)
      K+2,K+3 cos/sin of the azimuth phase difference s[c+1] s*[c] (pooled as complex, unit norm)
    Sub-aperture channel order is meaningful: an azimuth flip reverses it (see ``datasets``).
    With ``resample_m`` (+ ``row_ss``/``col_ss``) the native-resolution channels are resampled to a
    common metric pixel and cropped/padded to ``out_size`` (``downsample`` is then ignored).
    """
    if resample_m:
        full = to_tensor(slc, k=k, downsample=1, phase=phase, coherence=coherence, apodize_amp=apodize_amp)
        return resample_to_metric(full, row_ss, col_ss, resample_m, out_size)
    raw = np.asarray(slc, dtype=np.complex64)
    slc = apodize(raw) if apodize_amp else raw
    pw = np.abs(slc).astype(np.float64) ** 2
    ref = np.median(db(pw))
    chans = [np.clip((db(_pool(pw, downsample)) - ref) / 20.0, -1.5, 3.0)]
    subs = subaperture_slcs(raw, k=k, axis=1)
    amps = subaperture_amplitudes(subs) ** 2 * np.mean(np.abs(raw).astype(np.float64) ** 2)
    for i in range(k):
        chans.append(np.clip((db(_pool(amps[i], downsample)) - ref) / 20.0, -1.5, 3.0))
    if coherence:
        chans.append(_pool(mean_adjacent_coherence(subs), downsample))
    if phase:
        x = np.zeros_like(slc)
        x[:, 1:] = slc[:, 1:] * np.conj(slc[:, :-1])
        x[:, 0] = x[:, 1]
        xp = _pool(x.real, downsample) + 1j * _pool(x.imag, downsample)
        u = xp / (np.abs(xp) + _EPS)
        chans += [u.real, u.imag]
    return np.stack(chans).astype(np.float32)
