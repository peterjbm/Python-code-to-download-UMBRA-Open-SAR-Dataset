"""SICD reading helpers (sarpy), plus an in-memory stand-in for tests.

Both :class:`SICDScene` and :class:`ArrayScene` expose the same small interface used
by ``detect.py`` and ``chips.py``:

    scene.scene_id, scene.shape -> (rows, cols), scene.row_ss, scene.col_ss (metres),
    scene.read_block(r0, r1, c0, c1) -> complex64 (r1-r0, c1-c0),
    scene.pixel_to_latlon(rows, cols) -> (lat, lon) arrays (NaN on failure),
    scene.close()

Rows/cols follow the SICD grid (row = range, col = azimuth).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def scene_id_from_path(path) -> str:
    """SICD filename stem without the ``_SICD`` suffix (DESIGN.md)."""
    stem = Path(str(path)).name
    for ext in (".nitf", ".ntf", ".NITF", ".NTF"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    for suf in ("_SICD", "_sicd"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
            break
    return stem


class _SceneBase:
    scene_id: str
    shape: tuple
    row_ss: float
    col_ss: float

    def read_block(self, r0, r1, c0, c1) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def pixel_to_latlon(self, rows, cols):
        rows = np.atleast_1d(np.asarray(rows, dtype=float))
        return np.full(rows.shape, np.nan), np.full(rows.shape, np.nan)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SICDScene(_SceneBase):
    """A SICD file opened with sarpy; reads are block-wise (never the whole image)."""

    def __init__(self, path):
        from sarpy.io.complex.converter import open_complex

        self.path = Path(path)
        self.scene_id = scene_id_from_path(self.path)
        self.reader = open_complex(str(self.path))
        meta = self.reader.sicd_meta
        if isinstance(meta, (list, tuple)):
            meta = meta[0]
        self.meta = meta
        self.shape = (int(meta.ImageData.NumRows), int(meta.ImageData.NumCols))
        self.row_ss = float(meta.Grid.Row.SS)
        self.col_ss = float(meta.Grid.Col.SS)

    def read_block(self, r0, r1, c0, c1) -> np.ndarray:
        nr, nc = self.shape
        r0, r1 = max(0, int(r0)), min(nr, int(r1))
        c0, c1 = max(0, int(c0)), min(nc, int(c1))
        if r1 <= r0 or c1 <= c0:
            return np.zeros((max(r1 - r0, 0), max(c1 - c0, 0)), np.complex64)
        data = self.reader[r0:r1, c0:c1]
        return np.ascontiguousarray(data, dtype=np.complex64)

    def pixel_to_latlon(self, rows, cols):
        rows = np.atleast_1d(np.asarray(rows, dtype=float))
        cols = np.atleast_1d(np.asarray(cols, dtype=float))
        lat = np.full(rows.shape, np.nan)
        lon = np.full(rows.shape, np.nan)
        if rows.size == 0:
            return lat, lon
        try:
            from sarpy.geometry.point_projection import image_to_ground_geo

            pts = np.stack([rows, cols], axis=-1)
            llh = np.asarray(image_to_ground_geo(pts, self.meta), dtype=float).reshape(-1, 3)
            lat[:], lon[:] = llh[:, 0], llh[:, 1]
        except Exception as exc:  # projection failures must never break the pipeline
            log.warning("geolocation failed for %s: %s", self.scene_id, exc)
        return lat, lon

    def corner_latlon(self):
        nr, nc = self.shape
        return self.pixel_to_latlon([0, 0, nr - 1, nr - 1], [0, nc - 1, nc - 1, 0])

    def close(self):
        try:
            self.reader.close()
        except Exception:
            pass


class ArrayScene(_SceneBase):
    """In-memory complex image with the scene interface (synthetic tests)."""

    def __init__(self, data, row_ss=0.5, col_ss=0.5, scene_id="synthetic", latlon_fn=None):
        self.data = np.asarray(data, dtype=np.complex64)
        self.shape = self.data.shape
        self.row_ss, self.col_ss = float(row_ss), float(col_ss)
        self.scene_id = scene_id
        self._latlon_fn = latlon_fn

    def read_block(self, r0, r1, c0, c1):
        nr, nc = self.shape
        r0, r1 = max(0, int(r0)), min(nr, int(r1))
        c0, c1 = max(0, int(c0)), min(nc, int(c1))
        return self.data[r0:r1, c0:c1].copy()

    def pixel_to_latlon(self, rows, cols):
        if self._latlon_fn is None:
            return super().pixel_to_latlon(rows, cols)
        return self._latlon_fn(np.atleast_1d(rows), np.atleast_1d(cols))


def open_scene(path_or_scene):
    """Open a SICD path, or pass through an already-open scene object."""
    if isinstance(path_or_scene, _SceneBase):
        return path_or_scene
    return SICDScene(path_or_scene)
