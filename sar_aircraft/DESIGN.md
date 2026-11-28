# SAR Aircraft Classification from Umbra SLC (SICD) — Design Spec

This is the shared contract between the pipeline modules. Change it only deliberately.

## Problem

Umbra's open catalog contains spotlight SLC collects (SICD NITF) over many airports and
airbases, but **no annotations**. We build a pipeline that:

1. **Downloads** SICD scenes over airfields (reusing `download_s3_files.py` as a library).
2. **Detects** bright, compact candidate targets with CFAR on the SLC magnitude.
3. **Extracts complex chips** around each candidate (keeping phase).
4. **Labels** candidates: weak physics/geometry rules first, then a human review sheet.
5. **Trains classifiers** for two jobs:
   - **Job A – `is_aircraft`**: `aircraft` vs `non_aircraft` (vehicles, buildings, lights, clutter).
   - **Job B – `size_class`** (aircraft only): `small` (<20 m length), `medium` (20–40 m), `large` (>40 m).
6. **Evaluates** with **scene-level splits** (no chips from the same scene in train and test) and reports
   which label source each metric is based on (`weak` vs `human`).

## Compute constraints

4 CPU cores, 15 GB RAM, no GPU, ~60 GB disk. Network: Umbra S3 and PyPI only (no OSM/HuggingFace).
Never load a full SICD into memory at full resolution if it exceeds ~3 GB complex64; read in blocks
(sarpy supports `reader[r0:r1, c0:c1]`). Keep at most ~15 GB of SICD on disk at once.

## Directory layout

```
sar_aircraft/
  DESIGN.md            this file
  config.py            shared constants (paths, chip size, class names)   [data agent]
  scenes.py            curated airport scene list + downloader            [data agent]
  sicd_io.py           SICD reading helpers (sarpy)                       [data agent]
  detect.py            CFAR candidate detection                           [data agent]
  chips.py             chip extraction -> chips/ + manifest               [data agent]
  geometry.py          target shape measurements (length/width/etc)       [labeling agent]
  weak_labels.py       rule-based weak labels                             [labeling agent]
  review.py            HTML review sheet + label import                   [labeling agent]
  cluster.py           unsupervised clustering + cluster-level labeling   [coordinator]
  features.py          SLC features: amplitude, sub-aperture, handcrafted [model agent]
  datasets.py          torch Dataset over manifest                        [model agent]
  models.py            baseline (gradient boosting) + small CNN           [model agent]
  train.py / evaluate.py                                                  [model agent]
  pipeline.py          end-to-end CLI orchestrating all stages            [integration]
  tests/               pytest, using synthetic chips (no network)
```
Runtime data lives under `work/` (git-ignored): `work/sicd/`, `work/chips/`, `work/models/`, `work/reports/`.

## Chip format (the contract)

- Chip size: **128 x 128** pixels of the original SLC grid (`config.CHIP_SIZE = 128`), centred on the detection peak.
- File: `work/chips/<scene_id>/<chip_id>.npz` containing
  - `slc`: `complex64`, shape `(128, 128)` — raw complex samples (row = range, col = azimuth per SICD grid)
- `chip_id` = `f"{scene_id}_{row:06d}_{col:06d}"`; `scene_id` = SICD filename stem without `_SICD`.
- Manifest: `work/chips/manifest.csv`, one row per chip, columns:

| column | type | meaning |
| --- | --- | --- |
| `chip_id` | str | unique id |
| `scene_id` | str | source collect |
| `path` | str | npz path relative to `work/chips/` |
| `row`, `col` | int | peak location in full SICD pixel grid |
| `lat`, `lon` | float | geolocation of the peak (sarpy projection), NaN if unavailable |
| `row_ss`, `col_ss` | float | sample spacing in metres (SICD `Grid.Row.SS`, `Grid.Col.SS`) |
| `peak_db` | float | peak magnitude, dB |
| `cfar_snr_db` | float | peak over local clutter estimate, dB |
| `blob_area_px` | int | connected component area at CFAR threshold |

The labeling agent adds columns via a **separate** file, never by rewriting the manifest:

`work/chips/labels.csv`: `chip_id, is_aircraft, size_class, length_m, width_m, label_source, confidence`
- `is_aircraft` ∈ {`aircraft`, `non_aircraft`, `unknown`}
- `size_class` ∈ {`small`, `medium`, `large`, ``} (empty if not aircraft)
- `label_source` ∈ {`weak`, `cluster`, `human`} — priority human > cluster > weak. `cluster` labels come
  from a person labeling a whole cluster in `cluster.py` (applied to its core members, confidence 0.7);
  re-running weak labeling never overwrites `cluster` or `human` rows.

## Shared constants (`config.py`)

```python
CHIP_SIZE = 128
IS_AIRCRAFT_CLASSES = ["non_aircraft", "aircraft"]
SIZE_CLASSES = ["small", "medium", "large"]
SIZE_BOUNDS_M = (20.0, 40.0)
WORK_DIR = Path(os.environ.get("SAR_AIRCRAFT_WORK", "work"))
```
