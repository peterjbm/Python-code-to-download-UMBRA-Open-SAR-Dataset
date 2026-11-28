# Umbra Open SAR Data Downloader

A small command-line tool that downloads SAR imagery (`.tif`) and metadata (`.json`) from the public
[Umbra Open Data Catalog](https://registry.opendata.aws/umbra-open-data/) S3 bucket
(`umbra-open-data-catalog`). No AWS account or credentials are needed.

## Features

- Download one or many folders (prefixes) of the bucket in one run, keeping the folder structure locally
- Choose exactly which Umbra products you want (`--type GEC SICD METADATA`), by file extension (`--ext`), or both
- Parallel downloads (`--workers`)
- Re-runs pick up where they left off: files already downloaded at the right size are skipped
- Interrupted downloads never leave broken files (each file only gets its final name once it is complete); press Ctrl+C at any time and re-run to resume
- `--dry-run` shows what would be downloaded, with a size breakdown per product type
- Prefixes copied from the browser work as-is (`ad%20hoc` and `ad hoc` are both accepted)

## Requirements

- Python 3.8+
- [boto3](https://pypi.org/project/boto3/)

```bash
pip install -r requirements.txt
```

## Usage

```bash
python download_s3_files.py --prefix "<s3 prefix>" [options]
```

| Option | Default | Description |
| --- | --- | --- |
| `--prefix` | an example Indian Institute of Science collect | One or more S3 folders to download |
| `--prefix-file` | none | Text file listing folders, one per line |
| `-o`, `--output` | `Data` | Local directory to save files into |
| `-t`, `--type` | none | Umbra product types to download (see below) |
| `--ext` | `.tif .json` | Extensions to download; pass `--ext` with no values to download everything |
| `-w`, `--workers` | `4` | Number of parallel downloads |
| `--overwrite` | off | Re-download files that already exist locally |
| `-n`, `--dry-run` | off | List matching files and total size without downloading |
| `--bucket` | `umbra-open-data-catalog` | S3 bucket name |
| `-v`, `--verbose` | off | Verbose logging |

Run `python download_s3_files.py --help` for the full list.

### Examples

Preview a collect before downloading it:

```bash
python download_s3_files.py -n \
  --prefix "sar-data/tasks/ad hoc/Bhopal_India/f3ff6f0d-dc99-42dc-9704-3d9adc3f5e56/2024-02-14-16-57-13_UMBRA-07/"
```

Download it to a folder of your choice:

```bash
python download_s3_files.py -o ~/umbra_data \
  --prefix "sar-data/tasks/ad hoc/Bhopal_India/f3ff6f0d-dc99-42dc-9704-3d9adc3f5e56/2024-02-14-16-57-13_UMBRA-07/"
```

Download only the metadata for every Bhopal collect, 8 files at a time:

```bash
python download_s3_files.py --prefix "sar-data/tasks/ad hoc/Bhopal_India/" --ext .json -w 8
```

Download every file type (including `.nitf`, `.cphd`, and others) in a collect:

```bash
python download_s3_files.py --prefix "<prefix>" --ext
```

## Choosing file types

Each Umbra collect is published as several products. Pick the ones you want with `--type`
(case-insensitive, any number of them):

| Type | File | Description |
| --- | --- | --- |
| `GEC` | `*_GEC.tif` | Geocoded Ellipsoid Corrected image (GeoTIFF) |
| `CSI` | `*_CSI.tif` | Color Sub-aperture Image (GeoTIFF) |
| `SICD` | `*_SICD.nitf` | Sensor Independent Complex Data (complex SAR, large) |
| `SIDD` | `*_SIDD.nitf` | Sensor Independent Derived Data |
| `CSI-SIDD` | `*_CSI-SIDD.nitf` | CSI in SIDD format |
| `CPHD` | `*.cphd` | Compensated Phase History Data (raw phase history, very large) |
| `METADATA` | `*_METADATA.json` | Collect metadata |
| `STAC` | `*.stac.v2.json` | STAC catalog metadata |

```bash
# GeoTIFF + complex data + metadata for one collect
python download_s3_files.py --prefix "<prefix>" --type GEC SICD METADATA
```

`--type` and `--ext` can be combined; a file is downloaded if it matches either. If you use
`--type` without `--ext`, only the listed types are downloaded. Not every collect has every
product, so run with `-n` first. The summary at the end shows the count and size of each type:

```
By type:
  CPHD                89 file(s)    749.8 GB
  SICD               157 file(s)    318.8 GB
  GEC                157 file(s)     32.1 GB
  ...
```

## Downloading several folders at once

Pass several prefixes after `--prefix` (each in quotes):

```bash
python download_s3_files.py --type GEC METADATA \
  --prefix "sar-data/tasks/Greenbushes Mine, Australia/" "sar-data/tasks/ad hoc/Bhopal_India/"
```

Or list them in a text file, one per line (blank lines and lines starting with `#` are ignored;
no quotes needed):

```text
# prefixes.txt
sar-data/tasks/ad hoc/Bhopal_India/
sar-data/tasks/Greenbushes Mine, Australia/
```

```bash
python download_s3_files.py --prefix-file prefixes.txt --type GEC SIDD
```

`--prefix` and `--prefix-file` can be used together, and overlapping folders are only downloaded once.

## Finding a prefix

Browse the catalog at <https://umbra-open-data-catalog.s3.amazonaws.com/index.html>, or use the AWS CLI:

```bash
aws s3 ls --no-sign-request "s3://umbra-open-data-catalog/sar-data/tasks/ad hoc/"
```

Copy the path after the bucket name and pass it as `--prefix`.

## Exit codes

- `0`: success
- `1`: no matching files, or at least one download failed
- `2`: the bucket or prefix could not be listed

## Aircraft classification from SLC imagery (experimental)

The `sar_aircraft/` package builds on the downloader to train aircraft classifiers on Umbra
SLC (SICD) scenes over airports. See [`sar_aircraft/DESIGN.md`](sar_aircraft/DESIGN.md) for the design.

```bash
pip install -r requirements-ml.txt
python -m sar_aircraft.pipeline --scenes incheon boneyard_az dfw --models gbm cnn
```

| Stage | Module | Output |
| --- | --- | --- |
| Download airport SICD scenes | `scenes.py` | `work/sicd/` |
| CFAR detection + 128x128 complex chips | `detect.py`, `chips.py` | `work/chips/manifest.csv`, quicklook PNGs |
| Weak (rule-based) labels | `geometry.py`, `weak_labels.py` | `work/chips/labels.csv` |
| Human review sheet | `review.py` | `work/reports/review.html` |
| Features, training, evaluation | `features.py`, `models.py`, `train.py`, `evaluate.py` | `work/models/`, `work/reports/` |

Two jobs: **is_aircraft** (aircraft vs non-aircraft) and **size_class** (small / medium / large).
Features use the complex SLC: azimuth/range sub-aperture decomposition captures the anisotropic
scattering of man-made targets. Models: gradient boosting on handcrafted features and a ~99k-parameter
CNN; both train on CPU in minutes, evaluated with leave-one-scene-out cross-validation.

**Labels matter.** The Umbra catalog has no aircraft annotations, so labels start as weak heuristics
(by eye, fewer than half of weak "aircraft" chips are real aircraft). Metrics on weak labels measure
agreement with the heuristic, not accuracy. To get real numbers, label chips in `review.html`, export
the CSV, then:

```bash
python -m sar_aircraft.review import ~/Downloads/labels.csv
python -m sar_aircraft.pipeline --stages train --models gbm cnn
```

**Label faster with clustering.** `python -m sar_aircraft.cluster` groups all chips (including the
unlabeled ones) by their SLC features, normalised within each scene so that clusters reflect target
type rather than which collect a chip came from. Open `work/reports/clusters.html`, mark each cluster
*Aircraft*, *Not aircraft* or *Mixed*, export, and import:

```bash
python -m sar_aircraft.cluster import ~/Downloads/cluster_labels.csv
```

Only each cluster's most typical members (70% closest to its centre) are labeled, with
`label_source=cluster`; mixed clusters are skipped and human chip labels are never overwritten.
Evaluation reports cluster-labeled chips separately.

## Support

If you run into a problem or have a question, open an issue on this repository.
