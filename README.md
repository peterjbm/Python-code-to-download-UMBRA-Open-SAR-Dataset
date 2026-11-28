# Umbra Open SAR Data Downloader

A small command-line tool that downloads SAR imagery (`.tif`) and metadata (`.json`) from the public
[Umbra Open Data Catalog](https://registry.opendata.aws/umbra-open-data/) S3 bucket
(`umbra-open-data-catalog`). No AWS account or credentials are needed.

## Features

- Download any folder (prefix) of the bucket, keeping its folder structure locally
- Filter by file extension (`.tif` and `.json` by default, or any extension, or everything)
- Parallel downloads (`--workers`)
- Re-runs pick up where they left off: files already downloaded at the right size are skipped
- Interrupted downloads never leave broken files (each file only gets its final name once it is complete); press Ctrl+C at any time and re-run to resume
- `--dry-run` shows what would be downloaded and the total size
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
| `--prefix` | an example Indian Institute of Science collect | S3 folder to download |
| `-o`, `--output` | `Data` | Local directory to save files into |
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

## Support

If you run into a problem or have a question, open an issue on this repository.
