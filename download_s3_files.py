#!/usr/bin/env python3
"""Download files from the public Umbra Open SAR Data Catalog on AWS S3.

No AWS credentials are required: the bucket is public and requests are unsigned.

Examples:
    # List what would be downloaded
    python download_s3_files.py --prefix "sar-data/tasks/ad hoc/Bhopal_India/" --dry-run

    # Download .tif and .json files (the default) into ./Data
    python download_s3_files.py --prefix "sar-data/tasks/ad hoc/Bhopal_India/"

    # Download only metadata, using 8 parallel workers
    python download_s3_files.py --prefix "sar-data/tasks/" --ext .json --workers 8

    # Download specific product types from several folders at once
    python download_s3_files.py --type GEC SICD METADATA \
        --prefix "sar-data/tasks/Bingham Copper Mine/" "sar-data/tasks/ad hoc/Bhopal_India/"

    # Read folders from a text file (one per line) and mix product types with extensions
    python download_s3_files.py --prefix-file prefixes.txt --type CSI --ext .json
"""

import argparse
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import unquote

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_BUCKET = "umbra-open-data-catalog"
DEFAULT_PREFIX = (
    "sar-data/tasks/ad hoc/Indian_Institute_of_Science/"
    "432eb431-9fc0-4db6-a945-e48498869b98/2024-02-23-04-37-05_UMBRA-04/"
)
DEFAULT_EXTENSIONS = (".tif", ".json")

# Umbra product types and the filename endings that identify them.
PRODUCT_TYPES = {
    "GEC": ("_gec.tif",),            # Geocoded Ellipsoid Corrected GeoTIFF
    "CSI": ("_csi.tif",),            # Color Sub-aperture Image GeoTIFF
    "SICD": ("_sicd.nitf",),         # Sensor Independent Complex Data
    "SIDD": ("_sidd.nitf",),         # Sensor Independent Derived Data
    "CSI-SIDD": ("_csi-sidd.nitf",), # CSI in SIDD (NITF) format
    "CPHD": (".cphd",),              # Compensated Phase History Data
    "METADATA": ("_metadata.json",), # Umbra collect metadata
    "STAC": (".stac.v2.json", "_stac-metadata.json"),  # STAC item metadata
}
TRANSFER_THREADS = 10  # boto3's default concurrency for a single multipart download

log = logging.getLogger("umbra-downloader")


def make_client(max_workers):
    """Create an unsigned S3 client sized for the given number of threads."""
    config = Config(
        signature_version=UNSIGNED,
        # Each file download uses up to TRANSFER_THREADS connections for multipart transfers.
        max_pool_connections=max_workers * TRANSFER_THREADS + 2,
        retries={"max_attempts": 5, "mode": "adaptive"},
    )
    return boto3.client("s3", config=config)


def normalize_prefix(prefix):
    """Accept prefixes copied from the browser (e.g. 'ad%20hoc') as well as raw keys."""
    return unquote(prefix).lstrip("/")


def build_suffixes(exts, types):
    """Combine --ext and --type into the filename endings to match (empty = match all)."""
    if exts is None and not types:
        exts = list(DEFAULT_EXTENSIONS)
    suffixes = []
    for e in exts or []:
        e = e.lower()
        suffixes.append(e if e.startswith(".") else "." + e)
    for t in types or []:
        suffixes.extend(PRODUCT_TYPES[t])
    if exts == []:  # bare --ext means "everything"
        return ()
    return tuple(dict.fromkeys(suffixes))


def product_type_of(key):
    """Best-effort label for a file, used in the dry-run summary."""
    name = key.lower()
    for label, endings in PRODUCT_TYPES.items():
        if name.endswith(endings):
            return label
    ext = os.path.splitext(name)[1]
    return ext or "(no extension)"


def read_prefix_file(path):
    """Read prefixes from a text file: one per line, blank lines and # comments ignored."""
    with open(path, encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.lstrip().startswith("#")]


def iter_objects(client, bucket, prefix, extensions):
    """Yield (key, size) for every object under prefix whose name matches extensions."""
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue  # "folder" placeholder objects
            if extensions and not key.lower().endswith(extensions):
                continue
            yield key, obj["Size"]


def local_path_for(key, output_dir):
    """Map an S3 key to a local path, refusing keys that would escape output_dir."""
    root = os.path.abspath(output_dir)
    path = os.path.abspath(os.path.join(root, key))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"Refusing to write outside output directory: {key}")
    return path


def remove_stale_temp_files(path):
    """Delete temp files ("<name>.<8 random chars>") left by a previously interrupted download."""
    directory, name = os.path.split(path)
    pattern = re.compile(re.escape(name) + r"\.[0-9A-Za-z]{8}$")
    for entry in os.listdir(directory):
        if pattern.match(entry):
            os.remove(os.path.join(directory, entry))


def download_one(client, bucket, key, size, output_dir, overwrite):
    """Download one object. Returns 'downloaded' or 'skipped'."""
    path = local_path_for(key, output_dir)
    if not overwrite and os.path.isfile(path) and os.path.getsize(path) == size:
        return "skipped"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    remove_stale_temp_files(path)
    # boto3 writes to a temporary "<name>.<random>" file and renames it only once the
    # transfer completes, so an interrupted download never leaves a truncated file behind.
    client.download_file(bucket, key, path)
    return "downloaded"


def human_size(num_bytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024 or unit == "TB":
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Download files from the public Umbra Open SAR Data Catalog (AWS S3).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help="S3 bucket name")
    parser.add_argument(
        "--prefix",
        nargs="+",
        help="One or more S3 key prefixes (folders) to download. Spaces may be written "
        "as-is or as %%20. Defaults to an example collect if neither --prefix nor "
        "--prefix-file is given.",
    )
    parser.add_argument(
        "--prefix-file",
        metavar="FILE",
        help="Text file with one prefix per line (blank lines and # comments ignored)",
    )
    parser.add_argument(
        "-o", "--output", default="Data", help="Local directory to save files into"
    )
    parser.add_argument(
        "--ext",
        nargs="*",
        default=None,
        help="File extensions to download, e.g. --ext .tif .nitf. Pass --ext with no values "
        "to download everything. Default: .tif .json (unless --type is given)",
    )
    type_names = {t.lower(): t for t in PRODUCT_TYPES}
    parser.add_argument(
        "-t", "--type",
        nargs="+",
        type=lambda v: type_names.get(v.lower(), v),
        choices=list(PRODUCT_TYPES),
        metavar="TYPE",
        help="Umbra product types to download (case-insensitive): "
        + ", ".join(PRODUCT_TYPES) + ". Can be combined with --ext; files matching either are downloaded.",
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=4, help="Number of parallel downloads"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files that already exist locally with the same size",
    )
    parser.add_argument(
        "-n", "--dry-run", action="store_true", help="List matching files without downloading"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    prefixes = list(args.prefix or [])
    if args.prefix_file:
        try:
            prefixes += read_prefix_file(args.prefix_file)
        except OSError as exc:
            parser.error(f"cannot read --prefix-file: {exc}")
    if not prefixes:
        if args.prefix_file:
            parser.error(f"no prefixes found in {args.prefix_file}")
        prefixes = [DEFAULT_PREFIX]
    args.prefixes = list(dict.fromkeys(normalize_prefix(p) for p in prefixes))
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )

    suffixes = build_suffixes(args.ext, args.type)
    client = make_client(args.workers)

    found = {}  # key -> size; a dict also de-duplicates overlapping prefixes
    for prefix in args.prefixes:
        try:
            matches = list(iter_objects(client, args.bucket, prefix, suffixes))
        except (BotoCoreError, ClientError) as exc:
            log.error("Failed to list s3://%s/%s: %s", args.bucket, prefix, exc)
            return 2
        if not matches:
            log.warning("No matching files under s3://%s/%s", args.bucket, prefix)
        elif len(args.prefixes) > 1:
            log.info("%5d file(s)  %s", len(matches), prefix)
        found.update(matches)
    objects = list(found.items())

    if not objects:
        log.warning("Nothing to download (matching: %s)", ", ".join(suffixes) or "any file")
        return 1

    total_bytes = sum(size for _, size in objects)
    log.info("Found %d file(s), %s total.", len(objects), human_size(total_bytes))

    if args.dry_run:
        for key, size in objects:
            print(f"{human_size(size):>10}  {key}")
        summary = {}
        for key, size in objects:
            entry = summary.setdefault(product_type_of(key), [0, 0])
            entry[0] += 1
            entry[1] += size
        print("\nBy type:")
        for label, (n, size) in sorted(summary.items(), key=lambda kv: -kv[1][1]):
            print(f"  {label:<16}{n:>6} file(s)  {human_size(size):>10}")
        return 0

    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = {
            pool.submit(
                download_one, client, args.bucket, key, size, args.output, args.overwrite
            ): key
            for key, size in objects
        }
        for i, future in enumerate(as_completed(futures), start=1):
            key = futures[future]
            try:
                result = future.result()
            except (BotoCoreError, ClientError, OSError, ValueError) as exc:
                counts["failed"] += 1
                log.error("[%d/%d] FAILED  %s: %s", i, len(objects), key, exc)
                continue
            counts[result] += 1
            log.info("[%d/%d] %-10s %s", i, len(objects), result, key)
    except KeyboardInterrupt:
        # Worker threads can't be interrupted mid-transfer, so exit immediately instead of
        # waiting for in-flight downloads. Only fully downloaded files have their final
        # name, so the next run re-downloads the rest and cleans up the temp files.
        log.warning(
            "\nInterrupted: %d downloaded, %d skipped. Run the same command again to resume.",
            counts["downloaded"], counts["skipped"],
        )
        logging.shutdown()
        os._exit(130)
    pool.shutdown()

    log.info(
        "Done: %d downloaded, %d skipped (already present), %d failed. Files are in %s",
        counts["downloaded"], counts["skipped"], counts["failed"],
        os.path.abspath(args.output),
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
