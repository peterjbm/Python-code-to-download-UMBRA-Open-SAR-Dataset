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
"""

import argparse
import logging
import os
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

log = logging.getLogger("umbra-downloader")


def make_client(max_workers):
    """Create an unsigned S3 client sized for the given number of threads."""
    config = Config(
        signature_version=UNSIGNED,
        max_pool_connections=max(10, max_workers),
        retries={"max_attempts": 5, "mode": "adaptive"},
    )
    return boto3.client("s3", config=config)


def normalize_prefix(prefix):
    """Accept prefixes copied from the browser (e.g. 'ad%20hoc') as well as raw keys."""
    return unquote(prefix).lstrip("/")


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


def download_one(client, bucket, key, size, output_dir, overwrite):
    """Download one object. Returns 'downloaded' or 'skipped'."""
    path = local_path_for(key, output_dir)
    if not overwrite and os.path.isfile(path) and os.path.getsize(path) == size:
        return "skipped"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".part"
    client.download_file(bucket, key, tmp_path)
    os.replace(tmp_path, path)  # only finished files get the final name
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
        default=DEFAULT_PREFIX,
        help="S3 key prefix (folder) to download. Spaces may be written as-is or as %%20.",
    )
    parser.add_argument(
        "-o", "--output", default="Data", help="Local directory to save files into"
    )
    parser.add_argument(
        "--ext",
        nargs="*",
        default=list(DEFAULT_EXTENSIONS),
        help="File extensions to download. Pass --ext with no values to download everything.",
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
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )

    prefix = normalize_prefix(args.prefix)
    extensions = tuple(e.lower() if e.startswith(".") else "." + e.lower() for e in args.ext)
    client = make_client(args.workers)

    try:
        objects = list(iter_objects(client, args.bucket, prefix, extensions))
    except (BotoCoreError, ClientError) as exc:
        log.error("Failed to list s3://%s/%s: %s", args.bucket, prefix, exc)
        return 2

    if not objects:
        log.warning(
            "No matching files found under s3://%s/%s (extensions: %s)",
            args.bucket, prefix, ", ".join(extensions) or "any",
        )
        return 1

    total_bytes = sum(size for _, size in objects)
    log.info("Found %d file(s), %s total.", len(objects), human_size(total_bytes))

    if args.dry_run:
        for key, size in objects:
            print(f"{human_size(size):>10}  {key}")
        return 0

    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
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

    log.info(
        "Done: %d downloaded, %d skipped (already present), %d failed. Files are in %s",
        counts["downloaded"], counts["skipped"], counts["failed"],
        os.path.abspath(args.output),
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
