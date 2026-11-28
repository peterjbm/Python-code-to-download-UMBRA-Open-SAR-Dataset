"""Curated Umbra SICD scenes over airports / airbases, plus a downloader.

Reuses ``download_s3_files.py`` (repo root) as a library. One SICD per site is
pinned so disk use stays bounded (~10 GB for all sites).

CLI::

    python -m sar_aircraft.scenes --list            # show curated scenes
    python -m sar_aircraft.scenes --download 2      # download the first 2 scenes
    python -m sar_aircraft.scenes --download incheon boneyard_az
    python -m sar_aircraft.scenes --discover        # list every SICD under the site prefixes
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

from . import config
from .sicd_io import scene_id_from_path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from download_s3_files import (  # noqa: E402
    DEFAULT_BUCKET, download_one, human_size, iter_objects, local_path_for, make_client,
)

BUCKET = DEFAULT_BUCKET
SICD_SUFFIX = ("_sicd.nitf",)


@dataclass(frozen=True)
class Scene:
    name: str          # short site name
    site: str          # human-readable site
    key: str           # S3 key of the SICD
    size: int          # bytes

    @property
    def scene_id(self) -> str:
        """SICD filename stem without the ``_SICD`` suffix (DESIGN.md)."""
        return scene_id_from_path(self.key)

    def local_path(self, dest: Path | str = None) -> Path:
        dest = Path(dest if dest is not None else config.SICD_DIR)
        return dest / os.path.basename(self.key)


# Ordered smallest/most useful first. Sizes verified by listing the bucket (2026-11).
SCENES: list[Scene] = [
    Scene("incheon", "Incheon International Airport, South Korea",
          "sar-data/tasks/ad hoc/Incheon International Airport, South Korea/"
          "53dd67b6-a1ce-4ffc-9ff6-f57bbd8cac8d/2023-06-17-01-31-23_UMBRA-06/"
          "2023-06-17-01-31-23_UMBRA-06_SICD.nitf", 618_000_000),
    Scene("boneyard_az", "Aircraft Boneyard (Davis-Monthan AMARG), AZ",
          "sar-data/tasks/ad hoc/Aircraft Boneyard, AZ/8ab03be0-a3c5-41c0-b605-c5dfe503364b/"
          "2023-02-17-17-04-17_UMBRA-04_SICD.nitf", 1_699_000_000),
    Scene("dfw", "Dallas/Fort Worth International Airport, TX",
          "sar-data/tasks/ad hoc/DFW Airport/0e46bf49-4f33-495e-9894-4027e4c836b1/"
          "2023-06-09-05-06-11_UMBRA-06/2023-06-09-05-06-11_UMBRA-06_SICD.nitf", 1_788_000_000),
    Scene("toulouse", "Toulouse-Blagnac Airport (Airbus), France",
          "sar-data/tasks/ad hoc/Toulouse–Blagnac Airport/"
          "2023-06-05-10-10-15_UMBRA-06_SICD.nitf", 1_870_000_000),
    Scene("david_fuentes", "David Fuentes Airbase, Chile",
          "sar-data/tasks/David Fuentes Airbase, Chile/0bc8cfff-35ef-4260-ab91-54e415af29f7/"
          "2023-07-30-02-47-44_UMBRA-04/2023-07-30-02-47-44_UMBRA-04_SICD.nitf", 1_664_000_000),
    Scene("al_watiya", "Al-Watiya Air Base, Libya",
          "sar-data/tasks/ad hoc/Al-Watiya_Air_Base_Libya/750e876d-1f66-403b-9254-ec425e3c921a/"
          "2024-06-05-20-40-46_UMBRA-04/2024-06-05-20-40-46_UMBRA-04_SICD.nitf", 2_341_000_000),
]
# Checked and found without SICD products (2026-11):
#   sar-data/tasks/ad hoc/Harry_Reid_Airport_Las_Vegas_Nevada/
#   sar-data/tasks/ad hoc/Davis_Monthan_Aircraft_Boneyard/
def _site_prefix(key: str) -> str:
    parts = key.split("/")
    n = 4 if parts[2] == "ad hoc" else 3
    return "/".join(parts[:n]) + "/"


SITE_PREFIXES = sorted({_site_prefix(s.key) for s in SCENES})


def list_scenes() -> list[dict]:
    """Curated scenes as dicts: name, site, scene_id, key, size, local_path, downloaded."""
    out = []
    for s in SCENES:
        d = asdict(s)
        d["scene_id"] = s.scene_id
        p = s.local_path()
        d["local_path"] = str(p)
        d["downloaded"] = p.is_file() and p.stat().st_size > 0
        out.append(d)
    return out


def get_scene(ref) -> Scene:
    """Look up a curated scene by index, short name or scene_id."""
    if isinstance(ref, Scene):
        return ref
    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        return SCENES[int(ref)]
    for s in SCENES:
        if ref in (s.name, s.scene_id):
            return s
    raise KeyError(f"unknown scene {ref!r}; choose from {[s.name for s in SCENES]}")


def download_scene(scene, dest: Path | str = None, client=None, overwrite=False) -> Path:
    """Download one curated scene's SICD into ``dest`` (flat: dest/<filename>).

    Skips the transfer if a file of the right size already exists.
    """
    scene = get_scene(scene)
    dest = Path(dest if dest is not None else config.SICD_DIR)
    dest.mkdir(parents=True, exist_ok=True)
    client = client or make_client(1)
    # Use the real object size (curated sizes are approximate).
    head = client.head_object(Bucket=BUCKET, Key=scene.key)
    size = head["ContentLength"]
    # download_one maps the full key under output_dir; download into a staging dir
    # then move to a flat layout dest/<filename>.
    final = scene.local_path(dest)
    if not overwrite and final.is_file() and final.stat().st_size == size:
        return final
    staging = dest / ".staging"
    download_one(client, BUCKET, scene.key, size, str(staging), overwrite)
    staged = Path(local_path_for(scene.key, str(staging)))
    os.replace(staged, final)
    shutil.rmtree(staging, ignore_errors=True)
    return final


def discover(client=None):
    """Yield (key, size) of every SICD under the curated site prefixes."""
    client = client or make_client(1)
    for p in SITE_PREFIXES:
        yield from iter_objects(client, BUCKET, p, SICD_SUFFIX)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list curated scenes")
    ap.add_argument("--discover", action="store_true", help="list all SICDs under site prefixes")
    ap.add_argument("--download", nargs="+", metavar="N|NAME",
                    help="download the first N scenes (single integer) or named scenes")
    ap.add_argument("--dest", default=str(config.SICD_DIR))
    args = ap.parse_args(argv)
    if args.list or not (args.download or args.discover):
        for i, d in enumerate(list_scenes()):
            print(f"[{i}] {d['name']:<14} {human_size(d['size']):>9}  "
                  f"{'local' if d['downloaded'] else '     '}  {d['scene_id']}  ({d['site']})")
    if args.discover:
        for key, size in discover():
            print(f"{human_size(size):>10}  {key}")
    if args.download:
        refs = args.download
        if len(refs) == 1 and refs[0].isdigit():
            refs = list(range(min(int(refs[0]), len(SCENES))))
        client = make_client(1)
        for r in refs:
            s = get_scene(r)
            print(f"downloading {s.name} ({human_size(s.size)}) ...", flush=True)
            print("  ->", download_scene(s, args.dest, client=client), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
