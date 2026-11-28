"""End-to-end SAR aircraft classification pipeline (see DESIGN.md).

Stages, run in order (pick a subset with --stages):

  download  fetch curated airport SICD (SLC) scenes from the Umbra bucket
  chips     CFAR detection + 128x128 complex chip extraction -> work/chips/manifest.csv
  label     rule-based weak labels -> work/chips/labels.csv (human labels are kept)
  review    build work/reports/review.html for human labeling
  cluster   cluster all chips (unsupervised) -> work/reports/clusters.html for labeling groups
  train     train + cross-validate (leave-one-scene-out) and write metrics reports

Examples:
  # everything, on two scenes, with the gradient-boosting baseline
  python -m sar_aircraft.pipeline --scenes incheon boneyard_az

  # after importing human labels (python -m sar_aircraft.review import labels.csv), retrain
  python -m sar_aircraft.pipeline --stages train --models gbm cnn

Labels are weak (heuristic) until you review chips; metrics then measure agreement with the
heuristic, not real accuracy. The reports flag this.
"""

import argparse
import logging
import sys
import time

from sar_aircraft import chips, cluster, review, scenes, train, weak_labels

STAGES = ["download", "chips", "label", "review", "cluster", "train"]
JOBS = ["is_aircraft", "size_class"]

log = logging.getLogger("sar_aircraft.pipeline")


def _run(name, fn, argv):
    log.info("=== %s: %s", name, " ".join(argv))
    start = time.time()
    rc = fn(argv)
    log.info("=== %s finished in %.0f s", name, time.time() - start)
    if rc not in (None, 0):
        raise SystemExit(f"stage '{name}' failed with exit code {rc}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument(
        "--scenes", nargs="+", default=["incheon", "boneyard_az", "dfw"],
        help="curated scene names or indexes (see: python -m sar_aircraft.scenes --list)",
    )
    ap.add_argument("--max-detections", type=int, default=None, help="cap per scene")
    ap.add_argument("--jobs", nargs="+", choices=JOBS, default=JOBS)
    ap.add_argument("--models", nargs="+", choices=["gbm", "cnn"], default=["gbm"])
    ap.add_argument("--epochs", type=int, default=40, help="CNN epochs")
    ap.add_argument("--review-limit", type=int, default=600)
    ap.add_argument("--clusters", type=int, default=20, help="number of clusters")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if "download" in args.stages:
        _run("download", scenes.main, ["--download", *args.scenes])
    if "chips" in args.stages:
        a = ["--scene", *args.scenes]
        if args.max_detections:
            a += ["--max-detections", str(args.max_detections)]
        _run("chips", chips.main, a)
    if "label" in args.stages:
        _run("label", weak_labels.main, ["--montage"])
    if "review" in args.stages:
        _run("review", review.main, ["--limit", str(args.review_limit)])
    if "cluster" in args.stages:
        _run("cluster", cluster.main, ["--k", str(args.clusters)])
    if "train" in args.stages:
        for job in args.jobs:
            for model in args.models:
                a = ["--job", job, "--model", model]
                if model == "cnn":
                    a += ["--epochs", str(args.epochs)]
                _run(f"train {job}/{model}", train.main, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
