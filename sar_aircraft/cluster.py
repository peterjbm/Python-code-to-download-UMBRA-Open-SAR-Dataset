"""Unsupervised clustering of all chips, and cluster-level labeling.

Groups every chip in the manifest (labelled or not, including the many ``unknown`` ones) by
its handcrafted SLC features (amplitude, sub-aperture, phase, texture, shape; see features.py),
so a person can label whole groups at once instead of chip by chip.

  python -m sar_aircraft.cluster                       # cluster + work/reports/clusters.html
  python -m sar_aircraft.cluster --k 30                # finer clusters (purer, more to review)
  python -m sar_aircraft.cluster import cluster_labels.csv [--core-pct 70]

In the HTML, mark each cluster aircraft / not aircraft / mixed and export ``cluster_labels.csv``
(columns ``cluster,is_aircraft``). ``import`` then labels the *core* members of each decided
cluster (those closest to its centre, ``--core-pct`` of them) with ``label_source=cluster``.
Mixed clusters are skipped. Human chip labels are never overwritten; weak labels are.

Cluster labels sit between weak and human labels in trust: a person judged a sample of the
cluster, not every chip. Training weights them by their confidence and the evaluation reports
them as their own ``label_source``, so they are never mistaken for true accuracy either.
"""

import argparse
import html
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sar_aircraft import config
from sar_aircraft import datasets as D
from sar_aircraft import features as F
from sar_aircraft.weak_labels import LABEL_COLUMNS, read_labels, write_labels

log = logging.getLogger("sar_aircraft.cluster")

CLUSTERS_PATH = config.CHIPS_DIR / "clusters.csv"
CLUSTER_CONFIDENCE = 0.7  # per-chip confidence given to cluster-level human decisions


# ------------------------------------------------------------------------------ clustering

def load_all_chips(manifest_path=None, labels_path=None) -> pd.DataFrame:
    """Every chip in the manifest, with its current label (``unknown`` if none)."""
    manifest_path = Path(manifest_path or config.MANIFEST_PATH)
    man = pd.read_csv(manifest_path)
    man["chips_dir"] = str(manifest_path.parent)
    lab = read_labels(labels_path)
    lab = D.resolve_labels(lab)[["chip_id", "is_aircraft", "label_source"]] if len(lab) else \
        pd.DataFrame(columns=["chip_id", "is_aircraft", "label_source"])
    df = man.merge(lab, on="chip_id", how="left")
    df["is_aircraft"] = df["is_aircraft"].replace("", np.nan).fillna("unknown")
    df["label_source"] = df["label_source"].replace("", np.nan).fillna("none")
    return df.reset_index(drop=True)


def _quantile_normal(X: pd.DataFrame, seed: int) -> np.ndarray:
    from sklearn.preprocessing import QuantileTransformer
    return QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution="normal",
                               random_state=seed).fit_transform(X)


def embed(X: pd.DataFrame, groups=None, n_components: int = 12, seed: int = 0):
    """Normalise the features and reduce them with PCA. Returns (Z, explained_variance).

    Features are mapped to a normal distribution by rank (heavy-tailed SAR statistics would
    otherwise dominate distances). If ``groups`` (scene ids) is given this is done *within each
    scene*: collects differ in resolution, pixel spacing and clutter level, and without it the
    clusters simply separate scenes rather than target types.
    """
    from sklearn.decomposition import PCA

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).fillna(0.0)
    X = X.loc[:, X.std() > 0]  # drop constant columns
    if groups is None:
        Xs = _quantile_normal(X, seed)
    else:
        groups = np.asarray(groups)
        Xs = np.zeros(X.shape)
        for gname in np.unique(groups):
            m = groups == gname
            Xs[m] = _quantile_normal(X[m], seed)
    pca = PCA(n_components=min(n_components, Xs.shape[1]), random_state=seed).fit(Xs)
    return pca.transform(Xs), float(pca.explained_variance_ratio_.sum())


def cluster(Z: np.ndarray, k: int, seed: int = 0):
    """KMeans. Returns (labels, distance to own centre, silhouette on a sample)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
    dist = np.linalg.norm(Z - km.cluster_centers_[km.labels_], axis=1)
    n = min(3000, len(Z))
    sil = float(silhouette_score(Z, km.labels_, sample_size=n, random_state=seed))
    return km.labels_, dist, sil


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-cluster size, weak-label composition and scene spread."""
    rows = []
    for c, g in df.groupby("cluster"):
        vc = g["is_aircraft"].value_counts()
        n_lab = int(vc.get("aircraft", 0) + vc.get("non_aircraft", 0))
        rows.append({
            "cluster": int(c), "n": len(g),
            "aircraft": int(vc.get("aircraft", 0)), "non_aircraft": int(vc.get("non_aircraft", 0)),
            "unknown": int(vc.get("unknown", 0)),
            "weak_aircraft_frac": round(vc.get("aircraft", 0) / n_lab, 2) if n_lab else np.nan,
            "n_scenes": g["scene_id"].nunique(),
            "top_scene_frac": round(g["scene_id"].value_counts(normalize=True).iloc[0], 2),
            "median_snr_db": round(float(g["cfar_snr_db"].median()), 1),
        })
    return pd.DataFrame(rows).sort_values("weak_aircraft_frac", ascending=False, na_position="last")


# ------------------------------------------------------------------------------ HTML

def _thumb_b64(r) -> str:
    """64 m context window from the SICD if present, else the chip itself."""
    from sar_aircraft import review as R
    u8 = None
    try:
        u8 = R.context_to_uint8(r.scene_id, r.row, r.col, r.row_ss, r.col_ss, extent_m=64.0, out_px=160)
    except Exception:  # SICD missing or window off the edge
        u8 = None
    if u8 is None:
        return "data:image/png;base64," + R.chip_png_b64(D.load_slc(r.chips_dir, r.path))
    return "data:image/jpeg;base64," + R.jpeg_b64(u8, quality=75)


def pick_examples(g: pd.DataFrame, n_core: int, n_random: int, seed: int = 0) -> pd.DataFrame:
    """The chips closest to the cluster centre (typical members) plus a random sample (spread)."""
    core = g.nsmallest(n_core, "dist")
    rest = g.drop(core.index)
    rnd = rest.sample(min(n_random, len(rest)), random_state=seed) if len(rest) else rest
    return pd.concat([core.assign(kind="typical"), rnd.assign(kind="random")])


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chip Clusters</title>
<style>
:root{--bg:#fafafa;--fg:#1d1d1f;--muted:#6b6b70;--card:#fff;--line:#e3e3e8;--air:#1f7a4d;--non:#b4372f;--mix:#8a6d00;--acc:#2456c9}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141416;--fg:#ececf0;--muted:#9a9aa2;--card:#1d1d21;--line:#303036;--air:#4cc38a;--non:#f07167;--mix:#e5c35c;--acc:#7ba2ff}}
:root[data-theme="dark"]{--bg:#141416;--fg:#ececf0;--muted:#9a9aa2;--card:#1d1d21;--line:#303036;--air:#4cc38a;--non:#f07167;--mix:#e5c35c;--acc:#7ba2ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center}
h1{font-size:18px;margin:0}.muted{color:var(--muted)}main{max-width:1200px;margin:0 auto;padding:16px}
.note{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:16px}
section{background:var(--card);border:1px solid var(--line);border-left:6px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:16px}
section.aircraft{border-left-color:var(--air)}section.non_aircraft{border-left-color:var(--non)}section.mixed{border-left-color:var(--mix)}
.top{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;justify-content:space-between}
.stats{font-size:13px;color:var(--muted)}.btns{display:flex;gap:6px;flex-wrap:wrap}
button{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer}
button.on.aircraft{background:var(--air);color:#fff;border-color:var(--air)}button.on.non_aircraft{background:var(--non);color:#fff;border-color:var(--non)}
button.on.mixed{background:var(--mix);color:#fff;border-color:var(--mix)}button.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:6px;margin-top:10px}
figure{margin:0;position:relative}figure img{width:100%;display:block;border-radius:6px;image-rendering:auto}
figure.random img{outline:2px dashed var(--line);outline-offset:-2px}
figcaption{font-size:11px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dot{position:absolute;top:50%;left:50%;width:8px;height:8px;margin:-4px;border:1.5px solid #ffd23f;border-radius:50%;pointer-events:none;top:calc(50% - 8px)}
</style></head><body>
<header><h1>Chip clusters</h1><span class="muted" id="progress"></span>
<button class="primary" id="export">Export cluster_labels.csv</button></header>
<main>
<div class="note">__INTRO__</div>
__SECTIONS__
</main>
<script>
const KEY="sar_cluster_labels___KEY__";let st={};
try{st=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){st={}}
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}}
function paint(){let n=0;document.querySelectorAll("section").forEach(s=>{const c=s.dataset.c,v=st[c]||"";
s.className=v;s.querySelectorAll("button[data-v]").forEach(b=>b.classList.toggle("on",b.dataset.v===v));if(v)n++});
document.getElementById("progress").textContent=n+" / "+__N__+" clusters decided"}
document.querySelectorAll("button[data-v]").forEach(b=>b.onclick=()=>{const c=b.closest("section").dataset.c;
st[c]=st[c]===b.dataset.v?"":b.dataset.v;if(!st[c])delete st[c];save();paint()});
document.getElementById("export").onclick=()=>{const rows=["cluster,is_aircraft"];
Object.keys(st).sort((a,b)=>a-b).forEach(c=>rows.push(c+","+st[c]));
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{type:"text/csv"}));
a.download="cluster_labels.csv";a.click()};paint();
</script></body></html>"""


def render_html(df: pd.DataFrame, summary: pd.DataFrame, n_core: int, n_random: int,
                key: str, seed: int = 0) -> str:
    sections = []
    for s in summary.itertuples():
        g = df[df.cluster == s.cluster]
        ex = pick_examples(g, n_core, n_random, seed)
        figs = []
        for r in ex.itertuples():
            cap = f"{r.is_aircraft[:3] if r.is_aircraft != 'unknown' else '?'} · {r.scene_id[:10]}"
            figs.append(f'<figure class="{r.kind}"><img loading="lazy" alt="" src="{_thumb_b64(r)}">'
                        f'<span class="dot"></span><figcaption>{html.escape(cap)}</figcaption></figure>')
        frac = "–" if pd.isna(s.weak_aircraft_frac) else f"{s.weak_aircraft_frac:.0%}"
        sections.append(
            f'<section data-c="{s.cluster}"><div class="top"><div><b>Cluster {s.cluster}</b> '
            f'<span class="stats">{s.n} chips · weak labels: {s.aircraft} aircraft / {s.non_aircraft} non / '
            f'{s.unknown} unknown (aircraft {frac}) · {s.n_scenes} scene(s), largest {s.top_scene_frac:.0%} · '
            f'median SNR {s.median_snr_db} dB</span></div><div class="btns">'
            f'<button data-v="aircraft">Aircraft</button><button data-v="non_aircraft">Not aircraft</button>'
            f'<button data-v="mixed">Mixed</button></div></div><div class="grid">{"".join(figs)}</div></section>')
    intro = (f"Each card is one cluster of chips with similar SLC features. The first {n_core} thumbnails are "
             f"the most typical members; dashed ones are a random sample showing the spread. Thumbnails are "
             f"64&nbsp;m windows with the detection at the centre (yellow ring). Mark a cluster <b>Aircraft</b> or "
             f"<b>Not aircraft</b> only if its typical members clearly are; otherwise <b>Mixed</b>. "
             f"Then export and run <code>python -m sar_aircraft.cluster import cluster_labels.csv</code>. "
             f"Progress is kept in this browser.")
    return (HTML_TEMPLATE.replace("__SECTIONS__", "\n".join(sections)).replace("__INTRO__", intro)
            .replace("__KEY__", key).replace("__N__", str(len(summary))))


# ------------------------------------------------------------------------------ import

def import_cluster_labels(csv_path, clusters_path=None, labels_path=None,
                          core_pct: float = 70.0, confidence: float = CLUSTER_CONFIDENCE) -> pd.DataFrame:
    """Apply cluster decisions to the core members of each cluster; returns the new labels table."""
    decisions = pd.read_csv(csv_path, dtype={"is_aircraft": str})
    decisions["is_aircraft"] = decisions["is_aircraft"].str.strip().str.lower()
    bad = set(decisions["is_aircraft"]) - {"aircraft", "non_aircraft", "mixed"}
    if bad:
        raise ValueError(f"unexpected is_aircraft values in {csv_path}: {sorted(bad)}")
    decided = decisions[decisions["is_aircraft"] != "mixed"].set_index("cluster")["is_aircraft"]

    cl = pd.read_csv(clusters_path or CLUSTERS_PATH)
    meta_path = Path(clusters_path or CLUSTERS_PATH).with_suffix(".json")
    if meta_path.exists():
        log.info("clusters from run: %s", json.loads(meta_path.read_text()).get("created"))
    cl = cl[cl["cluster"].isin(decided.index)].copy()
    cut = cl.groupby("cluster")["dist"].transform(lambda d: np.percentile(d, core_pct))
    core = cl[cl["dist"] <= cut].copy()
    core["is_aircraft"] = core["cluster"].map(decided)

    labels = read_labels(labels_path)
    human = set(labels.loc[labels["label_source"] == "human", "chip_id"])
    core = core[~core["chip_id"].isin(human)]
    prev = labels.set_index("chip_id")
    new = pd.DataFrame({
        "chip_id": core["chip_id"].to_numpy(),
        "is_aircraft": core["is_aircraft"].to_numpy(),
        # keep measured size for aircraft (size_class from weak geometry); drop it for non-aircraft
        "size_class": [prev["size_class"].get(c, "") if a == "aircraft" else ""
                       for c, a in zip(core["chip_id"], core["is_aircraft"])],
        "length_m": [prev["length_m"].get(c, np.nan) for c in core["chip_id"]],
        "width_m": [prev["width_m"].get(c, np.nan) for c in core["chip_id"]],
        "label_source": "cluster",
        "confidence": confidence,
    })
    out = pd.concat([labels[~labels["chip_id"].isin(new["chip_id"])], new])[LABEL_COLUMNS]
    out = out.sort_values("chip_id").reset_index(drop=True)
    write_labels(out, labels_path)
    return out


# ------------------------------------------------------------------------------ CLI

def run(k: int, n_core: int, n_random: int, seed: int, workers: int, out_html=None,
        per_scene: bool = True) -> pd.DataFrame:
    df = load_all_chips()
    log.info("computing features for %d chips (cached after the first run)...", len(df))
    X = D.feature_matrix(df, groups=F.DEFAULT_GROUPS, workers=workers, cache_dir=config.WORK_DIR / "cache")
    Z, ev = embed(X, groups=df["scene_id"] if per_scene else None, seed=seed)
    labels, dist, sil = cluster(Z, k, seed)
    df["cluster"], df["dist"] = labels, dist
    df[["chip_id", "scene_id", "cluster", "dist"]].to_csv(CLUSTERS_PATH, index=False, float_format="%.4f")
    summary = summarize(df)
    meta = {"created": pd.Timestamp.now().isoformat(timespec="seconds"), "k": k, "seed": seed,
            "n_chips": len(df), "per_scene_normalisation": per_scene, "pca_explained_variance": round(ev, 3), "silhouette": round(sil, 3),
            "features": list(X.columns)}
    CLUSTERS_PATH.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.REPORTS_DIR / "clusters_summary.csv", index=False)

    out_html = Path(out_html or config.REPORTS_DIR / "clusters.html")
    out_html.write_text(render_html(df, summary, n_core, n_random, key=f"k{k}s{seed}", seed=seed))
    log.info("PCA keeps %.0f%% of variance; silhouette %.2f (0 = overlapping, 1 = well separated)",
             100 * ev, sil)
    log.info("wrote %s, %s and %s (%.1f MB)", CLUSTERS_PATH, config.REPORTS_DIR / "clusters_summary.csv",
             out_html, out_html.stat().st_size / 1e6)
    return summary


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "import":
        ap = argparse.ArgumentParser(prog="python -m sar_aircraft.cluster import")
        ap.add_argument("csv", help="cluster_labels.csv exported from clusters.html")
        ap.add_argument("--core-pct", type=float, default=70.0,
                        help="label only this %% of each cluster's members closest to its centre")
        ap.add_argument("--confidence", type=float, default=CLUSTER_CONFIDENCE)
        a = ap.parse_args(argv[1:])
        out = import_cluster_labels(a.csv, core_pct=a.core_pct, confidence=a.confidence)
        src = out[out["label_source"] == "cluster"]
        print(f"{len(src)} chips labelled from clusters:")
        print(src["is_aircraft"].value_counts().to_string())
        print("\nAll labels by source:\n" + out.groupby(["label_source", "is_aircraft"]).size().to_string())
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=20, help="number of clusters")
    ap.add_argument("--typical", type=int, default=16, help="most typical chips shown per cluster")
    ap.add_argument("--random", type=int, default=8, help="random chips shown per cluster")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-per-scene", action="store_true",
                    help="normalise features globally instead of within each scene (clusters then "
                         "mostly separate scenes)")
    ap.add_argument("--out", default=None, help="HTML path (default work/reports/clusters.html)")
    a = ap.parse_args(argv)
    summary = run(a.k, a.typical, a.random, a.seed, a.workers, a.out,
                  per_scene=not a.no_per_scene)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
