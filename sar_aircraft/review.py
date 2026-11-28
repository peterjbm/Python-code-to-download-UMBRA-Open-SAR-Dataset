"""Human-in-the-loop label review without a server.

``python -m sar_aircraft.review html [--limit N] [--scene S] [--out work/reports/review.html]``
    writes ONE self-contained HTML file (thumbnails embedded as base64 PNG) showing chips as
    dB-magnitude images grouped/sorted by weak label and confidence. For every chip the reviewer
    clicks aircraft / not aircraft / unknown and (for aircraft) a size class. Progress is kept in
    the browser's localStorage; "Export labels CSV" downloads ``chip_id,is_aircraft,size_class``.

``python -m sar_aircraft.review import <downloaded.csv>``
    merges those decisions into ``work/chips/labels.csv`` with ``label_source=human`` and
    ``confidence=1.0`` (human rows always override weak rows; newer human rows override older ones).

Keyboard shortcuts in the page: ``j``/``k`` or arrow keys move, ``a`` aircraft, ``n`` not aircraft,
``u`` unknown, ``1``/``2``/``3`` small/medium/large, ``0`` clear size, ``x`` clear decision.
The images are slant-plane SLC magnitude (row = range vertically, col = azimuth horizontally);
the white bar is 10 m in azimuth. Pixels may be anisotropic, so the displayed aspect is
approximate.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .weak_labels import (IS_AIRCRAFT_VALUES, LABEL_COLUMNS, load_chip, merge_labels, read_labels,
                          write_labels)

MAX_HTML_BYTES = 30 * 1024 * 1024


def chip_to_uint8(slc: np.ndarray, lo_pct: float = 30.0, hi_pct: float = 99.9,
                  min_range_db: float = 15.0, max_range_db: float = 40.0,
                  apodise: bool = True) -> np.ndarray:
    """dB magnitude scaled to uint8 for display: black at the p30 clutter level, white near peak.

    By default the chip is Hann-apodised first (see :func:`geometry.apodize`) so sinc sidelobes
    of bright points do not draw fake crosses.
    """
    from .geometry import apodize
    if apodise:
        slc = apodize(slc)
    db = 20 * np.log10(np.abs(np.asarray(slc)).astype(np.float64) + 1e-12)
    lo, hi = np.percentile(db, [lo_pct, hi_pct])
    hi = float(np.clip(hi, lo + min_range_db, lo + max_range_db))
    return (np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def context_to_uint8(scene_id: str, row: int, col: int, row_ss: float, col_ss: float,
                     extent_m: float = 64.0, out_px: int = 192, sicd_dir=None) -> np.ndarray | None:
    """Isotropic (square-in-metres) dB thumbnail of an ``extent_m`` window around a detection,
    read from the SICD if it is on disk (else None). Much easier to judge than the 128 px chip,
    whose footprint can be as small as 15 m x 37 m. The detection is at the image centre."""
    from PIL import Image
    from .geometry import apodize
    from .weak_labels import read_context
    ctx = read_context(scene_id, int(row), int(col), float(row_ss), float(col_ss), extent_m, sicd_dir)
    if ctx is None:
        return None
    blk, valid = ctx
    inten = np.abs(apodize(blk)) ** 2
    inten[~valid] = np.median(inten[valid]) if valid.any() else 1.0
    db = 10 * np.log10(inten + 1e-12)
    lo, hi = np.percentile(db, [30, 99.9])
    hi = float(np.clip(hi, lo + 15, lo + 40))
    u8 = (np.clip((db - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    # resample to a square metric grid (mean over the anisotropic samples)
    return np.asarray(Image.fromarray(u8).resize((out_px, out_px), Image.BOX))


def jpeg_b64(u8: np.ndarray, quality: int = 80) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def png_b64(u8: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(u8).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def chip_png_b64(slc: np.ndarray, upsample: int = 1) -> str:
    from PIL import Image
    im = Image.fromarray(chip_to_uint8(slc))
    if upsample > 1:
        im = im.resize((im.width * upsample, im.height * upsample), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _num(x, nd=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if np.isfinite(x) else None


def build_items(manifest: pd.DataFrame, labels: pd.DataFrame, features: pd.DataFrame | None,
                chips_dir: Path, *, scenes=None, limit=None, upsample=1, per_label_balance=True,
                context_m: float | None = 48.0, context_px: int = 192, sicd_dir=None,
                random_sample: bool = False, seed: int = 0):
    """Select and encode chips for the review page.

    With ``limit``: by default a class-balanced selection (most confident weak aircraft, most
    aircraft-like unknowns, least confident non_aircraft -- the chips where review helps most).
    ``random_sample=True`` instead draws a uniform random sample: use that to *estimate weak-label
    precision/recall* without selection bias.
    """
    man = manifest.copy()
    if scenes:
        man = man[man["scene_id"].isin(scenes)]
    lab = labels.set_index("chip_id") if len(labels) else pd.DataFrame(columns=LABEL_COLUMNS[1:])
    df = man.join(lab, on="chip_id", how="left", rsuffix="_lab")
    df["is_aircraft"] = df["is_aircraft"].fillna("unknown").replace("", "unknown")
    df["size_class"] = df["size_class"].fillna("")
    df["label_source"] = df["label_source"].fillna("")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    if features is not None and len(features) and "aircraft_score" in features:
        extra = features.set_index("chip_id")[[c for c in ("aircraft_score", "rule") if c in features]]
        df = df.join(extra, on="chip_id", how="left")
    if "aircraft_score" not in df:
        df["aircraft_score"] = np.nan
    if "rule" not in df:
        df["rule"] = ""
    df["rule"] = df["rule"].fillna("")
    order = {"aircraft": 0, "unknown": 1, "non_aircraft": 2}
    df["_o"] = df["is_aircraft"].map(order).fillna(1)
    # aircraft: most confident first; unknown: most aircraft-like first; non_aircraft: least confident first
    score = pd.to_numeric(df["aircraft_score"], errors="coerce").fillna(0.0)
    df["_k"] = np.select([df["is_aircraft"] == "aircraft", df["is_aircraft"] == "unknown"],
                         [-df["confidence"], -score], default=df["confidence"])
    df = df.sort_values(["_o", "_k", "chip_id"])
    if limit and len(df) > limit:
        if random_sample:
            df = df.sample(limit, random_state=seed).sort_values(["_o", "_k", "chip_id"])
        elif per_label_balance:
            # keep every weak class represented: aircraft & unknown first, then fill with non_aircraft
            parts = [g for _, g in df.groupby("_o", sort=True)]
            quota = max(limit // max(len(parts), 1), 1)
            take = [g.head(quota) for g in parts]
            used = sum(len(t) for t in take)
            rest = pd.concat([g.iloc[quota:] for g in parts])
            df = pd.concat(take + [rest.head(max(limit - used, 0))]).sort_values(["_o", "_k", "chip_id"])
        else:
            df = df.head(limit)
    items = []
    for r in df.to_dict("records"):
        try:
            slc = load_chip(chips_dir, r["path"])
        except Exception as e:  # pragma: no cover - missing chip
            print(f"skip {r['chip_id']}: {e}", file=sys.stderr)
            continue
        ctx = None
        if context_m:
            try:
                u8 = context_to_uint8(r["scene_id"], r["row"], r["col"], r["row_ss"], r["col_ss"],
                                      context_m, context_px, sicd_dir)
                ctx = jpeg_b64(u8) if u8 is not None else None
            except Exception as e:  # pragma: no cover - unreadable SICD
                print(f"no context for {r['chip_id']}: {e}", file=sys.stderr)
        items.append(dict(ctx=ctx, ctxm=context_m if ctx else None,
            id=r["chip_id"], scene=r["scene_id"], weak=r["is_aircraft"], conf=_num(r["confidence"], 2),
            size=r["size_class"], src=r["label_source"], L=_num(r.get("length_m")), W=_num(r.get("width_m")),
            score=_num(r.get("aircraft_score"), 2), rule=r.get("rule", ""),
            rss=_num(r.get("row_ss"), 3), css=_num(r.get("col_ss"), 3), n=int(slc.shape[0]),
            img=chip_png_b64(slc, upsample)))
    return items


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SAR Chip Review</title>
<style>
:root{--bg:#f5f5f4;--fg:#1c1917;--card:#fff;--muted:#78716c;--line:#d6d3d1;--ac:#15803d;--na:#b91c1c;--un:#a16207;--focus:#2563eb}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#1c1917;--fg:#f5f5f4;--card:#292524;--muted:#a8a29e;--line:#44403c;--focus:#60a5fa}}
:root[data-theme="dark"]{--bg:#1c1917;--fg:#f5f5f4;--card:#292524;--muted:#a8a29e;--line:#44403c;--focus:#60a5fa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
header h1{font-size:16px;margin:0 12px 0 0}
select,button{font:inherit;padding:6px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}
button.primary{background:var(--focus);color:#fff;border-color:var(--focus)}
#stats{color:var(--muted);margin-left:auto}
#help{color:var(--muted);padding:6px 16px;font-size:12px}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px;padding:10px 16px 40px}
.card{background:var(--card);border:2px solid var(--line);border-radius:8px;padding:6px;outline:none}
.card.focus{border-color:var(--focus);box-shadow:0 0 0 2px var(--focus)}
.card.d-aircraft{border-color:var(--ac)}.card.d-non_aircraft{border-color:var(--na)}.card.d-unknown{border-color:var(--un)}
.imgw{position:relative;background:#000;border-radius:4px;overflow:hidden}
.imgw img{display:block;width:100%;height:auto;image-rendering:pixelated}
.bar{position:absolute;left:6px;bottom:6px;height:3px;background:#fff}
.view{position:absolute;right:4px;top:3px;font-size:10px;color:#fff;background:rgba(0,0,0,.55);padding:0 4px;border-radius:3px}
.cross{position:absolute;left:50%;top:50%;width:9px;height:9px;margin:-5px;border:1px solid rgba(255,80,80,.7);border-radius:50%}
.meta{font-size:11px;color:var(--muted);margin:4px 0;word-break:break-all}
.weak{font-weight:600}.w-aircraft{color:var(--ac)}.w-non_aircraft{color:var(--na)}.w-unknown{color:var(--un)}
.btns{display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px}
.btns button{padding:6px 2px;font-size:12px}
.btns button.on.b-aircraft{background:var(--ac);color:#fff}.btns button.on.b-non_aircraft{background:var(--na);color:#fff}.btns button.on.b-unknown{background:var(--un);color:#fff}
.sz{margin-top:4px;width:100%}
@media (max-width:520px){header{position:static}main{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;padding:8px 16px}header{padding:8px 16px}#stats{margin-left:0;width:100%}}
</style></head><body>
<header>
 <h1>SAR Chip Review</h1>
 <select id="fWeak"><option value="">weak: all</option><option>aircraft</option><option>unknown</option><option>non_aircraft</option></select>
 <select id="fDone"><option value="">all chips</option><option value="todo">undecided</option><option value="done">decided</option></select>
 <select id="fScene"><option value="">all scenes</option></select>
 <button id="accept" title="Accept the weak label for all visible undecided chips">Accept weak (visible)</button>
 <button id="export" class="primary">Export labels CSV</button>
 <button id="clear">Reset</button>
 <span id="stats"></span>
</header>
<div id="help">Keys: j/k or arrows move &middot; a aircraft &middot; n not aircraft &middot; u unknown &middot; 1/2/3 small/medium/large &middot; 0 clear size &middot; x clear &middot; c toggle context/chip. Images are square-in-metres context windows read from the SICD (tap/c to see the raw 128 px chip, whose footprint can be only ~15 x 37 m). White bar = 10 m. Red circle = detection peak (may sit on an aircraft's edge). Small = &lt;20 m, medium 20&ndash;40 m, large &gt;40 m (longest dimension). Then run <code>python -m sar_aircraft.review import &lt;csv&gt;</code>.</div>
<main id="grid"></main>
<script>
const ITEMS = __ITEMS__;
const KEY = "sar_review_" + __KEY__;
const LABELS = {aircraft:"aircraft", non_aircraft:"not aircraft", unknown:"unknown"};
let D = {};
try { D = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { D = {}; }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(D)); } catch (e) {} }
const grid = document.getElementById("grid");
const fWeak = document.getElementById("fWeak"), fDone = document.getElementById("fDone"), fScene = document.getElementById("fScene");
[...new Set(ITEMS.map(it => it.scene))].sort().forEach(s => { const o = document.createElement("option"); o.value = o.textContent = s; fScene.appendChild(o); });
let visible = [], cur = 0;
const CHIPVIEW = new Set();
function esc(s){ return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function card(it, i){
  const d = D[it.id] || {};
  const showCtx = it.ctx && !CHIPVIEW.has(it.id);
  const barPct = showCtx ? 1000 / it.ctxm : (it.css ? Math.min(100, 1000 / (it.n * it.css)) : 0);
  const src = showCtx ? `data:image/jpeg;base64,${it.ctx}` : `data:image/png;base64,${it.img}`;
  const el = document.createElement("div");
  el.className = "card" + (d.l ? " d-" + d.l : ""); el.tabIndex = -1; el.dataset.i = i;
  el.innerHTML = `<div class="imgw"><img loading="lazy" alt="chip ${esc(it.id)}" src="${src}"><div class="cross"></div>${barPct ? `<div class="bar" style="width:${barPct}%"></div>` : ""}<span class="view">${showCtx ? it.ctxm + " m context" : "128px chip"}${it.ctx ? " (tap to switch)" : ""}</span></div>
  <div class="meta"><span class="weak w-${esc(it.weak)}">${esc(LABELS[it.weak] || it.weak)}</span> ${it.conf != null ? it.conf.toFixed(2) : ""} ${esc(it.size)} ${it.src === "human" ? "(human)" : ""}<br>
  L ${it.L ?? "?"} m &times; W ${it.W ?? "?"} m &middot; score ${it.score ?? "?"} &middot; ${esc(it.rule)}<br>${esc(it.id)}</div>
  <div class="btns">${Object.keys(LABELS).map(l => `<button class="b-${l}${d.l === l ? " on" : ""}" data-l="${l}">${LABELS[l]}</button>`).join("")}</div>
  <select class="sz"><option value="">size: -</option>${["small","medium","large"].map(s => `<option${d.s === s ? " selected" : ""}>${s}</option>`).join("")}</select>`;
  el.querySelectorAll("button").forEach(b => b.onclick = () => { cur = i; decide(b.dataset.l); });
  el.querySelector("select").onchange = e => { cur = i; setSize(e.target.value); };
  el.onclick = e => { if (e.target.tagName === "IMG") { cur = i; if (it.ctx) { CHIPVIEW.has(it.id) ? CHIPVIEW.delete(it.id) : CHIPVIEW.add(it.id); refresh(i); } else focus(); } };
  return el;
}
function render(){
  const w = fWeak.value, dn = fDone.value, sc = fScene.value;
  visible = ITEMS.filter(it => (!w || it.weak === w) && (!sc || it.scene === sc) &&
    (!dn || (dn === "done") === !!(D[it.id] && D[it.id].l)));
  grid.replaceChildren(...visible.map(card));
  cur = Math.min(cur, Math.max(visible.length - 1, 0)); focus(false); stats();
}
function refresh(i){ const old = grid.children[i]; if (old) { const n = card(visible[i], i); grid.replaceChild(n, old); } focus(false); stats(); }
function stats(){
  const n = Object.values(D).filter(d => d.l).length;
  const c = {aircraft:0, non_aircraft:0, unknown:0}; Object.values(D).forEach(d => { if (d.l) c[d.l]++; });
  document.getElementById("stats").textContent = `${n}/${ITEMS.length} decided (A ${c.aircraft} / N ${c.non_aircraft} / U ${c.unknown}) · showing ${visible.length}`;
}
function focus(scroll = true){
  [...grid.querySelectorAll(".card.focus")].forEach(e => e.classList.remove("focus"));
  const el = grid.children[cur]; if (!el) return; el.classList.add("focus");
  if (scroll) el.scrollIntoView({block: "nearest"});
}
function decide(l){
  const it = visible[cur]; if (!it) return;
  const d = D[it.id] || {}; d.l = l;
  if (l === "aircraft" && !d.s && it.size) d.s = it.size;
  if (l !== "aircraft") d.s = "";
  D[it.id] = d; save(); refresh(cur);
  if (cur < visible.length - 1) { cur++; focus(); }
}
function setSize(s){
  const it = visible[cur]; if (!it) return;
  const d = D[it.id] || {}; d.s = s; if (s && !d.l) d.l = "aircraft"; D[it.id] = d; save(); refresh(cur);
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key, cols = Math.max(1, Math.round(grid.clientWidth / ((grid.children[0] || {}).offsetWidth || 230)));
  const mv = {j:1, ArrowRight:1, k:-1, ArrowLeft:-1, ArrowDown:cols, ArrowUp:-cols}[k];
  if (mv) { cur = Math.max(0, Math.min(visible.length - 1, cur + mv)); focus(); e.preventDefault(); return; }
  if (k === "a") decide("aircraft"); else if (k === "n") decide("non_aircraft"); else if (k === "u") decide("unknown");
  else if (k === "1" || k === "2" || k === "3") setSize(["small","medium","large"][+k - 1]);
  else if (k === "0") setSize("");
  else if (k === "c") { const it = visible[cur]; if (it && it.ctx) { CHIPVIEW.has(it.id) ? CHIPVIEW.delete(it.id) : CHIPVIEW.add(it.id); refresh(cur); } }
  else if (k === "x") { const it = visible[cur]; if (it) { delete D[it.id]; save(); refresh(cur); } }
});
[fWeak, fDone, fScene].forEach(s => s.onchange = () => { cur = 0; render(); });
document.getElementById("accept").onclick = () => {
  const todo = visible.filter(it => !(D[it.id] && D[it.id].l));
  if (!todo.length || !confirm(`Accept the weak label for ${todo.length} visible undecided chips?`)) return;
  todo.forEach(it => { D[it.id] = {l: it.weak, s: it.weak === "aircraft" ? it.size : ""}; }); save(); render();
};
document.getElementById("clear").onclick = () => { if (confirm("Discard all decisions in this browser?")) { D = {}; save(); render(); } };
document.getElementById("export").onclick = () => {
  const rows = [["chip_id","is_aircraft","size_class"]];
  ITEMS.forEach(it => { const d = D[it.id]; if (d && d.l) rows.push([it.id, d.l, d.l === "aircraft" ? (d.s || "") : ""]); });
  const blob = new Blob([rows.map(r => r.join(",")).join("\n") + "\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "human_labels_" + new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-") + ".csv";
  document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
};
render();
</script></body></html>
"""


def render_html(items: list, key: str = "default") -> str:
    data = json.dumps(items, separators=(",", ":")).replace("</", "<\\/")
    return _HTML.replace("__ITEMS__", data).replace("__KEY__", json.dumps(html.escape(key)))


def generate_review_html(out_path=None, *, manifest_path=None, labels_path=None, scenes=None,
                         limit=None, upsample=1, key=None, context_m: float | None = 48.0,
                         sicd_dir=None, random_sample: bool = False, seed: int = 0) -> Path:
    manifest_path = Path(manifest_path or config.MANIFEST_PATH)
    chips_dir = manifest_path.parent
    man = pd.read_csv(manifest_path)
    labels = read_labels(labels_path or config.LABELS_PATH)
    fpath = chips_dir / "weak_features.csv"
    feats = pd.read_csv(fpath) if fpath.exists() else None
    items = build_items(man, labels, feats, chips_dir, scenes=scenes, limit=limit, upsample=upsample,
                        context_m=context_m, sicd_dir=sicd_dir, random_sample=random_sample, seed=seed)
    page = render_html(items, key or ("-".join(sorted(scenes)) if scenes else "all"))
    while len(page.encode()) > MAX_HTML_BYTES and len(items) > 10:
        keep = int(len(items) * MAX_HTML_BYTES / len(page.encode()) * 0.95)
        print(f"review page {len(page.encode()) / 1e6:.1f} MB > 30 MB: keeping {keep} of {len(items)} "
              "chips (use --limit/--scene)", file=sys.stderr)
        # drop from the tail of each weak class proportionally (items are class-sorted)
        idx = np.linspace(0, len(items) - 1, keep).round().astype(int)
        items = [items[i] for i in sorted(set(idx))]
        page = render_html(items, key or ("-".join(sorted(scenes)) if scenes else "all"))
    out_path = Path(out_path or config.REPORTS_DIR / "review.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def import_human_labels(csv_path, labels_path=None) -> pd.DataFrame:
    """Merge an exported review CSV into labels.csv as human labels. Returns the merged table."""
    labels_path = Path(labels_path or config.LABELS_PATH)
    hum = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    missing = {"chip_id", "is_aircraft"} - set(hum.columns)
    if missing:
        raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
    if "size_class" not in hum:
        hum["size_class"] = ""
    hum = hum[hum["chip_id"].str.len() > 0].copy()
    hum["is_aircraft"] = hum["is_aircraft"].str.strip()
    hum["size_class"] = hum["size_class"].str.strip()
    bad = ~hum["is_aircraft"].isin(IS_AIRCRAFT_VALUES)
    if bad.any():
        raise ValueError(f"invalid is_aircraft values: {sorted(hum.loc[bad, 'is_aircraft'].unique())}")
    bad = ~hum["size_class"].isin(config.SIZE_CLASSES + [""])
    if bad.any():
        raise ValueError(f"invalid size_class values: {sorted(hum.loc[bad, 'size_class'].unique())}")
    hum.loc[hum["is_aircraft"] != "aircraft", "size_class"] = ""
    new = pd.DataFrame({"chip_id": hum["chip_id"], "is_aircraft": hum["is_aircraft"],
                        "size_class": hum["size_class"], "length_m": np.nan, "width_m": np.nan,
                        "label_source": "human", "confidence": 1.0})
    merged = merge_labels(read_labels(labels_path), new, override_human=True)
    write_labels(merged, labels_path)
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(description="SAR chip review sheet (HTML) and human label import")
    sub = ap.add_subparsers(dest="cmd")
    h = sub.add_parser("html", help="generate the review HTML (default)")
    h.add_argument("--out", default=None)
    h.add_argument("--manifest", default=None)
    h.add_argument("--labels", default=None)
    h.add_argument("--scene", action="append")
    h.add_argument("--limit", type=int, default=600)
    h.add_argument("--context-m", type=float, default=48.0,
                   help="context window (m) read from the SICD for display; 0 = chips only")
    h.add_argument("--sicd-dir", default=None)
    h.add_argument("--random", action="store_true",
                   help="uniform random sample of --limit chips (unbiased weak-label audit)")
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--upsample", type=int, default=1, help="embed PNGs upsampled (bigger file)")
    i = sub.add_parser("import", help="merge an exported CSV into labels.csv as human labels")
    i.add_argument("csv")
    i.add_argument("--labels", default=None)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("html", "import", "-h", "--help"):
        argv = ["html"] + argv
    args = ap.parse_args(argv)
    if args.cmd == "import":
        merged = import_human_labels(args.csv, args.labels)
        n = int((merged["label_source"] == "human").sum())
        print(f"merged -> {args.labels or config.LABELS_PATH}: {n} human rows of {len(merged)}")
        print(merged[merged["label_source"] == "human"]["is_aircraft"].value_counts().to_string())
        return 0
    out = generate_review_html(args.out, manifest_path=args.manifest, labels_path=args.labels,
                               scenes=args.scene, limit=args.limit, upsample=args.upsample,
                               context_m=args.context_m or None, sicd_dir=args.sicd_dir,
                               random_sample=args.random, seed=args.seed)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
