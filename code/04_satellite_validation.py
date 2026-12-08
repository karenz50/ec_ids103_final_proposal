# satellite check of road surface on a stratified sample of osm segments, landsat 2010 vs 2024
#
# osm surface tags record when someone edited a road, not when it was paved. asphalt is dark in
# shortwave infrared and bare earth is bright, so each road is compared with a 60 to 150 m ring
# around it, which is robust to local soil, vegetation, and the landsat 5/7 to 8/9 sensor change
#
# unit         central 2 km of a trunk, primary, or secondary way at least 2 km long
# imagery      landsat collection 2 level 2, median of up to 6 least cloudy scenes
#                baseline  landsat 5/7, jun 2009 to mar 2011
#                endline   landsat 8/9, jun 2023 to dec 2024
# features     road minus background reflectance in six bands, ndvi and bare soil index contrast
# training     endline imagery of roads currently tagged paved or unpaved, l2 logistic, 5 fold cv
# prediction   upgraded if p(paved) < 0.5 at baseline and >= 0.5 at endline
#
# strata, sampled proportional to length
#   PAVED_NOW    tagged paved, no recorded change, finds upgrades osm missed
#   UNPAVED_NOW  tagged unpaved, false positive check
#   CAND         osm unpaved to paved change dated 2010 to 2024
#   NOTAG        no surface tag, tests the class default rule
#
# ambiguous or osm disagreeing segments go to a hand labeling queue in data/derived/labeling/

import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from scipy.optimize import minimize
from shapely.ops import substring

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DER = ROOT / "data/derived"
OUT = DER / "satellite"
LAB = DER / "labeling"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
CROP = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
CRS_M = "ESRI:102022"
BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
PERIODS = {"2010": ("2009-06-01/2011-03-31", ["landsat-5", "landsat-7"]),
           "2024": ("2023-06-01/2024-12-31", ["landsat-8", "landsat-9"])}
N_PER_STRATUM = {"PAVED_NOW": 70, "UNPAVED_NOW": 70, "CAND": 80, "NOTAG": 60}
SEG_KM = 2.0
SEED = 103
FEATS = ["d_blue", "d_green", "d_red", "d_nir08", "d_swir16", "d_swir22", "d_ndvi", "d_bsi", "road_swir16",
         "road_swir22"]


def sample_segments():
    r = gpd.read_file(DER / "roads.gpkg")
    r = r[r["cls"].isin(["trunk", "primary", "secondary"])].copy()
    r["len_km"] = r.length / 1000
    r["geometry"] = r.geometry.line_merge()  # gpkg stores ways as single part multilinestrings
    r = r[(r["len_km"] >= SEG_KM) & (r.geom_type == "LineString")]
    strata = {
        "PAVED_NOW": r[(r["status"] == "paved") & ~r["upgraded"]],
        "UNPAVED_NOW": r[r["status"] == "unpaved"],
        "CAND": r[r["upgraded"]],
        "NOTAG": r[r["status"] == "unknown"],
    }
    out = []
    for k, d in strata.items():
        # length weighted sampling without replacement, efraimidis spirakis keys
        n = min(N_PER_STRATUM[k], len(d))
        key = np.random.default_rng(SEED).random(len(d)) ** (1 / d["len_km"].to_numpy())
        s = d.iloc[np.argsort(-key)[:n]].copy()
        s["stratum"] = k
        s["pop_n"], s["pop_km"] = len(d), d["len_km"].sum()
        out.append(s)
    s = pd.concat(out)
    mid = [substring(g, g.length / 2 - SEG_KM * 500, g.length / 2 + SEG_KM * 500) for g in s.geometry]
    s = s.set_geometry(gpd.GeoSeries(mid, crs=s.crs, index=s.index))
    s["seg_id"] = np.arange(len(s))
    return gpd.GeoDataFrame(s, crs=r.crs)


def search(bbox, period):
    dt, plats = PERIODS[period]
    q = {"collections": ["landsat-c2-l2"], "bbox": bbox, "datetime": dt, "limit": 100,
         "query": {"platform": {"in": plats}, "eo:cloud_cover": {"lt": 50}}}
    feats = requests.post(STAC, json=q, timeout=120).json().get("features", [])
    feats = sorted(feats, key=lambda f: f["properties"]["eo:cloud_cover"])
    return feats[:6]


def read_scene(item, bbox):
    # server side crop of one scene, returns reflectance with clouds and fill as nan
    params = [("collection", "landsat-c2-l2"), ("item", item["id"])] + \
             [("assets", a) for a in BANDS + ["qa_pixel"]] + [("resampling", "nearest")]
    r = requests.get(f"{CROP}/{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}.tif", params=params, timeout=180)
    r.raise_for_status()
    with MemoryFile(r.content) as m, m.open() as src:
        a = src.read().astype("float32")
        tr, crs = src.transform, src.crs
    qa = a[len(BANDS)].astype("uint16")
    # qa_pixel bits: 0 fill, 1 dilated cloud, 3 cloud, 4 cloud shadow, 5 snow
    bad = ((qa & 0b111011) > 0) | (qa == 0)
    sr = a[:len(BANDS)] * 2.75e-5 - 0.2
    sr[:, bad] = np.nan
    sr[sr <= -0.19] = np.nan  # landsat 7 scan line gaps
    return sr, tr, crs


def composite(seg_ll, period):
    bbox = list(seg_ll.buffer(0.004).bounds)
    items = search(bbox, period)
    stacks, tr0, crs0 = [], None, None
    for it in items:
        try:
            a, tr, crs = read_scene(it, bbox)
        except Exception:
            continue
        if tr0 is None:
            tr0, crs0, shp = tr, crs, a.shape
        if a.shape != shp:
            continue
        stacks.append(a)
    if not stacks:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comp = np.nanmedian(np.stack(stacks), axis=0)
    return comp, tr0, crs0, len(stacks)


def features(comp, tr, crs, seg_ll):
    seg = gpd.GeoSeries([seg_ll], crs=4326)
    seg_m = seg.to_crs(CRS_M).iloc[0]
    ring = gpd.GeoSeries([seg_m.buffer(150).difference(seg_m.buffer(60))], crs=CRS_M).to_crs(crs).iloc[0]
    shp = comp.shape[1:]
    road = rasterize([(seg.to_crs(crs).iloc[0], 1)], out_shape=shp, transform=tr, all_touched=True,
                     fill=0).astype(bool)
    ring = rasterize([(ring, 1)], out_shape=shp, transform=tr, fill=0).astype(bool) & ~road
    f = {}
    for i, b in enumerate(BANDS):
        r, g = comp[i][road], comp[i][ring]
        f[f"road_{b}"], f[f"d_{b}"] = np.nanmedian(r), np.nanmedian(r) - np.nanmedian(g)
    red, nir, sw1, blue = (comp[BANDS.index(x)] for x in ("red", "nir08", "swir16", "blue"))
    ndvi = (nir - red) / (nir + red)
    bsi = ((sw1 + red) - (nir + blue)) / ((sw1 + red) + (nir + blue))
    f["d_ndvi"] = np.nanmedian(ndvi[road]) - np.nanmedian(ndvi[ring])
    f["d_bsi"] = np.nanmedian(bsi[road]) - np.nanmedian(bsi[ring])
    f["valid_road_px"] = int(np.isfinite(comp[4][road]).sum())
    return f


def process(seg_id, seg_ll):
    out = {"seg_id": seg_id}
    for p in PERIODS:
        c = None
        for _ in range(2):  # one retry on network error
            try:
                c = composite(seg_ll, p)
                break
            except Exception:
                continue
        if c is None:
            continue
        comp, tr, crs, n = c
        f = features(comp, tr, crs, seg_ll)
        out |= {f"{k}_{p}": v for k, v in f.items()} | {f"nscenes_{p}": n}
        np.save(OUT / f"chip_{seg_id}_{p}.npy", comp[[2, 1, 0, 4]])  # red, green, blue, swir1
    return out


def fit_logit(X, y, lam=1.0):
    # l2 penalized logistic regression on standardized features
    mu, sd = X.mean(0), X.std(0) + 1e-9

    def design(A):
        return np.column_stack([np.ones(len(A)), (A - mu) / sd])

    Z = design(X)

    def nll(b):
        eta = Z @ b
        return np.sum(np.logaddexp(0, eta) - y * eta) + lam * np.sum(b[1:] ** 2)

    b = minimize(nll, np.zeros(Z.shape[1]), method="BFGS").x

    def predict(A):
        return 1 / (1 + np.exp(-(design(A) @ b)))

    return predict, b


def valid(d, period):
    has_feats = d[[f"{c}_{period}" for c in FEATS]].notna().all(1)
    return has_feats & (d.get(f"valid_road_px_{period}", 0) >= 20)


def main():
    OUT.mkdir(exist_ok=True)
    LAB.mkdir(exist_ok=True)
    segs = sample_segments()
    print(segs.groupby("stratum").agg(n=("seg_id", "size"), pop_n=("pop_n", "first"), pop_km=("pop_km", "first")))
    ll = segs.geometry.to_crs(4326)
    with ThreadPoolExecutor(16) as ex:
        res = list(ex.map(process, segs["seg_id"], ll))
    f = pd.DataFrame(res)
    d = segs.drop(columns="geometry").merge(f, on="seg_id")

    # train on reference segments with endline imagery, 5 fold cv
    tr = d[d["stratum"].isin(["PAVED_NOW", "UNPAVED_NOW"]) & valid(d, "2024")].copy()
    X = tr[[f"{c}_2024" for c in FEATS]].to_numpy()
    y = (tr["stratum"] == "PAVED_NOW").to_numpy().astype(float)
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, 5, len(tr))
    cv = np.zeros(len(tr))
    for k in range(5):
        pred, _ = fit_logit(X[fold != k], y[fold != k])
        cv[fold == k] = pred(X[fold == k])
    tr["p_cv"] = cv
    model, coef = fit_logit(X, y)
    for p in PERIODS:
        m = valid(d, p)
        d.loc[m, f"p_paved_{p}"] = model(d.loc[m, [f"{c}_{p}" for c in FEATS]].to_numpy())
    d = d.merge(tr[["seg_id", "p_cv"]], on="seg_id", how="left")
    d["sat_upgrade"] = (d["p_paved_2010"] < 0.5) & (d["p_paved_2024"] >= 0.5)
    d["ambiguous"] = (d[["p_paved_2010", "p_paved_2024"]].sub(0.5).abs() < 0.2).any(axis=1)
    d.to_csv(OUT / "segment_classification.csv", index=False)
    segs[["seg_id", "stratum", "@osmId", "ref", "geometry"]].to_file(OUT / "sample_segments.gpkg")

    acc = ((tr["p_cv"] >= 0.5) == (y == 1)).mean()
    cm = pd.crosstab(tr["stratum"], tr["p_cv"] >= 0.5)
    summary = {"n_train": int(len(tr)), "cv_accuracy": float(acc), "confusion": cm.to_dict(),
               "coef": dict(zip(["const"] + FEATS, map(float, coef))), "by_stratum": summarize_strata(d)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))
    write_labeling_queue(d)


def summarize_strata(d):
    def share_paved(s):
        return float((s >= 0.5).mean())

    def n_valid(s):
        return int((s.notna() & d.loc[s.index, "p_paved_2024"].notna()).sum())

    by = d.groupby("stratum").agg(n=("seg_id", "size"), n_valid=("p_paved_2010", n_valid),
                                  paved_2010=("p_paved_2010", share_paved), paved_2024=("p_paved_2024", share_paved),
                                  pop_km=("pop_km", "first"))
    both = d.dropna(subset=["p_paved_2010", "p_paved_2024"])
    by["sat_upgrade"] = both.groupby("stratum")["sat_upgrade"].mean()
    by["ambiguous"] = both.groupby("stratum")["ambiguous"].mean()
    return by.to_dict(orient="index")


def write_labeling_queue(d):
    # ambiguous and osm disagreeing segments first
    q = d[d["stratum"].isin(["CAND", "PAVED_NOW", "NOTAG"])].copy()
    missed_by_sat = q["stratum"].eq("CAND") & ~q["sat_upgrade"]
    missed_by_osm = q["stratum"].eq("PAVED_NOW") & q["sat_upgrade"]
    q["priority"] = q["ambiguous"].astype(int) + missed_by_sat.astype(int) + missed_by_osm.astype(int)
    cols = ["seg_id", "stratum", "@osmId", "ref", "name", "upgrade_date", "p_paved_2010", "p_paved_2024",
            "sat_upgrade", "priority"]
    blank = {"hand_label_2010": "", "hand_label_2024": "", "hand_year_paved": "", "notes": ""}
    q.sort_values("priority", ascending=False)[cols].assign(**blank).to_csv(LAB / "labeling_queue.csv", index=False)


if __name__ == "__main__":
    main()
