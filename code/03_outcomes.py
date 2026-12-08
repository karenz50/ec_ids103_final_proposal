# outcomes beyond hansen tree cover loss, on the same 5 km grid as 02_market_access.py
#
# hansen counts plantation harvest and die back as loss, ignores regrowth, misses dry woodland
# thinning, and changed processing over time, so several outcomes are built side by side
#   hansen variants   loss at 30% vs 75% canopy, early (2011 to 2015) vs late (2016 to 2024)
#   esa cci           tree and cropland shares 2010 and 2020, tree to cropland transitions
#   ghsl              built surface share 2010 and 2020
#   worldpop          population 2010 and 2020, already in grid_ma.parquet

import importlib.util
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW, DER = ROOT / "data/raw", ROOT / "data/derived"

spec = importlib.util.spec_from_file_location("ma", ROOT / "code/02_market_access.py")
ma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ma)

CCI_CROP = [10, 11, 12, 20, 30]
CCI_TREE = [50, 60, 61, 62, 70, 71, 72, 80, 81, 82, 90, 100, 160, 170]
CCI_URBAN = [190]


def read_clipped(src, ken, pad=20_000):
    x0, y0, x1, y1 = ken.to_crs(src.crs).total_bounds
    win = from_bounds(x0 - pad, y0 - pad, x1 + pad, y1 + pad, src.transform).round_offsets().round_lengths()
    arr = src.read(1, window=win).astype("float32")
    if src.nodata is not None:
        arr[arr == src.nodata] = 0
    return arr, src.window_transform(win)


def protected_share(tr, shape):
    path = RAW / "osm_protected_areas.geojson"
    pa = gpd.read_file(path) if path.exists() else gpd.GeoDataFrame(geometry=[], crs=4326)
    pa = pa[pa.geom_type.isin(["Polygon", "MultiPolygon"])]
    share = np.zeros(shape)
    if len(pa):
        # rasterize at 500 m then average up to 5 km
        fine = rasterize([(g, 1) for g in pa.to_crs(ma.CRS).geometry], out_shape=(shape[0] * 10, shape[1] * 10),
                         transform=tr * tr.scale(0.1, 0.1), fill=0, dtype="uint8")
        share = fine.reshape(shape[0], 10, shape[1], 10).mean((1, 3))
    return pa, share


def hansen_annual(lossyear, cover, src_tr, src_crs, ken, pa):
    # national km2 lost per year by canopy threshold, inside and outside protected areas
    kmask = rasterize([(g, 1) for g in ken.to_crs(src_crs).geometry], out_shape=lossyear.shape,
                      transform=src_tr, fill=0, dtype="uint8") == 1
    pmask = np.zeros_like(kmask)
    if len(pa):
        pmask = rasterize([(g, 1) for g in pa.to_crs(src_crs).geometry], out_shape=lossyear.shape,
                          transform=src_tr, fill=0, dtype="uint8") == 1
    lat = src_tr.f + src_tr.e * (np.arange(lossyear.shape[0]) + 0.5)
    px_km2 = (abs(src_tr.a) * 111.32 * np.cos(np.radians(lat)) * abs(src_tr.e) * 110.57)[:, None]

    rows = []
    for y in range(1, 25):
        hit = (lossyear == y) & kmask
        for thr in (0, 30, 75):
            for where, m in (("protected", pmask), ("unprotected", ~pmask)):
                km2 = float(((hit & (cover >= thr) & m) * px_km2).sum())
                rows.append({"year": 2000 + y, "canopy": thr, "where": where, "km2": km2})
    return pd.DataFrame(rows)


def main():
    tr, shape, mask, ken = ma.make_grid()
    rows, cols = np.where(mask)
    out = pd.DataFrame({"row": rows, "col": cols})

    def grid(arr, src_tr, src_crs):
        return ma.array_to_grid(arr, src_tr, src_crs, tr, shape)[mask]

    pa, pa_share = protected_share(tr, shape)
    out["pa_share"] = pa_share[mask]

    lossyear, cover, h_tr, h_crs = ma.hansen_mosaic()
    lost = (lossyear >= 11) & (lossyear <= 24)
    for thr in (30, 75):
        forest = cover >= thr
        out[f"forest{thr}_share"] = grid(forest, h_tr, h_crs)
        out[f"loss{thr}_share"] = grid(lost & forest, h_tr, h_crs)
    f30 = cover >= 30
    out["loss30_early_share"] = grid(f30 & (lossyear >= 11) & (lossyear <= 15), h_tr, h_crs)
    out["loss30_late_share"] = grid(f30 & (lossyear >= 16) & (lossyear <= 24), h_tr, h_crs)

    annual = hansen_annual(lossyear, cover, h_tr, h_crs, ken, pa)
    annual.to_csv(DER / "hansen_annual.csv", index=False)
    print(annual.pivot_table(index="year", columns=["canopy", "where"], values="km2").round(0))

    cci = {}
    for y in (2010, 2020):
        with rasterio.open(RAW / f"esacci_lc_{y}.tif") as src:
            cci[y], c_tr, c_crs = src.read(1), src.transform, src.crs
    for y, a in cci.items():
        out[f"cci_tree{y}"] = grid(np.isin(a, CCI_TREE), c_tr, c_crs)
        out[f"cci_crop{y}"] = grid(np.isin(a, CCI_CROP), c_tr, c_crs)
        out[f"cci_urban{y}"] = grid(np.isin(a, CCI_URBAN), c_tr, c_crs)
    out["cci_tree_to_crop"] = grid(np.isin(cci[2010], CCI_TREE) & np.isin(cci[2020], CCI_CROP), c_tr, c_crs)

    # ghsl is m2 built per 1 km2 cell
    for y in (2010, 2020):
        with rasterio.open(RAW / f"ghsl_built_{y}.tif") as src:
            built, b_tr = read_clipped(src, ken)
            out[f"built{y}_share"] = grid(built / 1e6, b_tr, src.crs)

    out.to_parquet(DER / "grid_outcomes.parquet")
    print(out.describe().T.round(4).to_string())


if __name__ == "__main__":
    main()
