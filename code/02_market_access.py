# 5 km grid over kenya, road network travel times, and market access by scenario
#
# scenarios, each a speed raster on the grid
#   net2024           osm geometry and surface tags on jan 1 2025, unknown surface takes the class default
#   net2010tag        net2024 with every osm unpaved to paved change dated 2010 to 2024 reverted
#   net2010early      same, but only changes dated 2010 to 2020 reverted
#   net2010osm        naive panel, only ways present in osm on jan 1 2010 with their 2010 tags
#   netIV             net2010tag plus paved trunk along straight lines between corridor hubs (faber 2014)
#   *_gap15           smaller paving gain, unpaved speed is 2/3 of paved instead of 1/2
#
# market access: MA_i = sum_{j != i} pop_j * (1 + hours_ij) ** -theta, pop from worldpop 2010

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import MergeAlg, Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parents[1]
RAW, DER = ROOT / "data/raw", ROOT / "data/derived"
CRS = "ESRI:102022"  # africa albers equal area
RES = 5000.0
CELL_HA = RES * RES / 1e4
THETAS = (1.0, 3.8, 8.0)
UPGRADE_START = pd.Timestamp("2010-01-01", tz="UTC")
EARLY_END = pd.Timestamp("2021-01-01", tz="UTC")
LOSS_YEARS = (11, 24)  # hansen lossyear codes for 2011 to 2024
FOREST_MIN_CANOPY = 30

PAVED = {"paved", "asphalt", "concrete", "concrete:plates", "paving_stones", "sett", "chipseal"}
UNPAVED = {"unpaved", "gravel", "dirt", "ground", "earth", "compacted", "fine_gravel", "sand", "mud"}
SPEED = {"motorway": (100, 50), "trunk": (80, 40), "primary": (70, 35), "secondary": (60, 30), "tertiary": (50, 25)}
CLASS_DEFAULT_PAVED = {"motorway", "trunk", "primary"}
OFFROAD = 6.0  # km/h

# planned corridors (northern corridor, lapsset, great north road), lon/lat
HUBS = {"Mombasa": (39.67, -4.04), "Nairobi": (36.82, -1.29), "Nakuru": (36.07, -0.30), "Eldoret": (35.27, 0.51),
        "Malaba": (34.28, 0.64), "Kisumu": (34.76, -0.09), "Namanga": (36.79, -2.55), "Isiolo": (37.58, 0.35),
        "Moyale": (39.06, 3.52), "Garissa": (39.65, -0.45), "Lamu": (40.90, -2.27), "Lodwar": (35.60, 3.12),
        "Lokichogio": (34.35, 4.20)}
CORRIDORS = [("Mombasa", "Nairobi"), ("Nairobi", "Nakuru"), ("Nakuru", "Eldoret"), ("Eldoret", "Malaba"),
             ("Nakuru", "Kisumu"), ("Nairobi", "Namanga"), ("Nairobi", "Isiolo"), ("Isiolo", "Moyale"),
             ("Lamu", "Garissa"), ("Garissa", "Isiolo"), ("Eldoret", "Lodwar"), ("Lodwar", "Lokichogio")]

# scenario name to speed column in roads.gpkg
SCENARIOS = {"net2024": "spd2024", "net2010tag": "spd2010tag", "net2010osm": "spd2010osm",
             "net2010early": "spd2010early", "net2024_gap15": "spd2024_gap15", "net2010tag_gap15": "spd2010tag_gap15"}
HANSEN_LAYOUT = [["10N_030E", "10N_040E"], ["00N_030E", "00N_040E"]]


def base_class(highway):
    return highway.replace("_link", "")


def surface_status(surface):
    if surface in PAVED:
        return "paved"
    if surface in UNPAVED:
        return "unpaved"
    return "unknown"


def upgrade_date(versions):
    # first paved version after the last unpaved one
    status = versions["status"].to_numpy()
    unpaved = np.where(status == "unpaved")[0]
    if len(unpaved) == 0 or status[-1] != "paved":
        return pd.NaT
    later = np.where((status == "paved") & (np.arange(len(status)) > unpaved[-1]))[0]
    return versions["from"].iloc[later[0]]


def load_roads():
    cur = gpd.read_file(RAW / "osm_roads_2025.geojson")
    cur = cur.sort_values("@validFrom").drop_duplicates("@osmId", keep="last")
    cur["cls"] = cur["highway"].map(base_class)
    cur["status"] = cur.get("surface", pd.Series(index=cur.index, dtype=object)).map(surface_status)

    hist = json.loads((RAW / "osm_roads_history.geojson").read_text())["features"]
    h = pd.DataFrame([{"osm": f["properties"]["@osmId"], "from": f["properties"]["@validFrom"],
                       "surface": f["properties"].get("surface"), "highway": f["properties"].get("highway")}
                      for f in hist])
    h["from"] = pd.to_datetime(h["from"], utc=True)
    h["status"] = h["surface"].map(surface_status)
    h = h.sort_values(["osm", "from"])

    upgrades = h.groupby("osm").apply(upgrade_date, include_groups=False).rename("upgrade_date")
    first_seen = h.groupby("osm")["from"].min().rename("first_seen")
    baseline = h[h["from"] <= UPGRADE_START].groupby("osm").last()

    cur = cur.merge(upgrades, left_on="@osmId", right_index=True, how="left")
    cur = cur.merge(first_seen, left_on="@osmId", right_index=True, how="left")
    cur["status2010"] = cur["@osmId"].map(baseline["status"])
    cur["cls2010"] = cur["@osmId"].map(baseline["highway"]).map(lambda x: base_class(x) if isinstance(x, str) else None)
    cur["upgraded"] = cur["upgrade_date"].notna() & (cur["upgrade_date"] >= UPGRADE_START)
    return cur.to_crs(CRS)


def speed(cls, status, gap=2.0):
    # gap is paved speed over unpaved speed
    if cls not in SPEED:
        return np.nan
    paved = status == "paved" or (status == "unknown" and cls in CLASS_DEFAULT_PAVED)
    return SPEED[cls][0] if paved else SPEED[cls][0] / gap


def add_speeds(roads):
    reverted = np.where(roads["upgraded"], "unpaved", roads["status"])
    early = roads["upgraded"] & (roads["upgrade_date"] < EARLY_END)
    reverted_early = np.where(early, "unpaved", roads["status"])
    present = roads["first_seen"] <= UPGRADE_START

    roads["spd2024"] = [speed(c, s) for c, s in zip(roads["cls"], roads["status"])]
    roads["spd2010tag"] = [speed(c, s) for c, s in zip(roads["cls"], reverted)]
    roads["spd2010early"] = [speed(c, s) for c, s in zip(roads["cls"], reverted_early)]
    roads["spd2010osm"] = [speed(c, s) if p and isinstance(c, str) else np.nan
                           for c, s, p in zip(roads["cls2010"], roads["status2010"].fillna("unknown"), present)]
    roads["spd2024_gap15"] = [speed(c, s, 1.5) for c, s in zip(roads["cls"], roads["status"])]
    roads["spd2010tag_gap15"] = [speed(c, s, 1.5) for c, s in zip(roads["cls"], reverted)]
    return roads


def make_grid():
    ken = gpd.read_file(DER / "kenya_simple.geojson").to_crs(CRS)
    x0, y0, x1, y1 = ken.total_bounds
    x0, y1 = np.floor(x0 / RES) * RES - RES, np.ceil(y1 / RES) * RES + RES
    w, h = int(np.ceil((x1 - x0) / RES)) + 2, int(np.ceil((y1 - y0) / RES)) + 2
    tr = from_origin(x0, y1, RES, RES)
    mask = rasterize([(g, 1) for g in ken.geometry], out_shape=(h, w), transform=tr, fill=0, dtype="uint8") == 1
    return tr, (h, w), mask, ken


def speed_raster(roads, col, tr, shape):
    r = roads[roads[col].notna()].sort_values(col)  # fastest drawn last
    return rasterize(zip(r.geometry, r[col]), out_shape=shape, transform=tr, fill=OFFROAD,
                     all_touched=True, dtype="float32", merge_alg=MergeAlg.replace)


def corridor_lines():
    lines = [LineString([HUBS[a], HUBS[b]]) for a, b in CORRIDORS]
    return gpd.GeoSeries(lines, crs=4326).to_crs(CRS)


def travel_graph(spd, mask):
    # 8 neighbour graph, edge time is distance over the mean of the two cell speeds
    h, w = spd.shape
    idx = -np.ones(spd.shape, dtype=np.int64)
    idx[mask] = np.arange(mask.sum())
    rows, cols, wts = [], [], []
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        src = np.s_[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        dst = np.s_[max(0, dy):h - max(0, -dy) or None, max(0, dx):w - max(0, -dx) or None]
        a, b = idx[src], idx[dst]
        ok = (a >= 0) & (b >= 0)
        dist = RES / 1000 * np.hypot(dx, dy)
        t = dist * 0.5 * (1 / spd[src][ok] + 1 / spd[dst][ok])
        rows += [a[ok], b[ok]]
        cols += [b[ok], a[ok]]
        wts += [t, t]
    n = mask.sum()
    return coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()


def market_access(graph, pop, chunk=800):
    ma = {th: np.zeros(len(pop)) for th in THETAS}
    sources = np.where(pop > 0)[0]
    for k in range(0, len(sources), chunk):
        s = sources[k:k + chunk]
        hours = dijkstra(graph, directed=False, indices=s)
        hours[np.arange(len(s)), s] = np.inf  # drop own cell
        for th in THETAS:
            ma[th] += (pop[s][:, None] * (1 + hours) ** (-th)).sum(0)
    return ma


def to_grid(path, tr, shape, resampling):
    out = np.zeros(shape, dtype="float64")
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        if src.nodata is not None:
            arr[arr == src.nodata] = 0
        reproject(arr, out, src_transform=src.transform, src_crs=src.crs, dst_transform=tr, dst_crs=CRS,
                  resampling=resampling, src_nodata=None, dst_nodata=np.nan)
    return out


def array_to_grid(arr, src_tr, src_crs, tr, shape, resampling=Resampling.average):
    out = np.full(shape, np.nan)
    reproject(arr.astype("float32"), out, src_transform=src_tr, src_crs=src_crs, dst_transform=tr, dst_crs=CRS,
              resampling=resampling, src_nodata=None, dst_nodata=np.nan)
    return out


def hansen_mosaic(decimate=10):
    # four 30 m tiles, sampled every `decimate` pixels and stitched so edge cells average correctly
    mosaic = {}
    for layer in ("lossyear", "treecover2000"):
        rows = []
        for row in HANSEN_LAYOUT:
            parts = []
            for tile in row:
                with rasterio.open(RAW / f"hansen_{layer}_{tile}.tif") as src:
                    oh, ow = src.height // decimate, src.width // decimate
                    parts.append(src.read(1, out_shape=(oh, ow), resampling=Resampling.nearest))
                    if tile == HANSEN_LAYOUT[0][0]:
                        src_tr = src.transform * src.transform.scale(src.width / ow, src.height / oh)
                        src_crs = src.crs
            rows.append(np.hstack(parts))
        mosaic[layer] = np.vstack(rows)
    return mosaic["lossyear"], mosaic["treecover2000"], src_tr, src_crs


def hansen_to_grid(tr, shape):
    # cell shares: forest in 2000, any loss, forest loss
    lossyear, cover, src_tr, src_crs = hansen_mosaic()
    lost = (lossyear >= LOSS_YEARS[0]) & (lossyear <= LOSS_YEARS[1])
    forest = cover >= FOREST_MIN_CANOPY
    return [array_to_grid(a, src_tr, src_crs, tr, shape) for a in (forest, lost, lost & forest)]


def main():
    roads = add_speeds(load_roads())
    tr, shape, mask, _ = make_grid()
    print("grid", shape, "cells in kenya", mask.sum())

    keep = ["@osmId", "highway", "surface", "ref", "name", "cls", "status", "status2010", "cls2010", "first_seen",
            "upgrade_date", "upgraded", *SCENARIOS.values(), "geometry"]
    roads[[c for c in keep if c in roads.columns]].to_file(DER / "roads.gpkg", driver="GPKG")

    speeds = {name: speed_raster(roads, col, tr, shape) for name, col in SCENARIOS.items()}
    corr = corridor_lines()
    near = rasterize([(g.buffer(10_000), 1) for g in corr], out_shape=shape, transform=tr, fill=0,
                     dtype="uint8") == 1

    # hypothetical network: every cell on a straight hub to hub line becomes paved trunk
    on_line = rasterize([(g, 1) for g in corr], out_shape=shape, transform=tr, fill=0, all_touched=True,
                        dtype="uint8") == 1
    speeds["netIV"] = speeds["net2010tag"].copy()
    speeds["netIV"][on_line] = np.maximum(speeds["netIV"][on_line], SPEED["trunk"][0])

    pop10 = to_grid(RAW / "ken_ppp_2010_1km.tif", tr, shape, Resampling.sum)
    pop20 = to_grid(RAW / "ken_ppp_2020_1km.tif", tr, shape, Resampling.sum)
    ntl = {y: to_grid(RAW / f"ntl_{y}.tif", tr, shape, Resampling.average) for y in (2010, 2014, 2024)}
    forest, loss, loss_forest = hansen_to_grid(tr, shape)

    pop = np.nan_to_num(pop10[mask])
    rows, cols = np.where(mask)
    xs, ys = rasterio.transform.xy(tr, rows, cols)
    df = pd.DataFrame({"row": rows, "col": cols, "x": xs, "y": ys, "pop2010": pop,
                       "pop2020": np.nan_to_num(pop20[mask]), **{f"ntl{y}": v[mask] for y, v in ntl.items()},
                       "forest2000_share": forest[mask], "loss_share": loss[mask],
                       "loss_forest_share": loss_forest[mask], "near_corridor": near[mask]})
    df["loss_ha"] = df["loss_share"] * CELL_HA
    df["loss_pct_of_forest"] = np.where(df["forest2000_share"] > 0,
                                        100 * df["loss_forest_share"] / df["forest2000_share"], np.nan)

    for name, spd in speeds.items():
        df[f"spd_{name}"] = spd[mask]
        for th, v in market_access(travel_graph(spd, mask), pop).items():
            df[f"ma_{name}_t{th:g}"] = v
        print(name, "done")

    hubs = gpd.GeoSeries(gpd.points_from_xy(*zip(*HUBS.values())), crs=4326).to_crs(CRS)
    pts = gpd.GeoSeries(gpd.points_from_xy(df["x"], df["y"]), crs=CRS)
    df["dist_hub_km"] = np.min(np.stack([pts.distance(h) for h in hubs]), axis=0) / 1000
    df["dist_corr_km"] = np.min(np.stack([pts.distance(c) for c in corr]), axis=0) / 1000
    df.to_parquet(DER / "grid_ma.parquet")
    np.save(DER / "grid_meta.npy", {"transform": tuple(tr), "shape": shape})
    print(df.describe().T.to_string())


if __name__ == "__main__":
    main()
