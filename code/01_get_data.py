# download every raw input, all free and openly licensed
#   gadm 4.1 kenya boundaries
#   osm main roads: current geometry, full tag history, yearly length by surface (ohsome api)
#   worldpop 2010 and 2020 population, 1 km
#   harmonized dmsp viirs nightlights (li et al. 2020)
#   hansen global forest change v1.12
#   ghsl built surface 2010 and 2020, esa cci land cover 2010 and 2020
#   osm protected areas and forest reserves

import json
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
RAW, DER = ROOT / "data/raw", ROOT / "data/derived"
OHSOME = "https://api.ohsome.org/v1"
PLANETARY = "https://planetarycomputer.microsoft.com/api"

ROADS = "highway in (motorway,trunk,primary,secondary,tertiary,motorway_link,trunk_link,primary_link) and type:way"
PAVED = "(paved,asphalt,concrete,concrete:plates,paving_stones,sett,chipseal)"
UNPAVED = "(unpaved,gravel,dirt,ground,earth,compacted,fine_gravel,sand,mud)"
PROTECTED = "(boundary=protected_area or boundary=national_park or leisure=nature_reserve) and geometry:polygon"

HANSEN_TILES = ("10N_030E", "10N_040E", "00N_030E", "00N_040E")
NTL_FILES = {2010: 17626022, 2014: 57065276, 2024: 57065306}  # figshare ids, 2010 dmsp, later years viirs
KENYA_BBOX = (33.8, -4.8, 42.0, 5.1)


def fetch(url, dest):
    dest = Path(dest)
    if dest.exists():
        return dest
    print("downloading", url)
    with requests.get(url, stream=True, timeout=900) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return dest


def ohsome(endpoint, dest, **data):
    dest = Path(dest)
    if dest.exists():
        return json.loads(dest.read_text())
    print("ohsome", endpoint, data.get("time"))
    r = requests.post(f"{OHSOME}/{endpoint}", data=data, timeout=1800)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return r.json()


def get_boundaries():
    fetch("https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_KEN_0.json", RAW / "gadm41_KEN_0.json")
    z = fetch("https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_KEN_1.json.zip", RAW / "gadm41_KEN_1.json.zip")
    zipfile.ZipFile(z).extractall(RAW)
    ken = gpd.read_file(RAW / "gadm41_KEN_0.json").geometry.union_all().simplify(0.02)
    gpd.GeoSeries([ken], crs=4326).to_file(DER / "kenya_simple.geojson")
    return (DER / "kenya_simple.geojson").read_text()


def get_osm(bpolys):
    filters = {"all": ROADS, "paved": f"{ROADS} and surface in {PAVED}",
               "unpaved": f"{ROADS} and surface in {UNPAVED}"}
    for name, f in filters.items():
        ohsome("elements/length", RAW / f"osm_length_{name}.json", bpolys=bpolys, filter=f,
               time="2010-01-01/2025-01-01/P1Y")

    # snapshot endpoint rejects large queries, a one day full history window returns the same
    ohsome("elementsFullHistory/geometry", RAW / "osm_roads_2025.geojson", bpolys=bpolys, filter=ROADS,
           time="2024-12-31,2025-01-01", properties="tags")
    ohsome("elementsFullHistory/bbox", RAW / "osm_roads_history.geojson", bpolys=bpolys, filter=ROADS,
           time="2010-01-01,2025-01-01", properties="tags")


def get_protected_areas(bpolys):
    # slow on the ohsome api and may time out, so it runs last
    ohsome("elementsFullHistory/geometry", RAW / "osm_protected_areas.geojson", bpolys=bpolys, filter=PROTECTED,
           time="2023-12-31,2024-01-01", properties="tags")


def get_rasters():
    for y in (2010, 2020):
        fetch(f"https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/{y}/KEN/ken_ppp_{y}_1km_Aggregated.tif",
              RAW / f"ken_ppp_{y}_1km.tif")

    for y, fid in NTL_FILES.items():
        fetch(f"https://ndownloader.figshare.com/files/{fid}", RAW / f"ntl_{y}.tif")

    for tile in HANSEN_TILES:
        for layer in ("lossyear", "treecover2000"):
            fetch(f"https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/"
                  f"Hansen_GFC-2024-v1.12_{layer}_{tile}.tif", RAW / f"hansen_{layer}_{tile}.tif")

    for y in (2010, 2020):
        base = f"GHS_BUILT_S_E{y}_GLOBE_R2023A_54009_1000"
        z = fetch(f"https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_S_GLOBE_R2023A/{base}/V1-0/"
                  f"{base}_V1_0.zip", RAW / f"ghsl_built_{y}.zip")
        tif = RAW / f"ghsl_built_{y}.tif"
        if not tif.exists():
            with zipfile.ZipFile(z) as zf:
                name = next(n for n in zf.namelist() if n.endswith(".tif"))
                tif.write_bytes(zf.read(name))


def get_esa_cci(bounds=KENYA_BBOX):
    token = requests.get(f"{PLANETARY}/sas/v1/token/esa-cci-lc", timeout=60).json()["token"]
    for y in (2010, 2020):
        dest = RAW / f"esacci_lc_{y}.tif"
        if dest.exists():
            continue
        query = {"collections": ["esa-cci-lc"], "bbox": list(bounds), "datetime": f"{y}-01-01/{y}-12-31"}
        items = requests.post(f"{PLANETARY}/stac/v1/search", json=query, timeout=120).json()["features"]
        parts = []
        for it in items:
            with rasterio.open(it["assets"]["lccs_class"]["href"] + "?" + token) as src:
                win = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
                arr = src.read(1, window=win, boundless=True, fill_value=0)
                parts.append((arr, src.window_transform(win), src.profile))

        # tiles never overlap and 0 marks outside a tile, so max merges them
        arr = np.maximum.reduce([a for a, _, _ in parts])
        profile = parts[0][2] | {"height": arr.shape[0], "width": arr.shape[1], "transform": parts[0][1],
                                 "driver": "GTiff", "compress": "deflate", "count": 1}
        with rasterio.open(dest, "w", **profile) as dst:
            dst.write(arr, 1)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    DER.mkdir(parents=True, exist_ok=True)
    bpolys = get_boundaries()
    get_osm(bpolys)
    get_rasters()
    get_esa_cci()
    get_protected_areas(bpolys)


if __name__ == "__main__":
    main()
