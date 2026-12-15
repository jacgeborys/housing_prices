"""
Roads for the Gdańsk point map (2026-12-15). The shared basemap file D:/QGIS/osm_basemap/gdansk/roads.gpkg stops at
x = 467.4 km and misses the west of the city (Osowa, Kokoszki, Matarnia), so the roads are fetched here for the whole
city box (+1 km) and kept in data/roads.gpkg; the other project's file is not touched.

    python fetch_roads.py --count     only count the ways (Overpass `out count;`)
    python fetch_roads.py             fetch the two missing strips -> data/roads.gpkg (osm_id, highway, name, bridge, tunnel; EPSG:2180)
"""
import sys
import time

import geopandas as gpd
import requests
from pyproj import Transformer
from shapely.geometry import LineString

URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "osm-roads-fetch/1.0"}
CLASSES = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street"


def tiles():
    """Only what the basemap file lacks: the west strip (x < 469 km) and the north (y > 729.5 km); one big request
    returned 502 on 2026-12-15, small ones go through. EPSG:2180 boxes -> lat/lon (S, W, N, E)."""
    d = gpd.read_file("data/districts.gpkg").to_crs(2180)
    x0, y0, x1, y1 = d.total_bounds
    t = Transformer.from_crs(2180, 4326, always_xy=True)
    out = []
    for bx in [(x0 - 1000, y0 - 1000, 469000, y1 + 1000), (469000, 729500, x1 + 1000, y1 + 1000)]:
        (w, s), (e, n) = t.transform(bx[0], bx[1]), t.transform(bx[2], bx[3])
        out.append((s, w, n, e))
    return out


def query(body, box, tries=3):
    q = f'[out:json][timeout:180];way["highway"~"^({CLASSES})(_link)?$"]({box[0]:.5f},{box[1]:.5f},{box[2]:.5f},{box[3]:.5f});{body}'
    for k in range(tries):
        t0 = time.time()
        try:
            r = requests.post(URL, data={"data": q}, headers=HEADERS, timeout=240)
            r.raise_for_status()
            return r.json(), time.time() - t0
        except requests.HTTPError as ex:
            print("  ", ex, "- waiting 90 s" if k < tries - 1 else "- giving up")
            if k == tries - 1:
                raise
            time.sleep(90)


def main():
    parts = []
    for i, box in enumerate(tiles()):
        print(f"tile {i}: S,W,N,E", [round(v, 4) for v in box])
        if "--count" in sys.argv:
            j, dt = query("out count;", box)
            print("  ", j["elements"][0]["tags"], f"{dt:.1f}s")
            continue
        j, dt = query("out geom tags;", box)
        rows = [(e["id"], e["tags"].get("highway"), e["tags"].get("name"), e["tags"].get("bridge"), e["tags"].get("tunnel"),
                 LineString([(p["lon"], p["lat"]) for p in e["geometry"]])) for e in j["elements"] if len(e.get("geometry", [])) > 1]
        parts.append(gpd.GeoDataFrame(rows, columns=["osm_id", "highway", "name", "bridge", "tunnel", "geometry"], crs=4326))
        print(f"   {len(rows):,} ways in {dt:.0f}s")
        time.sleep(15)
    if parts:
        g = gpd.GeoDataFrame(__import__("pandas").concat(parts, ignore_index=True), crs=4326).drop_duplicates("osm_id").to_crs(2180)
        g.to_file("data/roads.gpkg", driver="GPKG")
        print(f"{len(g):,} ways -> data/roads.gpkg, bounds", [round(v) for v in g.total_bounds])


if __name__ == "__main__":
    main()
