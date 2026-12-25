"""
Gmina boundaries, rivers and main roads for the ring maps, from Overpass (three small queries).

 -> aglomeracja_warszawska/data/basemap.gpkg   layers gminy, rivers, roads   (EPSG:2180)
"""
import time

import requests
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from common import DATA, city_2178

import geopandas as gpd

URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "osm-basemap-fetch/1.0"}


def query(q):
    for k in range(4):
        r = requests.post(URL, data={"data": "[out:json][timeout:180];" + q}, headers=HEADERS, timeout=240)
        if r.ok:
            time.sleep(5)
            return r.json()["elements"]
        print(f"  {r.status_code}, waiting {60 * (k + 1)} s", flush=True)
        time.sleep(60 * (k + 1))
    r.raise_for_status()


def line(pts):
    return LineString([(p["lon"], p["lat"]) for p in pts])


def lines(elements):
    rows = [(e.get("tags", {}).get("name"), line(e["geometry"])) for e in elements if len(e.get("geometry", [])) > 1]
    return gpd.GeoDataFrame(rows, columns=["name", "geometry"], crs=4326).to_crs(2180)


def main():
    ring = gpd.GeoSeries([city_2178().buffer(21000)], crs=2178).to_crs(4326)
    w, s, e, n = ring.total_bounds
    bb = f"({s:.4f},{w:.4f},{n:.4f},{e:.4f})"
    rows = []
    for el in query(f'rel["boundary"="administrative"]["admin_level"="7"]{bb};out geom;'):
        outer = [line(m["geometry"]) for m in el["members"] if m["type"] == "way" and m.get("role") != "inner" and m.get("geometry")]
        inner = [line(m["geometry"]) for m in el["members"] if m["type"] == "way" and m.get("role") == "inner" and m.get("geometry")]
        geom = unary_union(list(polygonize(unary_union(outer))))
        if inner:
            geom = geom.difference(unary_union(list(polygonize(unary_union(inner)))))
        if not geom.is_empty:
            rows.append((el["tags"].get("name"), el["tags"].get("teryt:terc"), geom))
    g = gpd.GeoDataFrame(rows, columns=["gmina", "terc", "geometry"], crs=4326).to_crs(2180)
    g.to_file(f"{DATA}/basemap.gpkg", layer="gminy", driver="GPKG")
    print(f"gminy: {len(g)}", flush=True)
    for layer, q in (("rivers", f'way["waterway"="river"]{bb};out geom;'),
                     ("roads", f'way["highway"~"^(motorway|trunk|primary)$"]{bb};out geom;')):
        x = lines(query(q))
        x.to_file(f"{DATA}/basemap.gpkg", layer=layer, driver="GPKG")
        print(f"{layer}: {len(x):,}", flush=True)


if __name__ == "__main__":
    main()
