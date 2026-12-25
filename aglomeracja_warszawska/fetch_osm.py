"""
Context layers for the dark maps, cut from the local Geofabrik file (D:/QGIS/osm_basemap/pbf/poland-latest.osm.pbf, read
only; nothing is downloaded). The cutting function is TransitFrequency's make_osm_extract.extract (imported, not edited).

 -> data/ring.osm.pbf        everything within 20 km of the city limits
 -> data/osm_context.gpkg    layers buildings (footprints, class multi/single/other), roads (motorway..living street), water, EPSG:2180
"""
import os
import sys
import time

from common import DATA, city_2178

import geopandas as gpd
import osmium
import shapely

PBF = "D:/QGIS/osm_basemap/pbf/poland-latest.osm.pbf"
EXTRACT = f"{DATA}/ring.osm.pbf"
ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living"}
USE = {"apartments": "multi", "house": "single", "detached": "single", "semidetached_house": "single", "terrace": "single"}


def cut():
    sys.path.insert(0, "D:/QGIS/TransitFrequency/script")
    from make_osm_extract import extract
    w, s, e, n = gpd.GeoSeries([city_2178().buffer(20500)], crs=2178).to_crs(4326).total_bounds
    extract(PBF, {"west": w, "south": s, "east": e, "north": n}, __import__("pathlib").Path(EXTRACT))


def layers():
    t0 = time.time()
    wkb = osmium.geom.WKBFactory()
    buildings, roads, water = [], [], []
    for o in osmium.FileProcessor(EXTRACT).with_areas():
        if o.is_way():
            hw = o.tags.get("highway")
            if "building" in o.tags and o.is_closed():
                pts = [(nd.lon, nd.lat) for nd in o.nodes if nd.location.valid()]
                if len(pts) > 3:
                    buildings.append((USE.get(o.tags.get("building"), "other"), shapely.Polygon(pts)))
            elif hw and hw.split("_")[0] in ROADS:
                pts = [(nd.lon, nd.lat) for nd in o.nodes if nd.location.valid()]
                if len(pts) > 1:
                    roads.append((hw.split("_")[0], shapely.LineString(pts)))
        elif o.is_area() and o.tags.get("natural") == "water":
            try:
                water.append((o.tags.get("water"), shapely.from_wkb(wkb.create_multipolygon(o))))
            except RuntimeError:
                pass                                    # broken relation
    out = f"{DATA}/osm_context.gpkg"
    for name, rows, col in (("buildings", buildings, "use"), ("roads", roads, "highway"), ("water", water, "water")):
        gpd.GeoDataFrame({col: [r[0] for r in rows]}, geometry=[r[1] for r in rows], crs=4326).to_crs(2180) \
            .to_file(out, layer=name, driver="GPKG")
    print(f"{len(buildings):,} buildings, {len(roads):,} roads, {len(water):,} water areas in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    if not os.path.exists(EXTRACT) or "--refresh" in sys.argv:
        cut()
    layers()
