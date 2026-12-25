"""
RCN for the ring around Warsaw: flats (lokale) and buildings (budynki, houses come from these) within RING_KM of the
city limits, outside the city. The ring is covered by 6 km squares, each cut further by fetch_rcn.split_cells (one
request per cell, no STARTINDEX paging), records de-duplicated by gid and clipped to the ring.

    python aglomeracja_warszawska/fetch_rcn_ring.py [lokale|budynki]     (default: both)
 -> aglomeracja_warszawska/data/rcn_lokale.gpkg, rcn_budynki.gpkg   (EPSG:2180, columns as served)
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.dont_write_bytecode = True
from common import DATA, city_2178, f  # noqa: E402

import geopandas as gpd  # noqa: E402
from shapely.geometry import box  # noqa: E402

RING_KM = 20
SQUARE = 6000


def main():
    city = city_2178()
    ring = city.buffer(RING_KM * 1000).difference(city)
    x0, y0, x1, y1 = ring.bounds
    squares = [(x, y, x + SQUARE, y + SQUARE)
               for x in range(int(x0), int(x1), SQUARE) for y in range(int(y0), int(y1), SQUARE)
               if box(x, y, x + SQUARE, y + SQUARE).intersects(ring)]
    ring_2180 = gpd.GeoSeries([ring], crs=2178).to_crs(2180).iloc[0]
    fmt = lambda c: f"{c[1]:.0f},{c[0]:.0f},{c[3]:.0f},{c[2]:.0f},urn:ogc:def:crs:EPSG::2178"
    for layer in sys.argv[1:] or ["lokale", "budynki"]:
        t0 = time.time()
        with ThreadPoolExecutor(4) as ex:
            leaves = [leaf for part in ex.map(lambda s: f.split_cells(layer, fmt(s), 4500, 2), squares) for leaf in part]
        jobs = [(cell, off) for cell, h in leaves for off in range(0, h, f.PAGE_SIZE)]
        print(f"{layer}: {len(squares)} squares, {len(jobs)} requests, {sum(h for _, h in leaves):,} features", flush=True)
        records, failed = {}, []
        with ThreadPoolExecutor(f.MAX_WORKERS) as ex:
            futures = {ex.submit(f.fetch_page, layer, *j): j for j in jobs}
            for i, fut in enumerate(as_completed(futures), 1):
                raw = fut.result()[1]
                if raw is None:
                    failed.append(futures[fut])
                    continue
                for r in f.PARSERS[layer](raw):
                    records[r["gid"]] = r
                if i % 25 == 0:
                    print(f"  {i}/{len(jobs)} requests, {len(records):,} unique, {time.time() - t0:.0f}s", flush=True)
        for j in failed:
            raw = f.fetch_page(layer, *j)[1]
            if raw is None:
                raise SystemExit(f"request failed twice: {j}; nothing saved for {layer}")
            for r in f.PARSERS[layer](raw):
                records[r["gid"]] = r
        g = gpd.GeoDataFrame(list(records.values()), crs=2180)
        g = g[g.geometry.representative_point().within(ring_2180)]
        g.to_file(f"{DATA}/rcn_{layer}.gpkg", layer=layer, driver="GPKG")
        print(f"{layer}: {len(g):,} records in the ring -> data/rcn_{layer}.gpkg ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
