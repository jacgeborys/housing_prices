"""
Clean flat and house sales for Warsaw + the 20 km ring, one set of rules for both sides.

    data/rcn_lokale.gpkg, rcn_budynki.gpkg (ring, fetch_rcn_ring.py)
    ../output/rcn_lokale_warszawa.gpkg, rcn_budynki_warszawa.gpkg (city, read only)
 -> output/flats.gpkg, output/houses.gpkg, output/analysis/sales_by_gmina_year.csv

Flats: rcn_clean.residential_clean, free market, empty flat price filled from the property price (then the deed price
for one-record deeds), 12-300 m2, 2,000-60,000 PLN/m2.
Houses: as ../houses.py (built-up land, share 1/1 or empty, free market, one residential building per deed), price (property price, else deed price)

0.1-20 M PLN; price per m2 only where the deed records the usable area (50-400 m2).
"""
import os

import numpy as np
import pandas as pd
import pyogrio

from common import DATA, OUT, ROOT, city_2178

import geopandas as gpd
from rcn_clean import residential_clean

CENTRE = (21.0061, 52.2319)          # Palace of Culture and Science
COMMON = ["gid", "TERYT", "TRAN_LOKALNY_ID_IIP", "TRAN_RODZAJ_TRANS", "TRAN_RODZAJ_RYNKU", "TRAN_CENA_BRUTTO",
          "DOK_OZNACZENIE", "DOK_DATA", "NIER_RODZAJ", "NIER_PRAWO", "NIER_UDZIAL", "NIER_CENA_BRUTTO"]
FLAT_COLS = COMMON + ["LOK_FUNKCJA", "LOK_POW_UZYT", "LOK_CENA_BRUTTO", "LOK_ADRES"]
HOUSE_COLS = COMMON + ["BUD_RODZAJ", "BUD_POW_UZYT", "BUD_ADRES"]


def read(layer, cols, city):
    """City records from the main project's files, ring records from data/; split by the city outline."""
    parts = []
    for path, inside, where in ((f"{ROOT}/output/rcn_{layer}_warszawa.gpkg", True, "TERYT='1465'"),
                                (f"{DATA}/rcn_{layer}.gpkg", False, None)):
        g = pyogrio.read_dataframe(path, columns=cols, where=where)
        g = g.set_crs(2180, allow_override=True)
        pts = g.geometry.representative_point()
        hit = pts.within(city)
        g = gpd.GeoDataFrame(g[cols], geometry=pts, crs=2180)[hit == inside]
        g["in_city"] = inside
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def place(g, gminy, centre):
    j = gpd.sjoin(g[["geometry"]], gminy[["gmina", "geometry"]], how="left", predicate="within")
    g["gmina"] = j[~j.index.duplicated()]["gmina"]
    g.loc[g["in_city"], "gmina"] = "Warszawa"
    g["centre_km"] = g.geometry.distance(centre) / 1000
    return g


def flats(city):
    r = read("lokale", FLAT_COLS, city)
    r.columns = [c if c in ("geometry", "in_city") else c.lower() for c in r.columns]
    for c in ["lok_cena_brutto", "nier_cena_brutto", "tran_cena_brutto", "lok_pow_uzyt"]:
        r[c] = pd.to_numeric(r[c], errors="coerce").where(lambda v: v > 0)      # "0" = empty in several counties
    single = r.groupby("tran_lokalny_id_iip")["gid"].transform("size").eq(1)
    r["lok_cena_brutto"] = (r["lok_cena_brutto"].fillna(r["nier_cena_brutto"])
                            .fillna(r["tran_cena_brutto"].where(single)))
    res = residential_clean(r)
    # no filter on nier_prawo (unlike Gdansk/Krakow): Piaseczno, Pruszkow and others record the share in the land there,
    # so it would drop almost every suburban flat
    res = res[res["tran_rodzaj_trans"] == "wolnyRynek"].copy()
    res["price"], res["area"] = res["lok_cena_brutto"], res["lok_pow_uzyt"]
    res["price_m2"] = res["price"] / res["area"]
    res["year"] = pd.to_numeric(res["dok_data"].str[:4], errors="coerce")
    res["market"] = res["tran_rodzaj_rynku"].map({"rynekPierwotny": "new", "rynekWtorny": "resale"})
    res = res[res["year"].between(2006, 2026) & res["price_m2"].between(2000, 60000) & res["area"].between(12, 300)]
    res = res.drop_duplicates(subset=["dok_oznaczenie", "lok_adres", "area", "price"])
    return res[["year", "price", "area", "price_m2", "market", "in_city", "geometry"]]


def houses(city):
    b = read("budynki", HOUSE_COLS, city)
    b = b[b["NIER_RODZAJ"] == "nieruchomoscGruntowaZabudowana"].copy()
    # one residential building per deed (several would repeat the total price on each); garages and sheds on the same
    # deed are fine. A building listed once per plot is counted once.
    b = b.assign(where=b.geometry.to_wkb()).drop_duplicates(["TRAN_LOKALNY_ID_IIP", "BUD_RODZAJ", "where"])
    n_res = (b["BUD_RODZAJ"] == "mieszkalny").groupby(b["TRAN_LOKALNY_ID_IIP"]).transform("sum")
    b = b[n_res == 1].copy()
    full = b["NIER_UDZIAL"].isin(["1/1", "/"]) | b["NIER_UDZIAL"].isna()
    b["price"] = pd.to_numeric(b["NIER_CENA_BRUTTO"], errors="coerce").where(lambda v: v > 0).fillna(pd.to_numeric(b["TRAN_CENA_BRUTTO"], errors="coerce"))
    h = b[(b["BUD_RODZAJ"] == "mieszkalny") & (b["TRAN_RODZAJ_TRANS"] == "wolnyRynek") & full
          & b["price"].between(100_000, 20_000_000)].copy()
    h["year"] = pd.to_numeric(h["DOK_DATA"].str[:4], errors="coerce")
    h["year"] = h["year"].fillna(pd.to_numeric(h["DOK_OZNACZENIE"].str.extract(r"/(\d{4})")[0], errors="coerce"))
    h = h[h["year"].between(2006, 2026)]
    h["area"] = pd.to_numeric(h["BUD_POW_UZYT"], errors="coerce").where(lambda s: s.between(50, 400))
    h["price_m2"] = h["price"] / h["area"]
    h["market"] = h["TRAN_RODZAJ_RYNKU"].map({"rynekPierwotny": "new", "rynekWtorny": "resale"})
    h = h.drop_duplicates(subset=["DOK_OZNACZENIE", "BUD_ADRES", "price", "geometry"])
    return h[["year", "price", "area", "price_m2", "market", "in_city", "geometry"]]


def main():
    os.makedirs(f"{OUT}/analysis", exist_ok=True)
    city = gpd.GeoSeries([city_2178()], crs=2178).to_crs(2180).iloc[0]
    gminy = gpd.read_file(f"{DATA}/basemap.gpkg", layer="gminy")
    centre = gpd.GeoSeries(gpd.points_from_xy([CENTRE[0]], [CENTRE[1]]), crs=4326).to_crs(2180).iloc[0]
    tables = []
    for name, fn in (("flats", flats), ("houses", houses)):
        g = place(fn(city), gminy, centre)
        g.to_file(f"{OUT}/{name}.gpkg", layer=name, driver="GPKG")
        t = g.groupby(["gmina", "year"]).size().unstack(fill_value=0)
        tables.append(t.assign(kind=name))
        r = g[g["year"].between(2023, 2025)]
        print(f"{name}: {len(g):,} sales; 2023-25 city {int(r['in_city'].sum()):,} / ring {int((~r['in_city']).sum()):,}")
        print(r.groupby("in_city")[["price", "price_m2", "area"]].median().round(0).to_string())
        print("  price per m2 known:", r.groupby("in_city")["price_m2"].apply(lambda s: round(s.notna().mean(), 2)).to_dict(),
              "| new share:", r.groupby("in_city")["market"].apply(lambda s: round((s == "new").mean(), 2)).to_dict())
    pd.concat(tables).to_csv(f"{OUT}/analysis/sales_by_gmina_year.csv", encoding="utf-8-sig")
    t = tables[0].drop(columns="kind")
    print("ring gminas, flats per year (>= 300 sales 2023-25):")
    big = t[t.reindex(columns=[2023, 2024, 2025], fill_value=0).sum(axis=1) >= 300]
    print(big.reindex(columns=range(2021, 2027), fill_value=0).to_string())


if __name__ == "__main__":
    main()
