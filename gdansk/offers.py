"""
New flats on offer in Gdańsk (developers' price lists, parse_offers.py -> data/offers_gdansk.csv) against what flats in
nearby recent buildings are worth. Run from gdansk/:  python offers.py [--lang pl]

Geocoding: an investment's street (and number where given) is matched to the addresses of flat sales in the register
(data/rcn_lokale_gdansk.gpkg, LOK_ADRES 'UL:<street>;NR_PORZ:<no>'): the number's point if it sold flats, else the median
point of the street (street-level accuracy, fine for a city map). Investments on streets with no recorded sale are left off.
Comparison: per investment the median asking price per m² vs the median typical-flat value (output/price_model.gpkg) of
buildings from 2011-20 (output/building_age.gpkg) within 1.5 km.

-> output/report/src[_pl]/r15_offers.png, output/offers_gdansk.gpkg
"""
import re
import sys
import unicodedata

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from common import LABELS, SHORT, T, districts, fmt, pct, save, set_lang, source, style, water, wrap
import price_points as pp  # noqa: E402
import price_ridgelines as pr  # noqa: E402
from summary_charts import FIG  # noqa: E402  (after common: it puts the project root on the path)

NORM = Normalize(9000, 20000)


def key(s):
    s = unicodedata.normalize("NFKD", str(s).lower()).encode("ascii", "ignore").decode()
    s = re.sub(r"\b(ul|al|ulica|aleja|pl|plac|os|osiedle)\b\.?", " ", s)
    words = re.findall(r"[a-z0-9]+", s)
    return words[-1] if words else ""


def number(s):
    m = re.match(r"^\s*(\d+[a-z]?)", str(s).lower())
    return m.group(1) if m else None


def geocode(f):
    r = gpd.read_file("data/rcn_lokale_gdansk.gpkg", columns=["LOK_ADRES"]).to_crs(2180)
    a = r["LOK_ADRES"].fillna("")
    r["street"] = a.str.extract(r"UL:([^;]+)")[0].map(key)
    r["no"] = a.str.extract(r"NR_PORZ:([^;]+)")[0].str.lower().str.strip()
    r = r[r["street"] != ""]
    xy = pd.DataFrame({"street": r["street"], "no": r["no"], "x": r.geometry.x, "y": r.geometry.y})
    by_no = xy.groupby(["street", "no"])[["x", "y"]].median()
    by_st = xy.groupby("street")[["x", "y"]].median()
    inv = f.groupby(["developer", "inv_street", "inv_no"], dropna=False).agg(
        flats=("price_m2", "size"), ask=("price_m2", "median"), area=("area", "median")).reset_index()
    pts, how = [], []
    for st, no in zip(inv["inv_street"], inv["inv_no"]):
        s, n = key(st), number(no)
        if (s, n) in by_no.index:
            pts.append(by_no.loc[(s, n)].to_numpy()); how.append("number")
        elif s in by_st.index:
            pts.append(by_st.loc[s].to_numpy()); how.append("street")
        else:
            pts.append([np.nan, np.nan]); how.append("none")
    p = np.array(pts, dtype=float)
    inv["how"] = how
    inv = gpd.GeoDataFrame(inv, geometry=gpd.points_from_xy(p[:, 0], p[:, 1]), crs=2180)
    print("geocoded:", inv["how"].value_counts().to_dict(), f"({inv.loc[inv['how'] != 'none', 'flats'].sum():,} of "
          f"{inv['flats'].sum():,} flats)")
    return inv[inv["how"] != "none"].copy()


def main(lang="en"):
    set_lang(lang)
    f = pd.read_csv("data/offers_gdansk.csv", low_memory=False)
    f = f[f["area"].between(15, 200) & f["price_m2"].between(5000, 40000)]
    f = f.drop_duplicates(["developer", "inv_street", "unit", "area", "price_m2"])
    inv = geocode(f)
    bv = gpd.read_file("output/price_model.gpkg", layer="building_value")
    recent = bv        # Gdańsk has no building-age layer: compare with every priced building nearby
    rp = recent.geometry.representative_point()
    near = []
    for g in inv.geometry:
        v = recent.loc[rp.distance(g) < 1500, "value_2025"]
        near.append(v.median() if len(v) >= 3 else np.nan)
    inv["near"] = near
    inv["gap"] = 100 * (inv["ask"] / inv["near"] - 1)
    inv.to_file("output/offers_gdansk.gpkg", layer="investments", driver="GPKG")
    ok = inv.dropna(subset=["gap"])
    w_gap = np.average(ok["gap"], weights=ok["flats"])
    t = gpd.read_file("output/price_model.gpkg", layer="transactions_adj", ignore_geometry=True)
    res25 = t.loc[(t["year"] == 2025) & (t["market"] == "secondary"), "price_m2"].median()
    new25 = t.loc[(t["year"] == 2025) & (t["market"] == "primary"), "price_m2"].median()
    d = districts()
    BG, INK, MUTED = pr.BG, pr.INK, pr.MUTED
    fig = plt.figure(figsize=FIG, facecolor=BG)
    fig.text(0.05, 0.955, T(f"New flats ask {pct(w_gap)}\nagainst typical flats nearby",
                            f"Nowe mieszkania w ofercie: {pct(w_gap)}\nwobec typowych w pobliżu"),
             color=INK, fontsize=28, fontweight="bold", va="top", linespacing=1.15)
    fig.text(0.05, 0.865, wrap(T(f"Developers ask a median {fmt(f['price_m2'].median())} PLN/m² for {fmt(len(f))} listed flats (median "
                                 f"{f['area'].median():.0f} m²); weighted by flats that is {pct(w_gap)} against nearby buildings. In 2025 "
                                 f"new flats sold for {fmt(new25)} and resales for {fmt(res25)} (deeds).", ""), 95),
             color=MUTED, fontsize=11.5, va="top", linespacing=1.4)
    ax = fig.add_axes([0.03, 0.37, 0.94, 0.42])
    ax.set_facecolor(BG)
    city = d.unary_union
    gpd.GeoSeries([city], crs=2180).plot(ax=ax, color="#1b1c27", lw=0, zorder=0)
    water(city).plot(ax=ax, color="#1a2033", lw=0, zorder=1)
    d.boundary.plot(ax=ax, color="#3a3c50", lw=0.5, zorder=2)
    x0, y0, x1, y1 = city.bounds
    ax.set_xlim(x0 - 300, x1 + 300)
    ax.set_ylim(y0 - 300, y1 + 300)
    ax.set_aspect("equal")
    ax.axis("off")
    reps = d.set_index("district").geometry.representative_point()
    for k in LABELS:
        if k in reps.index:
            ax.text(reps[k].x, reps[k].y, SHORT.get(k, k), fontsize=7.5, ha="center", va="center", zorder=20, color=INK,
                    fontweight="semibold", path_effects=[pe.withStroke(linewidth=2.2, foreground=BG)])
    o = inv.sort_values("flats", ascending=False)
    size = 8 + 9 * np.sqrt(o["flats"])
    ax.scatter(o.geometry.x, o.geometry.y, s=size * 3.5, c=o["ask"], cmap=pp.RAMP, norm=NORM, lw=0, alpha=0.12, zorder=7)
    ax.scatter(o.geometry.x, o.geometry.y, s=size, c=o["ask"], cmap=pp.RAMP, norm=NORM, lw=0, alpha=0.9, zorder=8)
    cax = fig.add_axes([0.66, 0.385, 0.28, 0.011])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=pp.RAMP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([9000, 12000, 15000, 18000, 20000])
    cb.set_ticklabels(T(["9K", "12K", "15K", "18K", "20K+"], ["9", "12", "15", "18", "20+ tys."]))
    cax.tick_params(colors=MUTED, labelsize=9, length=0)
    cax.set_title(T("asking PLN per m² (dot size = flats)", "cena ofertowa zł/m² (wielkość = liczba mieszkań)"),
                  color=MUTED, fontsize=9, loc="left")
    a = fig.add_axes([0.10, 0.10, 0.84, 0.19])
    a.set_facecolor(BG)
    bins = np.arange(-40, 61, 10)
    a.hist(ok["gap"].clip(-40, 59.9), bins=bins, weights=ok["flats"], color=style.ORANGE, edgecolor=BG, lw=1.5)
    a.axvline(0, color=MUTED, lw=1)
    a.axvline(w_gap, color=INK, lw=1.4, ls=(0, (4, 3)))
    a.text(w_gap + 1.5, a.get_ylim()[1] * 0.95, f"{T('weighted mean', 'średnia ważona')} {pct(w_gap)}", color=INK, fontsize=9, va="top")
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: pct(v)))
    a.tick_params(colors=MUTED, labelsize=9, length=0)
    a.set_ylabel(T("flats on offer", "mieszkań w ofercie"), color=MUTED, fontsize=9.5)
    a.grid(False)
    a.grid(axis="y", color=MUTED, alpha=0.18, lw=1)
    a.xaxis.grid(False)
    a.set_axisbelow(True)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title(T("Asking price per m² against typical flats in nearby buildings", ""), color=INK, fontsize=10.5, loc="left")
    fig.text(0.05, 0.022, wrap(T(f"Price lists published under the 2025 law (dane.gov.pl), {fmt(len(f))} flats in {len(inv)} located "
                                 "investments; asking, not sale prices. Nearby = median typical-flat value of priced buildings within "
                                 "1.5 km. Located by street. ", "") + source(", dane.gov.pl"), 170),
             color=MUTED, fontsize=7.5, va="bottom")
    mpl.rcParams["savefig.facecolor"] = BG
    save(fig, "r15_offers.png")


if __name__ == "__main__":
    main("pl" if "pl" in sys.argv[1:] else "en")
