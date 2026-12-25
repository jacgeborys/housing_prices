"""
Three slides on Warsaw and the 20 km around it, in the report's style (../style.py, 4:5 portrait, 300 dpi).
Sales 2023-25 (the years the counties cover best), prices as paid, plain description.

    output/flats.gpkg, houses.gpkg (build.py) + data/basemap.gpkg (fetch_basemap.py)
 -> output/report/01_flat_price.png, 02_house_or_flat.png, 03_new_flats.png, warsaw_agglomeration.pdf
"""
import textwrap

import numpy as np
import pandas as pd

from common import DATA, OUT, city_2178

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from PIL import Image

import style
from summary_charts import page

style.apply()
YEARS = (2023, 2025)
REPORT = f"{OUT}/report"
MAP_BOX = [0.02, 0.31, 0.96, 0.537]
SRC = "Source: GUGiK price register (RCN), OSM."
TOWNS = {"Piaseczno": "gmina Piaseczno", "Pruszków": "Pruszków", "Grodzisk Maz.": "gmina Grodzisk Mazowiecki", "Błonie": "gmina Błonie",
         "Ożarów": "gmina Ożarów Mazowiecki", "Łomianki": "gmina Łomianki", "Legionowo": "Legionowo",
         "Nowy Dwór": "Nowy Dwór Mazowiecki", "Wołomin": "gmina Wołomin", "Otwock": "Otwock",
         "Góra Kalwaria": "gmina Góra Kalwaria", "Mińsk Maz.": "Mińsk Mazowiecki", "Tarczyn": "gmina Tarczyn",
         "Serock": "gmina Serock"}


class Base:
    def __init__(self):
        self.city = gpd.GeoSeries([city_2178()], crs=2178).to_crs(2180).iloc[0]
        self.area = self.city.buffer(20000)
        layer = lambda n: gpd.read_file(f"{DATA}/basemap.gpkg", layer=n)
        self.gminy = layer("gminy")
        self.rivers = layer("rivers").clip(self.area)
        self.roads = layer("roads").clip(self.area)

    def draw(self, fig, box=MAP_BOX):
        ax = fig.add_axes(box)
        gpd.GeoSeries([self.area]).plot(ax=ax, color=style.SURFACE, lw=0, zorder=0)
        self.gminy.clip(self.area).boundary.plot(ax=ax, color="#d6d4cc", lw=0.35, zorder=1)
        self.roads.plot(ax=ax, color="#c9c7be", lw=0.45, zorder=1.5)
        big = self.rivers[self.rivers["name"].isin(["Wisła", "Narew", "Bug"])]
        big.plot(ax=ax, color="#b7cce4", lw=2.2, zorder=2)
        gpd.GeoSeries([self.area]).boundary.plot(ax=ax, color=style.AXIS, lw=0.7, zorder=2)
        x0, y0, x1, y1 = self.area.bounds
        ax.set_xlim(x0 - 500, x1 + 500)
        ax.set_ylim(y0 - 500, y1 + 500)
        ax.set_aspect("equal")
        ax.set_axis_off()
        return ax

    def labels(self, ax):
        gpd.GeoSeries([self.city]).boundary.plot(ax=ax, color=style.INK, lw=1.1, zorder=6)
        reps = self.gminy.drop_duplicates("gmina").set_index("gmina").geometry.representative_point()
        for text, key in TOWNS.items():
            if key in reps.index and self.area.contains(reps[key]):
                ax.text(reps[key].x, reps[key].y, text, fontsize=7.5, ha="center", va="center", zorder=8,
                        color=style.INK, path_effects=style.halo(2.2))


def cells(g, size, value, min_n=3):
    g = g.assign(cx=(g.geometry.x // size).astype(int), cy=(g.geometry.y // size).astype(int))
    c = g.groupby(["cx", "cy"]).agg(n=(value, "size"), val=(value, "median")).reset_index()
    return c[c["n"] >= min_n]


def draw_cells(ax, c, size, cmap, norm):
    coll = PatchCollection([Rectangle((x * size, y * size), size, size) for x, y in zip(c["cx"], c["cy"])],
                           cmap=cmap, norm=norm, lw=0, zorder=4)
    coll.set_array(c["val"].to_numpy())
    ax.add_collection(coll)


def scale(fig, norm, cmap, ticks, labels, title):
    cax = fig.add_axes([0.035, 0.345, 0.20, 0.010])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cax.tick_params(labelsize=8, length=0)
    cax.set_title(title, fontsize=8.5, loc="left")


def by_distance(g, value, step, min_n=50):
    b = (g["centre_km"] // step) * step + step / 2
    s = g.groupby(b)[value].agg(["median", "size"])
    return s[(s["size"] >= min_n) & (s.index < 40)]


def lines(fig, series, title, fmt, rect=(0.09, 0.085, 0.87, 0.185)):
    ax = fig.add_axes(rect)
    for s, color, label in series:
        ax.plot(s.index, s["median"], color=color, marker="o", ms=4, label=label)
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.set_xlabel("km from the Palace of Culture", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt(v)))
    ax.set_xlim(0, 40)
    ax.tick_params(labelsize=8.5)
    style.hgrid_only(ax)
    return ax


def lead(fig, text):
    fig.text(0.03, 0.885, textwrap.fill(text, 90), fontsize=10.5, fontweight="semibold", va="top")


def save(fig, name):
    fig.savefig(f"{REPORT}/{name}", dpi=300)
    plt.close(fig)
    print("saved", name)


mil = lambda v: f"{v / 1e6:.2f} M".replace("0 M", " M").replace(".0 M", " M")
k = lambda v: f"{v / 1000:.1f}K".replace(".0K", "K")


def flat_price(base, f):
    city, ring = f[f["in_city"]], f[~f["in_city"]]
    c, r = city["price_m2"].median(), ring["price_m2"].median()
    fig = page(f"Outside Warsaw, a m² costs {1 - r / c:.0%} less",
               f"Median price per m² of flats sold {YEARS[0]}–{YEARS[1]}, as paid",
               f"{len(city):,} flat sales in Warsaw, {len(ring):,} within 20 km of it; squares of 750 m with ≥ 3 sales. "
               f"Otwock county hardly reports to the register before 2025: blank there is a gap. {SRC}")
    lead(fig, f"The middle flat in Warsaw sold at {k(c)} PLN per m² and had {city['area'].median():.0f} m². "
              f"Around the city it was {k(r)} and {ring['area'].median():.0f} m².")
    ax = base.draw(fig)
    norm = Normalize(6000, 20000)
    draw_cells(ax, cells(f, 750, "price_m2"), 750, style.PRICE_CMAP, norm)
    base.labels(ax)
    scale(fig, norm, style.PRICE_CMAP, [6000, 10000, 15000, 20000], ["6K", "10K", "15K", "20K+"], "PLN per m²")
    lines(fig, [(by_distance(f, "price_m2", 3), style.INK, "flats")], "Price per m² falls with distance, then levels off", k)
    save(fig, "01_flat_price.png")


def house_or_flat(base, f, h):
    cf, rh, rf = f[f["in_city"]], h[~h["in_city"]], f[~f["in_city"]]
    a, b = rh["price"].median(), cf["price"].median()
    fig = page(f"A house outside costs {a / b:.1f}× a flat in Warsaw",
               f"Median price paid for a house (with its plot), {YEARS[0]}–{YEARS[1]}",
               f"{len(h):,} house sales ({len(rh):,} outside); 1.5 km squares with ≥ 3. Pruszków and Otwock counties report "
               f"almost no houses: blank there is a gap. {SRC}")
    lead(fig, f"The middle house within 20 km sold for {mil(a)} PLN, the middle flat in Warsaw for {mil(b)}, "
              f"a flat outside the city for {mil(rf['price'].median())}.")
    ax = base.draw(fig)
    norm = Normalize(500_000, 2_500_000)
    draw_cells(ax, cells(h, 1500, "price"), 1500, style.PRICE_CMAP, norm)
    base.labels(ax)
    scale(fig, norm, style.PRICE_CMAP, [5e5, 1.5e6, 2.5e6], ["0.5 M", "1.5 M", "2.5 M+"], "PLN per house")
    ax2 = lines(fig, [(by_distance(h, "price", 5, 100), "#4a1d5e", "house"), (by_distance(f, "price", 5), "#e8825f", "flat")],
                "Total price by distance: houses and flats", mil)
    ax2.set_ylim(0, None)
    ax2.legend(loc="upper right", fontsize=9, ncol=2)
    save(fig, "02_house_or_flat.png")


def new_flats(base, f):
    city, ring = f[f["in_city"]], f[~f["in_city"]]
    share = lambda s: (s["market"] == "new").mean()
    fig = page(f"Outside Warsaw, {share(ring):.0%} of flats sold are new",
               f"Share of new (developer) flats among those sold {YEARS[0]}–{YEARS[1]}; in Warsaw {share(city):.0%}",
               f"{len(f):,} flat sales. Circles: 1.5 km squares with ≥ 10 sales, sized by the number sold. "
               f"Otwock county hardly reports before 2025. {SRC}")
    by = ring.groupby("gmina")["market"].agg(n="size", new=lambda s: int((s == "new").sum()))
    top = by.sort_values("new", ascending=False).head(10).iloc[::-1]
    names = [n.replace("gmina ", "") for n in top.index]
    lead(fig, f"{names[-1]}, {names[-2]} and {names[-3]} sold the most new flats: "
              f"{int(top['new'].iloc[-3:].sum()):,} between them.")
    ax = base.draw(fig)
    g = f.assign(new=(f["market"] == "new").astype(float))
    g = g.assign(cx=(g.geometry.x // 1500), cy=(g.geometry.y // 1500))
    c = g.groupby(["cx", "cy"]).agg(n=("new", "size"), val=("new", "mean")).reset_index()
    c = c[c["n"] >= 10].sort_values("n", ascending=False)
    cmap = LinearSegmentedColormap.from_list("new", [style.ORANGE, "#e9e6dc", style.BLUE])
    norm = Normalize(0, 1)
    ax.scatter((c["cx"] + 0.5) * 1500, (c["cy"] + 0.5) * 1500, s=np.clip(c["n"] / 8, 5, 75), c=c["val"], cmap=cmap,
               norm=norm, lw=0, zorder=4)
    base.labels(ax)
    scale(fig, norm, cmap, [0, 0.5, 1], ["all resale", "half", "all new"], "")
    a = fig.add_axes([0.19, 0.065, 0.76, 0.22])
    y = np.arange(len(top))
    a.barh(y, top["new"], color=style.BLUE, height=0.72, label="new")
    a.barh(y, top["n"] - top["new"], left=top["new"], color=style.ORANGE, height=0.72, label="resale")
    a.set_yticks(y)
    a.set_yticklabels(names, fontsize=8.5)
    a.set_title("Flats sold outside the city: the ten places with the most new ones", fontsize=10.5, loc="left")
    a.tick_params(labelsize=8.5)
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style.vgrid_only(a)
    a.legend(loc="lower right", fontsize=9)
    save(fig, "03_new_flats.png")


def main():
    import os
    os.makedirs(REPORT, exist_ok=True)
    base = Base()
    f, h = [gpd.read_file(f"{OUT}/{n}.gpkg") for n in ("flats", "houses")]
    f, h = [g[g["year"].between(*YEARS) & (g.geometry.distance(base.city) <= 20000)] for g in (f, h)]
    flat_price(base, f)
    house_or_flat(base, f, h)
    new_flats(base, f)
    pages = [Image.open(f"{REPORT}/{n}").convert("RGB") for n in
             ("01_flat_price.png", "02_house_or_flat.png", "03_new_flats.png")]
    pages[0].save(f"{REPORT}/warsaw_agglomeration.pdf", save_all=True, append_images=pages[1:], resolution=300)
    w, hgt = 800, 1000
    sheet = Image.new("RGB", (w * 3 + 20, hgt), "#888888")
    for i, p in enumerate(pages):
        sheet.paste(p.resize((w, hgt), Image.LANCZOS), (i * (w + 10), 0))
    sheet.save(f"{OUT}/contact.png")


if __name__ == "__main__":
    main()
