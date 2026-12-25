"""
Dark posters of Warsaw and the 20 km around it, in the look of the report's opening maps (../price_ridgelines.py,
../price_points.py; same background, ramps and type). Sales 2023-25, prices as paid.

    output/flats.gpkg, houses.gpkg (build.py), data/osm_context.gpkg (fetch_osm.py), data/basemap.gpkg
 -> output/report/dark_00_ridgelines.png, dark_01_flat_price.png, dark_02_house_price.png, dark_03_new_flats.png,
    warsaw_agglomeration_dark.pdf
"""
import os
import sys

import numpy as np

from common import DATA, OUT

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
from scipy.ndimage import distance_transform_edt
from shapely import contains_xy

import price_ridgelines as pr
import style
from maps import TOWNS, YEARS, Base, mil
from price_points import RAMP

style.apply()
REPORT = f"{OUT}/report"
BG, INK, MUTED = pr.BG, pr.INK, pr.MUTED
# the look of the rent point map (../../ceny_wynajem/render.py): land a step paler than the page, buildings by use,
# black roads on top, dots with a soft halo of their own colour
LAND, WATER, ROAD = "#171824", "#1a2033", "#000000"
BLDG = {"multi": "#4b4e68", "single": "#363849", "other": "#262736"}
ROAD_LW = (({"motorway", "trunk", "primary"}, 0.55), ({"secondary", "tertiary"}, 0.3),
           ({"unclassified", "residential", "living"}, 0.1))
GLOW = ((14, 0.04), (7, 0.08), (3.2, 0.15))                  # (area multiple, alpha)
BOX = [0.02, 0.085, 0.96, 0.76]
SRC = "Source: GUGiK Rejestr Cen Nieruchomości (RCN), OSM."


class Dark(Base):
    def __init__(self):
        super().__init__()
        layer = lambda n: gpd.read_file(f"{DATA}/osm_context.gpkg", layer=n)
        b = layer("buildings")
        mid = b.geometry.representative_point()
        self.buildings = b[contains_xy(self.area, mid.x, mid.y)]
        w = layer("water")
        w = w[(w.area > 2e4) & w["water"].isin(["river", "lake", "reservoir"])]
        self.water = w.clip(self.area)
        self.streets = layer("roads").clip(self.area)

    def figure(self, title, sub, foot):
        fig = plt.figure(figsize=(8, 10), facecolor=BG)
        style.byline(fig, y=0.975, color=MUTED, fontsize=10, x=0.95)
        size = 30
        t = fig.text(0.05, 0.955, title, color=INK, fontsize=size, fontweight="bold", va="top")
        while t.get_window_extent(fig.canvas.get_renderer()).x1 > 0.95 * fig.bbox.width:
            size -= 0.5
            t.set_fontsize(size)
        fig.text(0.05, 0.905, sub, color=MUTED, fontsize=12.5, va="top", linespacing=1.4)
        fig.text(0.05, 0.022, foot, color=MUTED, fontsize=7.5, va="bottom")
        return fig

    def axes(self, fig):
        ax = fig.add_axes(BOX)
        ax.set_facecolor(BG)
        x0, y0, x1, y1 = self.area.bounds
        ax.set_xlim(x0 - 300, x1 + 300)
        ax.set_ylim(y0 - 300, y1 + 300)
        ax.set_aspect("equal")
        ax.axis("off")
        return ax

    def ground(self, fig):
        ax = self.axes(fig)
        gpd.GeoSeries([self.area]).plot(ax=ax, color=LAND, lw=0, zorder=0)
        self.water.plot(ax=ax, color=WATER, lw=0, zorder=0.5)
        for use in ("other", "single", "multi"):
            self.buildings[self.buildings["use"] == use].plot(ax=ax, color=BLDG[use], lw=0, zorder=1, rasterized=True)
        for classes, lw in ROAD_LW:
            self.streets[self.streets["highway"].isin(classes)].plot(ax=ax, color=ROAD, lw=lw, zorder=2, rasterized=True)
        ax.set_aspect("equal")
        return ax

    def names(self, ax):
        gpd.GeoSeries([self.city]).boundary.plot(ax=ax, color="#5a5c70", lw=0.8, zorder=6)
        reps = self.gminy.drop_duplicates("gmina").set_index("gmina").geometry.representative_point()
        p = self.city.representative_point()
        labels = [("Warsaw", p.x, p.y)] + [(t, reps[k].x, reps[k].y) for t, k in TOWNS.items()
                                           if k in reps.index and self.area.contains(reps[k])]
        for text, x, y in labels:
            ax.text(x, y, text, color=INK, fontsize=11 if text == "Warsaw" else 8, ha="center", va="center", zorder=10,
                    fontweight="semibold", path_effects=[pe.withStroke(linewidth=2.5, foreground=BG)])


def legend(fig, cmap, norm, ticks, labels, title):
    cax = fig.add_axes([0.66, 0.085, 0.28, 0.012])
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cax.tick_params(colors=MUTED, labelsize=9, length=0)
    cax.set_title(title, color=MUTED, fontsize=9, loc="left")


def glow(ax, x, y, s, c, cmap, norm):
    """Dots with a soft halo of their own colour."""
    s = np.broadcast_to(s, len(x))
    for mult, alpha in GLOW + ((1, 1.0),):
        ax.scatter(x, y, s=s * mult, c=c, cmap=cmap, norm=norm, lw=0, alpha=alpha, zorder=3, rasterized=True)


def places(g, value):
    """Sales gathered into 100 m squares (about a building or a plot): one dot each."""
    g = g.assign(cx=(g.geometry.x // 100), cy=(g.geometry.y // 100))
    c = g.groupby(["cx", "cy"]).agg(n=(value, "size"), val=(value, "median"), mean=(value, "mean")).reset_index()
    c["x"], c["y"] = (c["cx"] + 0.5) * 100, (c["cy"] + 0.5) * 100
    return c


def dots(ax, c, col, cmap, norm, base=0.45, grow=0.32):
    glow(ax, c["x"], c["y"], base + grow * np.sqrt(np.minimum(c["n"], 200)).to_numpy(), c[col], cmap, norm)


def save(fig, name):
    fig.savefig(f"{REPORT}/{name}", dpi=300, facecolor=BG)
    plt.close(fig)
    print("saved", name)


PRICE_TICKS = ([6000, 10000, 15000, 20000], ["6K", "10K", "15K", "20K+"])


def ridgelines(base, f):
    """The report's wave map over the whole area: every line an east-west slice, higher where flats cost more."""
    pr.BASE, pr.PER_1K, pr.SIGMA_M, pr.CELL = 6000, 420, 500, 100
    row = 750
    bv = places(f, "price_m2")
    bv = gpd.GeoDataFrame({"n": bv["n"], "value": bv["val"]}, geometry=gpd.points_from_xy(bv["x"], bv["y"]), crs=2180)
    x0, y0, x1, y1 = base.area.bounds
    nx, ny = int((x1 - x0) // pr.CELL) + 1, int((y1 - y0) // pr.CELL) + 1
    P, conf = pr.surface(bv, x0, y0, nx, ny)
    xs = x0 + (np.arange(nx) + 0.5) * pr.CELL
    ys = y0 + (np.arange(ny) + 0.5) * pr.CELL
    gx, gy = np.meshgrid(xs, ys)
    rivers = base.water[(base.water["water"] == "river") & (base.water.area > 2e5)].union_all().buffer(40)
    inside = contains_xy(base.area, gx, gy) & ~contains_xy(rivers, gx, gy)
    taper = np.clip(distance_transform_edt(inside) * pr.CELL / 1000, 0, 1)
    taper = taper * taper * (3 - 2 * taper)
    grey = np.array([0.33, 0.33, 0.42, 1.0])
    norm = Normalize(6000, 22000)
    fig = base.figure("Greater Warsaw, in price",
                      "Price per m² of flats sold 2023–2025. Each line is a slice of the city and\n"
                      "20 km around it; it rises where flats cost more.",
                      "Median price as paid per 100 m square, smoothed over ~500 m; lines fade to gray where few flats sell.\n"
                      "Otwock county hardly reports to the register before 2025. " + SRC)
    ax = base.axes(fig)
    for z, yr in enumerate(np.arange(y1 - row / 2, y0, -row)):
        iy = int((yr - y0) // pr.CELL)
        ins, p, c = inside[iy], P[iy], conf[iy]
        y = yr + np.maximum(p - pr.BASE, 0) / 1000 * pr.PER_1K * c * taper[iy]
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < 3:
                continue
            ax.fill_between(xs[a:b], yr - 1, y[a:b], color=BG, lw=0, zorder=2 * z)
            pts = np.c_[xs[a:b], y[a:b]].reshape(-1, 1, 2)
            ax.add_collection(LineCollection(
                np.concatenate([pts[:-1], pts[1:]], axis=1), zorder=2 * z + 1, capstyle="round",
                colors=[cc * np.array(pr.RAMP(norm(v))) + (1 - cc) * grey for v, cc in zip(p[a:b - 1], c[a:b - 1])],
                linewidths=0.45 + 0.5 * c[a:b - 1]))
    ax.set_ylim(y0 - 300, y1 + 5000)
    reps = base.gminy.drop_duplicates("gmina").set_index("gmina").geometry.representative_point()
    for text in ("Piaseczno", "Pruszków", "Legionowo", "Wołomin", "Otwock", "Grodzisk Maz.", "Nowy Dwór", "Góra Kalwaria"):
        pt = reps[TOWNS[text]]
        ax.text(pt.x, pt.y, text, color=INK, fontsize=8.5, ha="center", zorder=10_000, fontweight="semibold",
                path_effects=[pe.withStroke(linewidth=2.5, foreground=BG)])
    legend(fig, pr.RAMP, norm, [6000, 10000, 14000, 18000, 22000], ["6K", "10K", "14K", "18K", "22K+"], "PLN per m²")
    save(fig, "dark_00_ridgelines.png")


def flat_price(base, f):
    c, r = f[f["in_city"]]["price_m2"].median(), f[~f["in_city"]]["price_m2"].median()
    fig = base.figure(f"Outside Warsaw, a m² costs {1 - r / c:.0%} less",
                      f"Flats sold 2023–2025: {c / 1000:.1f}K PLN per m² in the city, {r / 1000:.1f}K within 20 km of it.\n"
                      "One dot per place with a sale; bigger = more sales.",
                      f"{len(f):,} flat sales, median price as paid per 100 m square. Gray: all other buildings.\n"
                      "Otwock county hardly reports to the register before 2025. " + SRC)
    ax = base.ground(fig)
    norm = Normalize(6000, 20000)
    dots(ax, places(f, "price_m2").sort_values("val"), "val", RAMP, norm)
    base.names(ax)
    legend(fig, RAMP, norm, *PRICE_TICKS, "PLN per m²")
    save(fig, "dark_01_flat_price.png")


def house_price(base, f, h):
    a, b = h[~h["in_city"]]["price"].median(), f[f["in_city"]]["price"].median()
    fig = base.figure(f"A house outside costs {a / b:.1f}× a city flat",
                      f"The middle house within 20 km: {mil(a)} PLN, plot included. The middle flat in Warsaw: {mil(b)}.\n"
                      "One dot per house sold 2023–2025.",
                      f"{len(h):,} house sales, color = total price paid. Gray: all other buildings.\n"
                      "Pruszków and Otwock counties report almost no houses: dark there is a gap. " + SRC)
    ax = base.ground(fig)
    norm = Normalize(500_000, 2_500_000)
    s = h.sort_values("price")
    glow(ax, s.geometry.x, s.geometry.y, 2.2, s["price"], RAMP, norm)
    base.names(ax)
    legend(fig, RAMP, norm, [5e5, 1.5e6, 2.5e6], ["0.5 M", "1.5 M", "2.5 M+"], "PLN per house")
    save(fig, "dark_02_house_price.png")


def new_flats(base, f):
    share = lambda s: (s["market"] == "new").mean()
    city, ring = f[f["in_city"]], f[~f["in_city"]]
    fig = base.figure(f"Outside Warsaw, {share(ring):.0%} of flats sold are new",
                      f"In the city: {share(city):.0%}. Flats sold 2023–2025, one dot per place;\n"
                      "blue = from a developer, orange = resale, bigger = more sales.",
                      f"{len(f):,} flat sales per 100 m square. "
                      "A big development is one dot however much it sells, so blue looks rarer than it is. Otwock county: gap before 2025.\n" + SRC)
    ax = base.ground(fig)
    cmap = LinearSegmentedColormap.from_list("new", [style.ORANGE, "#d8d2c4", "#3f95ff"])
    norm = Normalize(0, 1)
    c = places(f.assign(new=(f["market"] == "new").astype(float)), "new")
    dots(ax, c.sort_values("n", ascending=False), "mean", cmap, norm)
    base.names(ax)
    legend(fig, cmap, norm, [0, 0.5, 1], ["resale", "half", "new"], "Share of sales")
    save(fig, "dark_03_new_flats.png")


def main():
    os.makedirs(REPORT, exist_ok=True)
    base = Dark()
    f, h = [gpd.read_file(f"{OUT}/{n}.gpkg") for n in ("flats", "houses")]
    f, h = [g[g["year"].between(*YEARS) & (g.geometry.distance(base.city) <= 20000)] for g in (f, h)]
    ridgelines(base, f)
    flat_price(base, f)
    house_price(base, f, h)
    new_flats(base, f)
    names = ["dark_00_ridgelines.png", "dark_01_flat_price.png", "dark_02_house_price.png", "dark_03_new_flats.png"]
    pages = [Image.open(f"{REPORT}/{n}").convert("RGB") for n in names]
    pages[0].save(f"{REPORT}/warsaw_agglomeration_dark.pdf", save_all=True, append_images=pages[1:], resolution=300)
    sheet = Image.new("RGB", (800 * 4 + 30, 1000), "#888888")
    for i, p in enumerate(pages):
        sheet.paste(p.resize((800, 1000), Image.LANCZOS), (i * 810, 0))
    sheet.save(f"{OUT}/contact_dark.png")


if __name__ == "__main__":
    main()
