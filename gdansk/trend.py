"""
Gdańsk price trend (2026-12-15): one dark portrait slide, same frame as maps.py.
Run from gdansk/ after build_prices.py:  python trend.py   ->  output/summary/00_prices_over_time.png

Two lines per quarter, flat sales only: the median price per m² as paid (grey), and the model's like-for-like level
(bright: the same flat in the same building, quarter effects from price_index.fit, scaled to the 2025 median).
Quarters with < 60 sales are left out (the latest ones are still being registered).
"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import price_ridgelines as pr  # noqa: E402
from summary_charts import DPI, FIG  # noqa: E402

BG, INK, MUTED = pr.BG, pr.INK, pr.MUTED
ACCENT = "#f2b134"
MIN_SALES = 60
OUT = "output/summary"


def main():
    t = gpd.read_file("output/price_model.gpkg", layer="transactions_adj", ignore_geometry=True)
    t["date"] = pd.to_datetime(t["date"])
    t["q"] = t["date"].dt.to_period("Q")
    t["g"] = np.log(t["price_m2"] / t["price_m2_2025"])      # the quarter effect, from the model
    g = t.groupby("q").agg(n=("price_m2", "size"), nominal=("price_m2", "median"), g=("g", "median"))
    base = t.loc[t["date"].dt.year == 2025, "price_m2"].median()
    g["like"] = base * np.exp(g["g"])
    g = g[g["n"] >= MIN_SALES]
    x = g.index.to_timestamp() + pd.Timedelta(days=45)

    fig = plt.figure(figsize=FIG, facecolor=BG)
    ax = fig.add_axes([0.10, 0.20, 0.84, 0.62])
    ax.set_facecolor(BG)
    ax.plot(x, g["nominal"], color=MUTED, lw=2.2, alpha=0.8, label="median as paid")
    ax.plot(x, g["like"], color=ACCENT, lw=4, label="like-for-like (same flat, same building)")
    ax.set_ylim(0, max(g["nominal"].max(), g["like"].max()) * 1.12)
    ax.set_xlim(x.min() - pd.Timedelta(days=120), x.max() + pd.Timedelta(days=120))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}K")
    ax.tick_params(colors=MUTED, labelsize=13, length=0)
    ax.grid(False)
    ax.grid(axis="y", color=MUTED, alpha=0.18, lw=1)
    ax.xaxis.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=13)
    last = g.iloc[-1]
    fig.text(0.05, 0.955, "Gdańsk flat prices over time", color=INK, fontsize=30, fontweight="bold", va="top")
    fig.text(0.05, 0.905, f"PLN per m², quarterly, {len(t):,} flat sales {t['date'].dt.year.min()}–{t['date'].dt.year.max()}.\n"
             "The like-for-like line removes the mix of what happened to sell (area, floor, building).",
             color=MUTED, fontsize=12.5, va="top", linespacing=1.4)
    fig.text(0.05, 0.022, f"Quarters with at least {MIN_SALES} sales; last quarter shown {g.index[-1]} ({int(last['n']):,} sales). "
             "Source: GUGiK Rejestr Cen Nieruchomości (RCN), BDOT10k.", color=MUTED, fontsize=7.5, va="bottom")
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/00_prices_over_time.png", dpi=DPI, facecolor=BG)
    print("saved", f"{OUT}/00_prices_over_time.png", "| quarters:", len(g), "| last:", g.index[-1])


if __name__ == "__main__":
    main()
