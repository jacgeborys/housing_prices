"""Shared paths and geometry for the Warsaw agglomeration scripts. Run them from anywhere: paths are absolute."""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
sys.path.insert(0, ROOT)

import geopandas as gpd  # noqa: E402

import fetch_rcn as f  # noqa: E402


def city_2178():
    return gpd.read_file(f"{ROOT}/data/districts.gpkg").to_crs(2178).union_all()
