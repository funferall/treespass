"""Placement on the globe, through eavesdrip's geodesy (NAD83(2011) + NAVD88 -> ITRF2014 ENU frame).

eavesdrip is a pinned git submodule at ./eavesdrip, so trees and buildings share one frame. Set
TREESPASS_EAVESDRIP to use another checkout."""

import importlib.util
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CRS = "EPSG:6348+5703"  # NAD83(2011) / UTM 19N + NAVD88 height


def _geodesy():
    root = Path(os.environ.get("TREESPASS_EAVESDRIP", HERE.parent / "eavesdrip"))
    path = root / "texture" / "geodesy.py"
    if not path.exists():
        raise FileNotFoundError(f"eavesdrip not found at {root}: run `git submodule update --init`")
    spec = importlib.util.spec_from_file_location("eavesdrip_geodesy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frame(center, crs=DEFAULT_CRS, grid=None, geoid=None, epoch=2010.0):
    """ENU frame at `center` (x, y in crs). Give the GEOID18 grid file, or an approximate constant
    geoid separation in metres (Cambridge: about -28.4) when the grid is not available."""
    g = _geodesy()
    if grid is None and geoid is None:
        raise ValueError("Give --geoid-grid (GEOID18 us_noaa_g2018u0.tif) or --geoid (constant metres)")
    return g.Frame(crs, center, geoid=geoid if grid is None else None, grid=grid, epoch=epoch)
