"""Read classified LiDAR for a box: a local LAS/LAZ file, or USGS 3DEP Entwine (EPT) on AWS.

Every returned table is in the working CRS (default EPSG:6348, NAD83(2011) UTM 19N, metres) with NAVD88
heights as delivered. Columns: x, y, z, intensity, return_number, number_of_returns, classification.
"""

import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import laspy
import numpy as np
from pyproj import Transformer

FIELDS = ("intensity", "return_number", "number_of_returns", "classification")
EPT_MA_2021 = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/MA_CentralEastern_1_2021"

# ASPRS classes
GROUND, LOW, MEDIUM, HIGH, BUILDING = 2, 3, 4, 5, 6


def read_las(paths, box=None):
    """Concatenate LAS/LAZ files, optionally clipped to box = (x0, y0, x1, y1) in the file CRS."""
    parts = []
    for p in paths:
        with laspy.open(p) as f:
            for chunk in f.chunk_iterator(5_000_000):
                x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                m = np.ones(len(x), bool)
                if box is not None:
                    m = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
                if m.any():
                    d = dict(x=x[m], y=y[m], z=np.asarray(chunk.z)[m])
                    for k in FIELDS:
                        d[k] = np.asarray(getattr(chunk, k))[m]
                    parts.append(d)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def fetch_ept(box, crs=6348, url=EPT_MA_2021, workers=8, session=None):
    """Stream every EPT node that touches box (in crs) and return the points inside it."""
    import requests

    S = session or requests.Session()
    fwd = Transformer.from_crs(crs, 3857, always_xy=True)
    inv = Transformer.from_crs(3857, crs, always_xy=True)
    x0, y0, x1, y1 = box
    cx, cy = fwd.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    q = (min(cx) - 20, min(cy) - 20, max(cx) + 20, max(cy) + 20)
    B = S.get(f"{url}/ept.json", timeout=60).json()["bounds"]

    def hit(d, x, y):
        w = (B[3] - B[0]) / 2**d
        h = (B[4] - B[1]) / 2**d
        a = (B[0] + x * w, B[1] + y * h, B[0] + (x + 1) * w, B[1] + (y + 1) * h)
        return not (a[2] < q[0] or a[0] > q[2] or a[3] < q[1] or a[1] > q[3])

    nodes = []

    def walk(key):
        for k, v in S.get(f"{url}/ept-hierarchy/{key}.json", timeout=60).json().items():
            d, x, y, _ = map(int, k.split("-"))
            if not hit(d, x, y):
                continue
            if v == -1 and k != key:
                walk(k)
            elif v > 0:
                nodes.append(k)

    walk("0-0-0-0")
    parts, lock = [], threading.Lock()

    def get(k):
        for attempt in range(4):
            try:
                r = S.get(f"{url}/ept-data/{k}.laz", timeout=180)
                r.raise_for_status()
                break
            except Exception:
                if attempt == 3:
                    raise
        las = laspy.read(io.BytesIO(r.content))
        X, Y = inv.transform(np.asarray(las.x), np.asarray(las.y))
        m = (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)
        if m.any():
            d = dict(x=X[m], y=Y[m], z=np.asarray(las.z)[m])
            for f in FIELDS:
                d[f] = np.asarray(getattr(las, f))[m]
            with lock:
                parts.append(d)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, sorted(set(nodes))))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def write_laz(P, path, crs=6348):
    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales = [0.001] * 3
    h.offsets = [float(np.floor(P["x"].min())), float(np.floor(P["y"].min())), 0.0]
    from pyproj import CRS

    h.add_crs(CRS.from_epsg(crs))
    out = laspy.LasData(h)
    out.x, out.y, out.z = P["x"], P["y"], P["z"]
    for f in FIELDS:
        setattr(out, f, P[f])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.write(str(path))


def class_counts(P):
    c, n = np.unique(P["classification"], return_counts=True)
    return {int(a): int(b) for a, b in zip(c, n)}


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))
