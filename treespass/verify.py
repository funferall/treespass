"""Check a run against a town tree inventory: how many inventory trees were found, how far the
trunks are, and how often the species type is right. Use a blind run (no inventory seeds)."""

import json
from pathlib import Path

import numpy as np

from . import species as SP
from .run import load_inventory
from .train import match


def verify(run_dir, inventory, fields=None, radius=3.0, min_height=3.0):
    d = json.loads((Path(run_dir) / "trees.json").read_text())
    trees, meta = d["trees"], d["meta"]
    inv = load_inventory(inventory, meta["crs"], meta["core"], **(fields or {"genus_field": "genus"}))
    pairs = match(trees, inv["xy"], radius)
    dist = np.array([p[2] for p in pairs])
    out = dict(trees_found=len(trees), inventory_trees=int(len(inv["xy"])), matched=len(pairs),
               inventory_found_share=round(len(pairs) / max(len(inv["xy"]), 1), 3),
               trees_with_inventory_share=round(len(pairs) / max(len(trees), 1), 3),
               trunk_offset_m=dict(median=round(float(np.median(dist)), 2) if len(dist) else None,
                                   p90=round(float(np.percentile(dist, 90)), 2) if len(dist) else None))
    # what the unmatched inventory trees are: small (DBH) trees are often under a neighbour's crown
    got = {j for _, j, _ in pairs}
    miss = [j for j in range(len(inv["xy"])) if j not in got]
    dbh = inv["dbh_in"]
    if np.isfinite(dbh).any():
        out["missed_dbh_in_median"] = round(float(np.nanmedian(dbh[miss])), 1) if miss else None
        out["found_dbh_in_median"] = round(float(np.nanmedian(dbh[list(got)])), 1) if got else None
        out["missed_small_share"] = round(float(np.mean(dbh[miss] < 6)), 3) if miss else None
    # species type agreement where the run made its own guess
    yt, yp, conf = [], [], []
    for i, j, _ in pairs:
        t = trees[i]
        if t.get("type_src") == "model" or t.get("model_type"):
            yt.append(SP.type_of_genus(inv["genus"][j]))
            yp.append(t.get("model_type") or t["type"])
            conf.append(t.get("type_conf") or 0)
    if yt:
        yt, yp, conf = np.array(yt), np.array(yp), np.array(conf)
        given = conf >= SP.TypeModel().threshold
        out["type"] = dict(n=int(len(yt)), top1=round(float((yt == yp).mean()), 3),
                           given_share=round(float(given.mean()), 3),
                           right_when_given=round(float((yt[given] == yp[given]).mean()), 3) if given.any() else None)
    return out
