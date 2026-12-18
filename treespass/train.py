"""Train the species-type model from blind runs (no inventory seeds) labelled by a town inventory.

Each found tree takes the genus of the nearest inventory tree within `radius` metres, one to one, nearest
pairs first. Accuracy is estimated leaving one run (one area) out at a time, so it is spatial, not random.
"""

import json
from pathlib import Path

import numpy as np

from . import measure as M
from . import species as SP


def match(trees, inv_xy, radius=3.0):
    """Greedy one-to-one nearest matching. Returns list of (tree index, inventory index, distance)."""
    from scipy.spatial import cKDTree

    if not trees or len(inv_xy) == 0:
        return []
    txy = np.array([[t["trunk_x"], t["trunk_y"]] for t in trees])
    T = cKDTree(inv_xy)
    cand = []
    for i, nb in enumerate(T.query_ball_point(txy, radius)):
        for j in nb:
            cand.append((float(np.hypot(*(txy[i] - inv_xy[j]))), i, j))
    cand.sort()
    ut, ui, out = set(), set(), []
    for d, i, j in cand:
        if i not in ut and j not in ui:
            ut.add(i)
            ui.add(j)
            out.append((i, j, d))
    return out


def feature_names(run_dirs, naip=None):
    """LiDAR features, plus NAIP colour when every run has it (or when naip=True)."""
    from .naip import NAMES

    if naip is None:
        naip = all("naip" in json.loads((Path(r) / "trees.json").read_text())["meta"] for r in run_dirs)
    return list(M.FEATURES) + (list(NAMES) if naip else [])


def labelled(run_dir, inventory, radius=3.0, fields=None, names=None):
    from .run import load_inventory

    d = json.loads((Path(run_dir) / "trees.json").read_text())
    core = d["meta"]["core"]
    inv = load_inventory(inventory, d["meta"]["crs"], core, **(fields or {"genus_field": "genus"}))
    pairs = match(d["trees"], inv["xy"], radius)
    names = names or M.FEATURES
    F, y, gen, dist = [], [], [], []
    for i, j, dd in pairs:
        F.append(SP.feature_matrix([d["trees"][i]], names)[0])
        y.append(SP.type_of_genus(inv["genus"][j]))
        gen.append(inv["genus"][j])
        dist.append(dd)
    return dict(F=np.array(F), y=np.array(y), genus=np.array(gen), dist=np.array(dist),
                n_trees=len(d["trees"]), n_inventory=len(inv["xy"]), n_matched=len(pairs))


def scores(y_true, y_pred, p=None, keys=None):
    keys = keys or SP.KEYS
    yt = np.array([keys.index(v) for v in y_true])
    out = dict(n=int(len(yt)))
    if p is not None:
        out["accuracy_top1"] = float((p.argmax(1) == yt).mean())
        out["accuracy_top3"] = float((np.argsort(-p, 1)[:, :3] == yt[:, None]).any(1).mean())
    sure = np.array([v != SP.FALLBACK for v in y_pred])
    out["share_given_a_type"] = float(sure.mean())
    out["accuracy_when_given_a_type"] = float(np.mean([a == b for a, b in zip(np.array(y_true)[sure], np.array(y_pred)[sure])])) if sure.any() else None
    rec = {}
    for k in keys:
        m = np.array(y_true) == k
        if m.any() and p is not None:
            rec[k] = dict(n=int(m.sum()), recall=float((p[m].argmax(1) == keys.index(k)).mean()))
    out["per_type"] = rec
    return out


def train(run_dirs, inventory, out_path, threshold=0.35, radius=3.0, fields=None, naip=None, log=print):
    names_f = feature_names(run_dirs, naip)
    sets = {Path(r).name: labelled(r, inventory, radius, fields, names_f) for r in run_dirs}
    for n, s in sets.items():
        log(f"{n}: {s['n_trees']} trees found, {s['n_inventory']} in inventory, {s['n_matched']} matched")
    # drop the fallback class from training (genera outside the 12 types)
    names = list(sets)
    cv_true, cv_pred, cv_p = [], [], []
    for hold in names:
        tr = [n for n in names if n != hold]
        F = np.concatenate([sets[n]["F"] for n in tr])
        y = np.concatenate([sets[n]["y"] for n in tr])
        k = y != SP.FALLBACK
        m = SP.TypeModel(threshold).fit(F[k], np.array([SP.KEYS.index(v) for v in y[k]]), names_f)
        te = sets[hold]
        kt = te["y"] != SP.FALLBACK
        keys, conf, p = m.predict(te["F"][kt])
        cv_true += list(te["y"][kt]); cv_pred += keys; cv_p.append(p)
    cv = scores(cv_true, cv_pred, np.concatenate(cv_p))
    F = np.concatenate([sets[n]["F"] for n in names])
    y = np.concatenate([sets[n]["y"] for n in names])
    k = y != SP.FALLBACK
    model = SP.TypeModel(threshold).fit(F[k], np.array([SP.KEYS.index(v) for v in y[k]]), names_f)
    model.save(out_path)
    counts = {kk: int((y == kk).sum()) for kk in SP.KEYS + [SP.FALLBACK]}
    return dict(cv_leave_one_area_out=cv, train_counts=counts, areas=names, threshold=threshold, features=names_f,
                cv_pairs=dict(true=list(map(str, cv_true)), p=np.concatenate(cv_p).round(4).tolist()))


def leaf_scores(y, p, threshold=0.5):
    """y: 1 evergreen, 0 deciduous. Accuracy, per-class recall and balanced accuracy."""
    y, pred = np.asarray(y, int), (np.asarray(p) >= threshold).astype(int)
    rec = {c: float((pred[y == v] == v).mean()) if (y == v).any() else None for c, v in (("evergreen", 1), ("deciduous", 0))}
    out = dict(n=int(len(y)), n_evergreen=int(y.sum()), accuracy=float((pred == y).mean()), recall=rec)
    out["balanced_accuracy"] = float(np.mean([v for v in rec.values() if v is not None]))
    return out


def train_leaf(run_dirs, inventory, out_path, radius=3.0, fields=None, threshold=0.5, features=None, log=print):
    """Evergreen-or-deciduous model from blind runs labelled by an inventory, scored leaving one area out."""
    features = list(features or SP.LEAF_FEATURES)
    sets = {}
    for r in run_dirs:
        s = labelled(r, inventory, radius, fields, features)
        leaf = np.array([SP.leaf_of_genus(g) for g in s["genus"]], dtype=object)
        k = leaf != None  # noqa: E711
        sets[Path(r).name] = dict(F=s["F"][k], y=(leaf[k] == "evergreen").astype(int))
        log(f"{Path(r).name}: {int(k.sum())} matched, {int((leaf[k] == 'evergreen').sum())} evergreen")
    names = list(sets)
    yt, pp = [], []
    for hold in names:
        tr = [n for n in names if n != hold]
        m = SP.LeafModel(threshold).fit(np.concatenate([sets[n]["F"] for n in tr]), np.concatenate([sets[n]["y"] for n in tr]), features)
        yt.append(sets[hold]["y"]); pp.append(m.proba(sets[hold]["F"]))
    yt, pp = np.concatenate(yt), np.concatenate(pp)
    cv = leaf_scores(yt, pp, threshold)
    model = SP.LeafModel(threshold).fit(np.concatenate([sets[n]["F"] for n in names]), np.concatenate([sets[n]["y"] for n in names]), features)
    model.save(out_path)
    return dict(cv_leave_one_area_out=cv, areas=names, threshold=threshold, features=features,
                cv_pairs=dict(true=yt.tolist(), p=pp.round(4).tolist()))
