"""Twelve species types, each drawn by one static asset, plus a neutral fallback for unsure trees.

The types group genera that look alike from a street: crown form, leaf size and colour, bark, blossom.
Built from the Cambridge inventory (22,885 trees, 74 genera); the twelve cover 96% of its trees.
"""

import numpy as np

TYPES = {
    # key: (label, genera)
    "maple": ("Maple", ["Acer", "Liquidambar", "Morus", "Aesculus"]),
    "oak": ("Oak and beech", ["Quercus", "Fagus"]),
    "locust": ("Honey locust, ash and other fine-leaved", ["Gleditsia", "Fraxinus", "Gymnocladus", "Styphnolobium",
                "Robinia", "Cladrastis", "Maackia", "Phellodendron", "Koelreuteria", "Ailanthus"]),
    "elm": ("Elm and zelkova", ["Ulmus", "Zelkova", "Celtis"]),
    "linden": ("Linden and hornbeam", ["Tilia", "Carpinus", "Cercidiphyllum", "Ostrya"]),
    "plane": ("London plane and tulip tree", ["Platanus", "Liriodendron", "Catalpa"]),
    "pear": ("Pear, serviceberry and hawthorn (white blossom)", ["Pyrus", "Amelanchier", "Crataegus", "Syringa"]),
    "cherry": ("Cherry, crabapple, dogwood and redbud (pink blossom)", ["Prunus", "Malus", "Cornus", "Cercis",
               "Magnolia", "Rhamnus"]),
    "ginkgo": ("Ginkgo", ["Ginkgo"]),
    "birch": ("Birch, poplar and willow", ["Betula", "Populus", "Salix"]),
    "pine": ("Pine, spruce and fir", ["Pinus", "Picea", "Abies", "Tsuga", "Pseudotsuga", "Metasequoia", "Larix"]),
    "arborvitae": ("Arborvitae and juniper", ["Thuja", "Juniperus", "Chamaecyparis", "Taxus"]),
}
FALLBACK = "generic"
KEYS = list(TYPES)
GENUS_TO_TYPE = {g: k for k, (_, gs) in TYPES.items() for g in gs}


def type_of_genus(genus):
    return GENUS_TO_TYPE.get(str(genus).strip().capitalize(), FALLBACK)


def label(key):
    return TYPES[key][0] if key in TYPES else "Other or unsure broadleaf"


def feature_matrix(trees, names):
    """Rows of the named features per tree: LiDAR structure from t["features"], NAIP colour from t["naip"]."""
    F = np.full((len(trees), len(names)), np.nan)
    for i, t in enumerate(trees):
        f, n = t.get("features", {}), t.get("naip") or {}
        for j, k in enumerate(names):
            v = f.get(k, n.get(k))
            if v is not None:
                F[i, j] = v
    return F


def assign(trees, model=None):
    """Species type per tree: inventory genus first, then the model, else the fallback."""
    pred = model.predict(feature_matrix(trees, model.features)) if (model is not None and trees) else None
    for i, t in enumerate(trees):
        if pred is not None:
            t["model_type"] = KEYS[int(pred[2][i].argmax())]
            t["model_conf"] = round(float(pred[1][i]), 3)
        if t.get("genus") and t["genus"] not in ("", "nan", "None"):
            t["type"], t["type_src"], t["type_conf"] = type_of_genus(t["genus"]), "inventory", 1.0
        elif pred is not None:
            t["type"], t["type_src"], t["type_conf"] = pred[0][i], "model", float(pred[1][i])
        else:
            t["type"], t["type_src"], t["type_conf"] = FALLBACK, "none", 0.0
        t["type_label"] = label(t["type"])
    return trees


class TypeModel:
    """Gradient boosting on LiDAR structure (and NAIP colour, when trained with it) -> one of the 12 types,
    or the fallback when the top probability is under the threshold."""

    def __init__(self, threshold=0.35):
        self.threshold = threshold
        self.clf = None
        self.features = None

    def fit(self, F, y, features):
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.features = list(features)
        cnt = np.bincount(y, minlength=len(KEYS)).astype(float)
        w = (cnt.max() / np.maximum(cnt[y], 1)) ** 0.5  # soften the imbalance, as in the genus work
        self.clf = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0
        )
        self.clf.fit(F, y, sample_weight=w)
        return self

    def proba(self, F):
        p = np.zeros((len(F), len(KEYS)))
        p[:, self.clf.classes_] = self.clf.predict_proba(F)
        return p

    def predict(self, F):
        p = self.proba(F)
        k = p.argmax(1)
        conf = p.max(1)
        keys = [KEYS[i] if c >= self.threshold else FALLBACK for i, c in zip(k, conf)]
        return keys, conf, p

    def save(self, path):
        import joblib

        joblib.dump(dict(clf=self.clf, features=self.features, threshold=self.threshold, keys=KEYS), path)

    @classmethod
    def load(cls, path):
        import joblib

        d = joblib.load(path)
        if d["keys"] != KEYS:
            raise ValueError("Model was trained on a different type list")
        m = cls(d["threshold"])
        m.clf, m.features = d["clf"], d["features"]
        return m
