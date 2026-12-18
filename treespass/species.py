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


# ---- leaf habit (evergreen or deciduous) and forest tree models --------------------------------------

EVERGREEN_GENERA = {"Pinus", "Picea", "Abies", "Tsuga", "Pseudotsuga", "Thuja", "Juniperus", "Chamaecyparis",
                    "Taxus", "Cedrus", "Ilex", "Cryptomeria", "Sciadopitys"}
LEAF_FEATURES = ["pen_all", "pen_first", "frac_single", "frac_first", "mean_nret", "pts_per_m2", "int_mean",
                 "int_std", "int_p90", "frac_high", "frac_low", "top_flat", "cbh_ratio", "diam_height_ratio",
                 "height_m", "hull_fill", *[f"vprof_{i}" for i in range(10)], *[f"rprof_{i}" for i in range(5)]]


def leaf_of_genus(genus):
    g = str(genus).strip().capitalize()
    if not g or g in ("Nan", "None"):
        return None
    return "evergreen" if g in EVERGREEN_GENERA else "deciduous"


class LeafModel:
    """Gradient boosting on leaf-off LiDAR (evergreen crowns stop the pulses near their surface, leafless
    ones let most of them through to the ground) -> probability that a crown is evergreen."""

    def __init__(self, threshold=0.5):
        self.threshold, self.clf, self.features = threshold, None, None

    def fit(self, F, y, features=LEAF_FEATURES):
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.features = list(features)
        y = np.asarray(y, int)
        w = np.where(y == 1, (y == 0).sum() / max((y == 1).sum(), 1), 1.0) ** 0.5
        self.clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                  l2_regularization=1.0, random_state=0)
        self.clf.fit(F, y, sample_weight=w)
        return self

    def proba(self, F):
        return self.clf.predict_proba(F)[:, list(self.clf.classes_).index(1)]

    def save(self, path):
        import joblib

        joblib.dump(dict(kind="leaf", clf=self.clf, features=self.features, threshold=self.threshold), path)

    @classmethod
    def load(cls, path):
        import joblib

        d = joblib.load(path)
        m = cls(d["threshold"])
        m.clf, m.features = d["clf"], d["features"]
        return m


def assign_leaf(trees, model=None):
    """t["leaf"]: inventory genus first, then the leaf model, else the species type (pine and arborvitae
    are evergreen), else deciduous."""
    p = model.proba(feature_matrix(trees, model.features)) if (model is not None and trees) else None
    for i, t in enumerate(trees):
        g = leaf_of_genus(t.get("genus") or "")
        if g:
            t["leaf"], t["leaf_src"], t["leaf_p"] = g, "inventory", 1.0 if g == "evergreen" else 0.0
        elif p is not None:
            t["leaf"] = "evergreen" if p[i] >= model.threshold else "deciduous"
            t["leaf_src"], t["leaf_p"] = "model", round(float(p[i]), 3)
        else:
            ev = t.get("type") in ("pine", "arborvitae")
            t["leaf"], t["leaf_src"], t["leaf_p"] = ("evergreen" if ev else "deciduous"), "type", None
    return trees


# Forest tree models: three evergreen and three deciduous forms common in Massachusetts woods. The form is
# picked from the crown the LiDAR measured (it is a look, not a species identification), and each form comes
# in three crown-base variants so a forest-grown tree keeps its long clear trunk.
FOREST = {
    "white_pine": ("White pine form", "evergreen"),
    "hemlock": ("Hemlock form", "evergreen"),
    "spruce_fir": ("Spruce or fir form", "evergreen"),
    "forest_oak": ("Oak form", "deciduous"),
    "forest_maple": ("Maple form", "deciduous"),
    "forest_birch": ("Birch form", "deciduous"),
}
CBH_BINS = {"evergreen": (0.12, 0.30, 0.50), "deciduous": (0.25, 0.42, 0.60)}


def forest_key(base, i):
    return f"{base}~{i}"


def forest_form(t):
    """Pick the forest model for one tree from its leaf habit and measured crown (forest-grown crowns are narrow:
    at Leominster the middle half of crowns is 0.16 to 0.29 times as wide as the tree is tall)."""
    h = max(t["height_m"], 1.0)
    dh = t["crown_diam_m"] / h
    if t.get("leaf") == "evergreen":
        flat = (t.get("features") or {}).get("top_flat")
        if h >= 24 or dh >= 0.33:
            base = "white_pine"      # emergent or broad: white pine towers over New England canopies
        elif dh < 0.15 and flat is not None and flat < 0.05:
            base = "spruce_fir"      # very narrow, pointed
        else:
            base = "hemlock"
    else:
        base = "forest_oak" if dh >= 0.30 else ("forest_birch" if dh < 0.17 else "forest_maple")
    bins = CBH_BINS[FOREST[base][1]]
    r = t["crown_base_m"] / h
    i = int(np.argmin([abs(r - b) for b in bins]))
    return base, i


def assign_forest(trees):
    """Forest runs: every tree gets a forest model by leaf habit and crown shape."""
    for t in trees:
        base, i = forest_form(t)
        t["type"], t["type_label"] = forest_key(base, i), FOREST[base][0]
        t["type_src"], t["type_conf"] = "forest form", float(t.get("leaf_p") or 0.0)
    return trees


def label_of(key):
    """Display label for any asset key: urban types, the fallback, or forest forms."""
    if key == FALLBACK:
        return "Other or unsure"
    base = str(key).partition("~")[0]
    if base in FOREST:
        return FOREST[base][0]
    return label(key)


MIXTURE_FEATURES = ("pen_first", "lo_ndvi")    # leaf-off LiDAR penetration and leaf-off photo NDVI
MIXTURE_FALLBACK = ("pen_first", "pen_all")    # no photo: LiDAR only


def leaf_mixture(trees, features=None, min_h=5.0, seed=0):
    """Evergreen probability per tree from a two-group Gaussian mixture fitted to this area alone.

    In leaf-off data evergreen crowns stop pulses near the top and look green in the photo; leafless crowns let
    pulses through and look grey. The two groups separate in every area, but where they sit shifts with stand
    density and season, which is why a model trained on city street trees calls too few evergreens in a forest.
    Fitting the mixture per area adapts to that. The group with lower penetration is evergreen; if the groups
    do not differ the way evergreen and leafless crowns do, every tree gets None and the caller falls back."""
    from sklearn.mixture import GaussianMixture

    n = len(trees)
    if features is None:
        has = np.mean([t["features"].get("lo_ndvi") is not None for t in trees]) if trees else 0
        features = MIXTURE_FEATURES if has > 0.8 else MIXTURE_FALLBACK
    X = feature_matrix(trees, list(features))
    h = np.array([t["height_m"] for t in trees]) if trees else np.zeros(0)
    fit = np.isfinite(X).all(1) & (h >= min_h)
    out = np.full(n, np.nan)
    if fit.sum() < 50:
        return out, dict(features=list(features), used=False, reason="too few trees")
    mu, sd = X[fit].mean(0), X[fit].std(0) + 1e-9
    Z = (X - mu) / sd
    g = GaussianMixture(2, covariance_type="full", random_state=seed, n_init=5).fit(Z[fit])
    ev = int(np.argmin(g.means_[:, 0]))
    m = g.means_ * sd + mu
    gap = m[1 - ev, 0] - m[ev, 0]  # penetration difference
    info = dict(features=list(features), used=True, evergreen_share=float(g.weights_[ev]),
                means={"evergreen": m[ev].round(3).tolist(), "deciduous": m[1 - ev].round(3).tolist()})
    second_ok = (m[ev, 1] - m[1 - ev, 1] > 0.03) if features[1] == "lo_ndvi" else True
    if gap < 0.1 or not second_ok or g.weights_[ev] < 0.02:
        info.update(used=False, reason="groups do not look like evergreen and leafless crowns")
        return out, info
    ok = np.isfinite(X).all(1)
    out[ok] = g.predict_proba(Z[ok])[:, ev]
    return out, info


def assign_leaf_mixture(trees, model=None):
    """Forest leaf habit: inventory genus first, then the per-area mixture, else the trained model."""
    p, info = leaf_mixture(trees)
    pm = model.proba(feature_matrix(trees, model.features)) if (model is not None and trees) else None
    for i, t in enumerate(trees):
        g = leaf_of_genus(t.get("genus") or "")
        if g:
            t["leaf"], t["leaf_src"], t["leaf_p"] = g, "inventory", 1.0 if g == "evergreen" else 0.0
        elif np.isfinite(p[i]):
            t["leaf"], t["leaf_src"], t["leaf_p"] = ("evergreen" if p[i] >= 0.5 else "deciduous"), "model", round(float(p[i]), 3)
        elif pm is not None:
            t["leaf"] = "evergreen" if pm[i] >= model.threshold else "deciduous"
            t["leaf_src"], t["leaf_p"] = "model", round(float(pm[i]), 3)
        else:
            t["leaf"], t["leaf_src"], t["leaf_p"] = "deciduous", "default", None
    return info
