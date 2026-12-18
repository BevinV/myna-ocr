"""Two small gradient-boosted tree ensembles (strikeout, underline) evaluated in plain Python.

The trees are trained with LightGBM (train.py) and stored as compact JSON; inference needs no ML library.
    m = Model.load("shrike.json"); preds = m.predict(X)   # [(strike: bool, underline: bool)] per word
Words with no candidate rule in a slot (feature *_present == 0) are never marked in that slot.
"""
from __future__ import annotations

import json
import math

from .features import NAMES

S_PRESENT = NAMES.index("s_present")
U_PRESENT = NAMES.index("u_present")


def _tree(node, x):
    while "leaf_value" not in node:
        v = x[node["split_feature"]]
        go_left = (v <= node["threshold"]) if node.get("decision_type", "<=") == "<=" else (v < node["threshold"])
        if v != v:   # NaN
            go_left = node.get("default_left", True)
        node = node["left_child"] if go_left else node["right_child"]
    return node["leaf_value"]


class Ensemble:
    def __init__(self, trees, threshold=0.5):
        self.trees, self.threshold = trees, threshold

    def prob(self, x):
        s = sum(_tree(t, x) for t in self.trees)
        return 1.0 / (1.0 + math.exp(-s))


class Model:
    def __init__(self, strike: Ensemble, under: Ensemble, meta=None):
        self.strike, self.under, self.meta = strike, under, meta or {}

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        assert d["features"] == NAMES, "feature list changed since this model was trained"
        return cls(Ensemble(d["strike"]["trees"], d["strike"]["threshold"]),
                   Ensemble(d["under"]["trees"], d["under"]["threshold"]), d.get("meta"))

    def predict(self, X):
        out = []
        for x in X:
            s = x[S_PRESENT] > 0 and self.strike.prob(x) >= self.strike.threshold
            u = x[U_PRESENT] > 0 and self.under.prob(x) >= self.under.threshold
            out.append((bool(s), bool(u)))
        return out


def _strip(node):
    """Keep only what inference needs from a LightGBM dump_model() tree node."""
    if "leaf_value" in node:
        return {"leaf_value": round(node["leaf_value"], 6)}
    return {"split_feature": node["split_feature"], "threshold": node["threshold"],
            "decision_type": node.get("decision_type", "<="), "default_left": node.get("default_left", True),
            "left_child": _strip(node["left_child"]), "right_child": _strip(node["right_child"])}


def from_lightgbm(strike_booster, under_booster, ts=0.5, tu=0.5, meta=None):
    ds = strike_booster.dump_model(); du = under_booster.dump_model()
    return {"features": NAMES, "meta": meta or {},
            "strike": {"threshold": ts, "trees": [_strip(t["tree_structure"]) for t in ds["tree_info"]]},
            "under": {"threshold": tu, "trees": [_strip(t["tree_structure"]) for t in du["tree_info"]]}}
