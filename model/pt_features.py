"""Feature views for perturb-poker-1 (published; train == serve exactly).

base_view: behavioral aggregate + fingerprint features from the base library
           with two chunk-size descriptors (count and inverse count) — the
           space the perturbed replica bag is trained on; replicas then
           subsample this space independently.
wide_view: v2 order-statistic aggregates unioned with base_view, consumed by
           auxiliary (non-bagged) member groups.
"""
from features_v2 import extract_features_v2
from poker44_ml.features import chunk_features


def base_view(chunk):
    hands = chunk or []
    d = chunk_features(hands)
    n = float(len(hands))
    d["hand_count"] = n
    d["hand_count_inv"] = 1.0 / (1.0 + n)
    return d


def wide_view(chunk):
    d = dict(extract_features_v2(chunk or []))
    d.update(base_view(chunk))
    return d
