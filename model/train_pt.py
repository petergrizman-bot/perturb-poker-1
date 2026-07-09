#!/usr/bin/env python3
"""Training pipeline for perturb-poker-1 (PT1Bag). LOCAL ONLY — gitignored.

Data: the shared daily public-benchmark cache. Validation: honest walk-forward
(train strictly-past dates -> test the next unseen date, REAL rows only).
Live-robustness: pooled/subset augmentation teaches validator-size groups
(live groups run ~80-105 hands vs 30-40 in the benchmark). Deployment
threshold is set on the human-score quantile at the target FPR. The artifact
is written atomically so a serving miner never sees a half-written model.
"""
from __future__ import annotations

import json
import os
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import (ExtraTreesClassifier,
                              HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_env(path):
    try:
        with open(path) as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                value = value.split(" #", 1)[0].strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in (chr(34), chr(39)):
                    value = value[1:-1]
                os.environ.setdefault(key.strip(), value)
    except FileNotFoundError:
        pass


_load_env(os.path.join(REPO, ".env"))

from poker44.validator.payload_view import prepare_hand_for_miner  # noqa: E402
from dataset import load_examples  # noqa: E402
from evaluate import fpr_target_threshold  # noqa: E402
from reward_fn import reward  # noqa: E402
from pt_features import base_view, wide_view  # noqa: E402
from pt_model import PT1Bag  # noqa: E402

ART = os.environ.get("POKER44_ART_DIR", "").strip() or os.path.join(HERE, "artifacts")
ARTIFACT = os.environ.get("POKER44_ARTIFACT", "perturb_poker_1_v51.pkl")
TARGET_FPR = float(os.environ.get("POKER44_TARGET_FPR", "0.040"))
NJ = int(os.environ.get("POKER44_TRAIN_JOBS", "4"))
WF = int(os.environ.get("POKER44_WF_POINTS", "3"))
SEED = 3100

# live-size augmentation knobs (per-miner)
POOL_RANGE = (84, 100)          # pooled-group target size (min, max) hands
POOL_PER_DATE = 2           # pooled groups per (date, label)
SUBSET_RANGE = None      # contiguous subset size range, or None
SUBSET_PER_DATE = 0


def sanitize(hands):
    out = []
    for h in hands:
        try:
            out.append(prepare_hand_for_miner(h))
        except Exception:
            out.append(h)
    return out


def augment(san, y, dates):
    """Pooled (live-size) and subset resamples of PUBLIC benchmark groups only."""
    rng = random.Random(SEED)
    aug_chunks, aug_y, aug_dates = [], [], []
    by_key = {}
    for i, (d, lab) in enumerate(zip(dates, y)):
        by_key.setdefault((d, int(lab)), []).append(i)
    for (d, lab), idxs in sorted(by_key.items()):
        if len(idxs) < 2:
            continue
        for _ in range(POOL_PER_DATE):
            target = rng.randint(*POOL_RANGE)
            pool, used = [], 0
            for i in rng.sample(idxs, len(idxs)):
                pool.extend(san[i])
                used += 1
                if len(pool) >= target:
                    break
            if used >= 2 and len(pool) >= POOL_RANGE[0]:
                aug_chunks.append(pool[:target])
                aug_y.append(lab)
                aug_dates.append(d)
        if SUBSET_RANGE:
            for _ in range(SUBSET_PER_DATE):
                i = rng.choice(idxs)
                take = min(rng.randint(*SUBSET_RANGE), len(san[i]))
                if take >= 8 and len(san[i]) > take:
                    start = rng.randint(0, len(san[i]) - take)
                    aug_chunks.append(san[i][start:start + take])
                    aug_y.append(lab)
                    aug_dates.append(d)
    return aug_chunks, np.asarray(aug_y, dtype=int), np.asarray(aug_dates)


def mat(chunks, view_fn, cols=None):
    X = pd.DataFrame([view_fn(c) for c in chunks]).fillna(0.0)
    if cols is None:
        cols = sorted(X.columns)
    return X.reindex(columns=cols, fill_value=0.0).values.astype(float), list(cols)


def mono_vector(X, y, dates):
    """Per-feature monotone sign, kept only when sign-stable across dates."""
    ud = sorted(set(dates.tolist()))
    out = []
    for j in range(X.shape[1]):
        sg = []
        for d in ud:
            m = dates == d
            if m.sum() >= 8 and len(set(y[m].tolist())) > 1:
                r = spearmanr(X[m, j], y[m]).correlation
                if r is not None and not np.isnan(r):
                    sg.append(r)
        ok = (len(sg) >= 5 and abs(float(np.mean(sg))) >= 0.05
              and float((np.sign(sg) == np.sign(np.mean(sg))).mean()) >= 0.7)
        out.append(int(np.sign(np.mean(sg))) if ok else 0)
    return out


def rk(s):
    s = np.asarray(s, dtype=float)
    if s.size <= 1:
        return np.zeros_like(s)
    return np.argsort(np.argsort(s, kind="stable"), kind="stable").astype(float) / (s.size - 1)


def atomic_write(payload_bytes, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(payload_bytes)
    os.replace(tmp, path)


def build_groups(mono):
    mc = "(" + ",".join(str(int(c)) for c in mono) + ")"
    bag = [lgb.LGBMClassifier(n_estimators=550 + 20 * i, learning_rate=0.03,
                              num_leaves=63 if i % 2 == 0 else 95,
                              colsample_bytree=0.65 + 0.04 * i,
                              subsample=0.8, subsample_freq=1,
                              n_jobs=NJ, random_state=SEED + i, verbose=-1)
           for i in range(6)]
    monos = [xgb.XGBClassifier(n_estimators=460, learning_rate=0.033, max_depth=4,
                               min_child_weight=4, subsample=0.8, colsample_bytree=0.8,
                               reg_lambda=3.0, gamma=0.5, tree_method="hist",
                               monotone_constraints=mc, n_jobs=NJ,
                               random_state=SEED + 40 + i, eval_metric="logloss")
             for i in range(3)]
    return [("lgb_bag", bag, "base", 0.7),
            ("mono_xgb", monos, "base", 0.3)]

TRIM = False


def group_score(ests, X):
    P = np.vstack([e.predict_proba(X)[:, 1] for e in ests])
    if TRIM and P.shape[0] >= 4:
        R = np.vstack([rk(p) for p in P])
        R.sort(axis=0)
        return R[1:-1].mean(axis=0)
    return rk(P.mean(axis=0))


def fit_groups(views, yv, mask, mono):
    fitted = []
    for name, ests, view_key, w in build_groups(mono):
        fitted.append((name, [e.fit(views[view_key][mask], yv[mask]) for e in ests],
                       view_key, w))
    return fitted


def blend_groups(fitted, views, mask):
    out, total = None, 0.0
    for _name, ests, view_key, w in fitted:
        g = group_score(ests, views[view_key][mask])
        out = g * w if out is None else out + g * w
        total += float(w)
    return out / total

if __name__ == "__main__":
    os.makedirs(ART, exist_ok=True)
    t0 = time.time()
    ex = load_examples()
    if not ex:
        print("no training data found - check POKER44_TRAIN_DATA_DIR", file=sys.stderr)
        sys.exit(2)
    san = [sanitize(e.hands) for e in ex]
    y = np.asarray([e.label for e in ex], dtype=int)
    dates = np.asarray([e.source_date for e in ex])
    aug_chunks, aug_y, aug_dates = augment(san, y, dates)
    all_chunks = san + aug_chunks
    ally = np.concatenate([y, aug_y]) if len(aug_y) else y
    alldates = np.concatenate([dates, aug_dates]) if len(aug_dates) else dates
    is_real = np.zeros(len(all_chunks), dtype=bool)
    is_real[:len(san)] = True

    BASE, cols_base = mat(all_chunks, base_view)
    WIDE, cols_wide = mat(all_chunks, wide_view)
    VIEWS = {"base": BASE, "wide": WIDE}
    mono = mono_vector(BASE[is_real], y, dates)
    ud = sorted(set(dates.tolist()))
    print(f"perturb-poker-1: {len(y)} real + {len(aug_y)} aug chunks | "
          f"base{BASE.shape[1]} wide{WIDE.shape[1]} | {sum(1 for c in mono if c)} monotone | {len(ud)} dates ({time.time() - t0:.0f}s)", flush=True)

    oof = np.full(len(y), np.nan)
    for td in ud[-WF:]:
        tr = alldates < td
        te_real = dates == td
        te = np.zeros(len(all_chunks), dtype=bool)
        te[:len(san)] = te_real
        if tr.sum() < 60 or len(set(ally[tr].tolist())) < 2 or not te.any():
            continue
        tr_real = tr & is_real
        mono_tr = mono_vector(BASE[tr_real], ally[tr_real], alldates[tr_real])
        fitted = fit_groups(VIEWS, ally, tr, mono_tr)
        oof[te_real] = blend_groups(fitted, VIEWS, te)
        print(f"  wf {td} ({time.time() - t0:.0f}s)", flush=True)

    m = ~np.isnan(oof)
    if not m.any():
        print("walk-forward produced no scores; refusing to deploy blind", file=sys.stderr)
        sys.exit(3)
    cv_ap = float(average_precision_score(y[m], oof[m]))
    rew, res = reward(oof[m], y[m])
    deploy_t = fpr_target_threshold(oof[m][y[m] == 0], TARGET_FPR)
    print(f"WALK-FORWARD[{WF}d]: cv_ap={cv_ap:.4f} reward={rew:.4f} "
          f"recall@fpr={res['bot_recall']:.3f} fpr={res['fpr']:.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    fitted = fit_groups(VIEWS, ally, np.ones(len(all_chunks), dtype=bool), mono)
    ens = PT1Bag(fitted, cols_base, cols_wide, trim=TRIM)

    meta = {
        "model_name": "perturb-poker-1",
        "model_class": "PT1Bag",
        "family": "pt",
        "model": "Perturbation bag of six LightGBMs with jittered seeds, leaf counts and feature subsampling (colsample 0.65-0.85), rank-blended 70/30 with a 3-seed monotone XGBoost group.",
        "feature_version": "pt.v1",
        "trained_on": "sanitized (prepare_hand_for_miner; train == serve)",
        "deploy_threshold": float(deploy_t),
        "target_fpr": TARGET_FPR,
        "seed": SEED,
        "cv_ap": cv_ap,
        "cv_reward": float(rew),
        "cv_recall": float(res["bot_recall"]),
        "cv_fpr": float(res["fpr"]),
        "validation": f"walk-forward over the last {WF} dates (train past -> test next unseen date)",
        "reward_formula": "0.75*AP + 0.25*recall@fpr<=0.05 (official 2026-06-26)",
        "n_train_real": int(len(y)),
        "n_train_aug": int(len(aug_y)),
        "augmentation": {"pool_range": list(POOL_RANGE), "pool_per_date": POOL_PER_DATE,
                          "subset_range": list(SUBSET_RANGE) if SUBSET_RANGE else None,
                          "subset_per_date": SUBSET_PER_DATE},
        "trim": bool(TRIM),
        "groups": [(name, len(ests), view_key, w) for name, ests, view_key, w in build_groups([0])],
        "n_features_base": int(BASE.shape[1]),
        "n_features_wide": int(WIDE.shape[1]),
        "n_monotone": int(sum(1 for c in mono if c)),
        "n_dates": int(len(ud)),
        "benchmark_releases": sorted(set(dates.tolist())),
        "artifact": ARTIFACT,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write(pickle.dumps(ens), os.path.join(ART, ARTIFACT))
    atomic_write(json.dumps(meta, indent=2).encode("utf-8"),
                 os.path.join(ART, "meta.json"))
    print(f"saved {ARTIFACT} + meta.json | cv_ap={cv_ap:.4f} cv_reward={rew:.4f}", flush=True)
