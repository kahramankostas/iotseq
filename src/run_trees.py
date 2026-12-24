"""Non-sequential baselines on the same packets, features and session-disjoint split.

  * l=1 (single packet, as in IoTDevID): DT, RF, XGBoost; small grid on the validation
    set, then 5 seeds. Window voting over the last l packets (IoTDevID-style
    aggregation) is computed from the saved per-packet probabilities in analyze.py.
  * flattened windows (l x 25 features, right-aligned, NaN where the session has no
    earlier packet): RF and XGBoost with the l=1 settings -> "more information
    without a sequence model".
Outputs runs/trees_<model>_L<l>/seed<k>.npz in the same format as run_nn.py.
"""
import itertools
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SEEDS = [0, 1, 2, 3, 4]
NJ = int(os.environ.get("TREE_JOBS", "8"))


def windows(split, L):
    """Right-aligned flattened windows built inside sessions; raw (unscaled) features."""
    n, F = split.raw.shape
    ar = np.arange(L)
    i = np.arange(n)[:, None]
    src = i - L + 1 + ar[None, :]
    valid = ar[None, :] >= (L - np.minimum(split.pos + 1, L))[:, None]
    Xp = np.vstack([split.raw, np.full((1, F), np.nan, np.float32)])
    src = np.where(valid, src, n)
    return Xp[src].reshape(n, L * F)


def make(model, p, seed):
    if model == "dt":
        return DecisionTreeClassifier(random_state=seed, **p)
    if model == "rf":
        return RandomForestClassifier(n_jobs=NJ, random_state=seed, **p)
    if model == "xgb":
        return XGBClassifier(tree_method="hist", n_jobs=NJ, random_state=seed,
                             eval_metric="mlogloss", **p)


GRID = {
    "dt": [dict(max_depth=d, min_samples_leaf=m) for d in (None, 20, 10) for m in (1, 5)],
    "rf": [dict(n_estimators=300, max_features=f, min_samples_leaf=m)
           for f in ("sqrt", 0.5) for m in (1, 3)],
    "xgb": [dict(n_estimators=300, max_depth=d, learning_rate=lr, subsample=0.8,
                 colsample_bytree=0.8) for d in (6, 10) for lr in (0.05, 0.2)],
}


def fit_eval(model, p, seed, Xtr, ytr, Xva, yva, Xte):
    sw = compute_sample_weight("balanced", ytr)
    m = make(model, p, seed)
    m.fit(Xtr, ytr, sample_weight=sw)
    pv, pt = m.predict_proba(Xva), m.predict_proba(Xte)
    return m, pv, pt, f1_score(yva, pv.argmax(1), average="macro")


def save(name, seed, pv, pt, data, extra):
    out = os.path.join(C.RUNS, name)
    os.makedirs(out, exist_ok=True)
    d = {}
    for s, p in (("val", pv), ("test", pt)):
        sp = data[s]
        d[f"{s}_logits"] = np.log(np.clip(p, 1e-7, 1)).astype(np.float16)
        d[f"{s}_idx"] = np.arange(sp.n, dtype=np.int32)
        d[f"{s}_y"] = sp.y.astype(np.int16)
        d[f"{s}_sid"] = sp.sid.astype(np.int16)
    np.savez_compressed(os.path.join(out, f"seed{seed}.npz"), **d)
    json.dump(extra, open(os.path.join(out, f"seed{seed}.json"), "w"))


def main():
    data, le = C.load_data()
    tr, va, te = data["train"], data["val"], data["test"]
    best = {}
    # l = 1 ------------------------------------------------------------
    for model in ("dt", "rf", "xgb"):
        name = f"trees_{model}_L1"
        gpath = os.path.join(C.RUNS, name, "grid.json")
        if os.path.exists(gpath):
            best[model] = json.load(open(gpath))["best"]
        else:
            scores = []
            for p in GRID[model]:
                _, _, _, f1 = fit_eval(model, p, 0, tr.raw, tr.y, va.raw, va.y, te.raw)
                scores.append((f1, p)); print(model, p, round(f1, 4), flush=True)
            best[model] = max(scores, key=lambda t: t[0])[1]
            os.makedirs(os.path.dirname(gpath), exist_ok=True)
            json.dump(dict(best=best[model], grid=[(f, p) for f, p in scores]), open(gpath, "w"))
        for s in SEEDS:
            if os.path.exists(os.path.join(C.RUNS, name, f"seed{s}.npz")):
                continue
            t0 = time.time()
            m, pv, pt, f1 = fit_eval(model, best[model], s, tr.raw, tr.y, va.raw, va.y, te.raw)
            # latency per packet, batch=1
            t1 = time.perf_counter()
            for i in range(200):
                m.predict_proba(te.raw[i:i + 1])
            lat = (time.perf_counter() - t1) / 200
            save(name, s, pv, pt, data, dict(val_f1=f1, params=best[model], seconds=time.time() - t0,
                                             cpu_latency_s=lat))
            print(name, s, round(f1, 4), flush=True)
    # flattened windows ---------------------------------------------------
    for L in [2, 4, 6, 10, 14, 18, 20]:
        Xtr, Xva, Xte = windows(tr, L), windows(va, L), windows(te, L)
        for model in ("rf", "xgb"):
            name = f"trees_{model}flat_L{L}"
            for s in SEEDS:
                if os.path.exists(os.path.join(C.RUNS, name, f"seed{s}.npz")):
                    continue
                t0 = time.time()
                m, pv, pt, f1 = fit_eval(model, best[model], s, Xtr, tr.y, Xva, va.y, Xte)
                save(name, s, pv, pt, data, dict(val_f1=f1, params=best[model], seconds=time.time() - t0))
                print(name, s, round(f1, 4), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
