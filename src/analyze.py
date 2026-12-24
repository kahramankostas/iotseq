"""Analysis of the saved predictions (no retraining).

Window-level metrics (mean +- std over 5 seeds), session-level metrics (majority vote
over all packets of a session), stratified session bootstrap CIs, paired bootstrap
comparisons, calibration (ECE, Brier, NLL, temperature scaling), IoTDevID-style
window voting, per-class results and figures.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

RES = os.path.join(C.ROOT, "results")
FIG = os.environ.get("FIG_DIR", os.path.join(C.ROOT, "paper", "figures"))
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
NB = int(os.environ.get("NB", "2000"))  # bootstrap replicates

FAMILY = {"D-Link": "D-Link", "Edimax": "Edimax", "Ednet": "Ednet", "Hue": "Hue",
          "TP-Link": "TP-Link", "WeMo": "WeMo", "SmarterCoffee": "Smarter", "iKettle2": "Smarter"}


def family(name):
    for k, v in FAMILY.items():
        if name.startswith(k):
            return v
    return name


# ─────────────────────────── loading ───────────────────────────

def load_run(name):
    out = []
    for s in SEEDS:
        p = os.path.join(C.RUNS, name, f"seed{s}.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p)
        out.append({k: z[k] for k in z.files})
    return out


def softmax(z, T=1.0):
    z = z.astype(np.float64) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ─────────────────────────── metrics ───────────────────────────

def metrics(y, p):
    return dict(acc=accuracy_score(y, p), bacc=balanced_accuracy_score(y, p),
                prec=precision_recall_fscore_support(y, p, average="macro", zero_division=0)[0],
                rec=precision_recall_fscore_support(y, p, average="macro", zero_division=0)[1],
                f1=f1_score(y, p, average="macro", zero_division=0),
                kappa=cohen_kappa_score(y, p))


def session_vote(sid, y, logits):
    """Majority vote of window predictions per session; ties broken by summed probability."""
    pred = logits.argmax(1)
    P = softmax(logits)
    df = pd.DataFrame({"sid": sid, "y": y, "pred": pred})
    ys, ps = [], []
    for s, g in df.groupby("sid"):
        cnt = np.bincount(g["pred"], minlength=logits.shape[1]).astype(float)
        cnt += 1e-6 * P[g.index].sum(0)
        ys.append(g["y"].iloc[0]); ps.append(cnt.argmax())
    return np.array(ys), np.array(ps)


def window_vote(sid_all, pos_all, logits, L):
    """IoTDevID-style: majority vote over the predictions of the last L packets of the session."""
    pred = logits.argmax(1)
    n, K = logits.shape
    onehot = np.zeros((n, K)); onehot[np.arange(n), pred] = 1
    cs = np.vstack([np.zeros((1, K)), onehot.cumsum(0)])
    start = np.arange(n) - np.minimum(pos_all, L - 1)
    counts = cs[np.arange(n) + 1] - cs[start]
    counts += 1e-6 * softmax(logits)  # tie-break
    return counts.argmax(1)


def summarize(name, split="test"):
    run = load_run(name)
    if run is None:
        return None
    rows = []
    for s, r in zip(SEEDS, run):
        y, lg, sid = r[f"{split}_y"], r[f"{split}_logits"], r[f"{split}_sid"]
        m = {f"w_{k}": v for k, v in metrics(y, lg.argmax(1)).items()}
        ys, ps = session_vote(sid, y, lg)
        m.update({f"s_{k}": v for k, v in metrics(ys, ps).items()})
        m["seed"] = s
        rows.append(m)
    return pd.DataFrame(rows)


def ms(df, col):
    return f"{df[col].mean():.3f} ± {df[col].std(ddof=1):.3f}"


# ─────────────────────────── bootstrap ───────────────────────────

def boot_index(sid, y, rng):
    """Stratified session bootstrap: resample sessions within each class."""
    sess = pd.DataFrame({"sid": sid, "y": y}).drop_duplicates("sid")
    members = pd.Series(np.arange(len(sid))).groupby(sid).apply(np.array).to_dict()
    reps = []
    for _ in range(NB):
        chosen = []
        for c, g in sess.groupby("y"):
            chosen.extend(rng.choice(g["sid"].values, len(g), replace=True))
        reps.append(chosen)
    return reps, members


def fast_macro_f1(y, p, K=27):
    """Identical to sklearn f1_score(average='macro', zero_division=0): mean over labels
    present in y or p of 2TP / (n_true + n_pred)."""
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    present = den > 0
    return (2 * tp[present] / den[present]).mean()


def boot_metric(run_preds, y, sid, reps, members, level="window"):
    """run_preds: list over seeds of predicted labels (window level).
    Returns bootstrap distribution of macro-F1 averaged over seeds."""
    out = np.empty(len(reps))
    y = np.asarray(y).astype(int)
    preds = [lg.argmax(1).astype(int) for lg in run_preds]
    if level == "session":
        # session-level predictions per seed
        sp = []
        for lg in run_preds:
            ys, ps = session_vote(sid, y, lg)
            sp.append(dict(zip(np.unique(sid), ps)))
        ysess = dict(zip(*np.unique(sid, return_index=True)))
        ysess = {k: y[v] for k, v in ysess.items()}
    for b, ch in enumerate(reps):
        vals = []
        if level == "window":
            idx = np.concatenate([members[c] for c in ch])
            for pr in preds:
                vals.append(fast_macro_f1(y[idx], pr[idx]))
        else:
            yc = np.array([ysess[c] for c in ch])
            for d in sp:
                vals.append(fast_macro_f1(yc, np.array([d[c] for c in ch])))
        out[b] = np.mean(vals)
    return out


# ─────────────────────────── calibration ───────────────────────────

def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e, rel = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
            rel.append((conf[m].mean(), acc[m].mean(), m.sum()))
    return e, rel


def brier(P, y):
    Y = np.zeros_like(P); Y[np.arange(len(y)), y] = 1
    return ((P - Y) ** 2).sum(1).mean()


def nll(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean()


def fit_temperature(lg, y):
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda t: nll(softmax(lg, t), y), bounds=(0.05, 20), method="bounded")
    return r.x
