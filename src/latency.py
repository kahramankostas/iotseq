"""Re-measures CPU inference latency of the main models on an idle machine.

Latency does not depend on the trained weights, so the neural models are rebuilt from the
stored hyper-parameters. The tree models (one seed) are refitted with their selected
settings. All models: one window per call (batch = 1), CPU, median over 500 test windows;
neural models with torch default threads, tree models with n_jobs = 1 at prediction time.
Output: results/latency_idle.csv
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import run_trees as T

NN = ["tuned_lstm_L1", "tuned_lstm_L20", "tuned_lstm_L18", "fixed_lstm_L20", "fixed_lstm_uni_L20",
      "tuned_gru_L20", "tuned_cnn_L20", "tuned_mlpflat_L20", "tuned_mlp_L1"]
TREES = [("rf", 1), ("xgb", 1), ("rf", 20), ("xgb", 20)]


def main():
    data, _ = C.load_data()
    rows = []
    for n in NN:
        r = json.load(open(os.path.join(C.RUNS, n, "result.json")))
        job, hp = r["job"], r["hp"]
        m = C.build_model(job["arch"], len(C.FEATURE_COLS), 27, job["L"], hp)
        t = C.time_inference(m, data, job["L"])
        rows.append(dict(run=n, latency_ms=1e3 * t, n_params=sum(p.numel() for p in m.parameters())))
        print(rows[-1], flush=True)
    tr, te = data["train"], data["test"]
    rng = np.random.default_rng(0)
    idx = rng.choice(te.n, 500, replace=False)
    for model, L in TREES:
        name = f"trees_{model}_L1" if L == 1 else f"trees_{model}flat_L{L}"
        p = json.load(open(os.path.join(C.RUNS, name, "seed0.json")))["params"]
        Xtr = tr.raw if L == 1 else T.windows(tr, L)
        Xte = te.raw if L == 1 else T.windows(te, L)
        m = T.make(model, p, 0)
        m.fit(Xtr, tr.y, sample_weight=T.compute_sample_weight("balanced", tr.y))
        if model == "rf":
            m.set_params(n_jobs=1)
        else:
            m.set_params(n_jobs=1)
        times = []
        for i in idx:
            x = Xte[i:i + 1]
            t0 = time.perf_counter()
            for _ in range(10):
                m.predict_proba(x)
            times.append((time.perf_counter() - t0) / 10)
        rows.append(dict(run=name, latency_ms=1e3 * float(np.median(times)), n_params=np.nan))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(C.ROOT, "results", "latency_idle.csv"), index=False)


if __name__ == "__main__":
    main()
