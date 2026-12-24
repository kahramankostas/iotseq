"""Is the selected l* distinguishable from neighbouring lengths?
Paired stratified session bootstrap (same resamples as report.py, seed 0) of the tuned LSTM
at l* against l in {10, 12, 14, 16, 18}, window and session level, on validation and test.
Output: results/bootstrap_neighbours.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A


def main():
    Ls = json.load(open(os.path.join(A.RES, "selection.json")))["Lstar"]
    rows = []
    for split in ("val", "test"):
        ref = A.load_run(f"tuned_lstm_L{Ls}")
        y, sid = ref[0][f"{split}_y"].astype(int), ref[0][f"{split}_sid"].astype(int)
        reps, members = A.boot_index(sid, y, np.random.default_rng(0))
        dref = {lev: A.boot_metric([r[f"{split}_logits"] for r in ref], y, sid, reps, members, lev)
                for lev in ("window", "session")}
        for L in (10, 12, 14, 16, 18):
            run = A.load_run(f"tuned_lstm_L{L}")
            for lev in ("window", "session"):
                d = dref[lev] - A.boot_metric([r[f"{split}_logits"] for r in run], y, sid, reps, members, lev)
                rows.append(dict(split=split, L=L, level=lev, diff=d.mean(), lo=np.percentile(d, 2.5),
                                 hi=np.percentile(d, 97.5), p_le0=(d <= 0).mean()))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(A.RES, "bootstrap_neighbours.csv"), index=False)


if __name__ == "__main__":
    main()
