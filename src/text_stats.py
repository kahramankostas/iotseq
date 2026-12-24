"""Numbers quoted in the text of the manuscript that come directly from the packet table.

  * time needed to collect l packets (all sessions)  -> results/collection_delay.csv
  * share of test windows in which the destination-address counter changes
  * share of the HueSwitch and HueBridge packets in the test set
  * overlap of the feature vectors of iKettle2 and SmarterCoffee
  * features that are constant in this dataset
Needs only data/packets.parquet (no GPU, no trained models).
"""
import os

import numpy as np
import pandas as pd

from extract_features import DATA, FEATURE_COLS, ROOT

RES = os.path.join(ROOT, "results")


def main():
    df = pd.read_parquet(os.path.join(DATA, "packets.parquet")).sort_values(["session", "pkt_idx"])

    # time between the first and the last packet of a full window, all sessions
    ts = [g.values for _, g in df.groupby("session")["ts"]]
    rows = []
    for L in (2, 6, 12, 18, 20):
        d = np.concatenate([t[L - 1:] - t[:len(t) - L + 1] for t in ts if len(t) >= L])
        rows.append(dict(L=L, median_s=np.median(d), p90_s=np.percentile(d, 90)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, "collection_delay.csv"), index=False)
    print(out.to_string(index=False))

    te = df[df.split == "test"]
    L, changed = 20, 0
    for _, g in te.groupby("session")["IP_add_count"]:
        c = g.values  # the counter never decreases inside a session
        changed += sum(c[i] != c[max(0, i - L + 1)] for i in range(len(c)))
    print(f"destination-address counter changes in {100 * changed / len(te):.1f} % of the test windows (l = {L})")

    print(f"HueSwitch + HueBridge: {100 * te.Label.isin(['HueSwitch', 'HueBridge']).mean():.1f} % of the test packets")

    vec = {d: set(map(tuple, df.loc[df.Label == d, FEATURE_COLS].round(6).values))
           for d in ("iKettle2", "SmarterCoffee")}
    print(f"iKettle2: {len(vec['iKettle2'])} different feature vectors, "
          f"{len(vec['iKettle2'] - vec['SmarterCoffee'])} of them not found in SmarterCoffee")

    print("constant features:", [c for c in FEATURE_COLS if df[c].nunique() == 1])


if __name__ == "__main__":
    main()
