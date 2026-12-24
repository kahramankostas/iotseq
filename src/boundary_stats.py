"""Statistics for the revision: dataset sizes, sessions per class, hub-labelled packets,
and the number of windows that crossed session boundaries in the ORIGINAL protocol."""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results"); os.makedirs(OUT, exist_ok=True)
df = pd.read_parquet(os.path.join(ROOT, "data", "packets.parquet"))
# original concatenation order = order of the lists in pcap2csv.py
import importlib.util, sys
sys.path.insert(0, os.path.join(ROOT, "src"))
from extract_features import load_split_lists
import ast
src = open(os.path.join(ROOT, "pcap2csv.py"), encoding="utf-8").read()
order = {}
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("train","validation","test"):
        for i, f in enumerate(ast.literal_eval(node.value)):
            order[f.replace("captures_IoT-Sentinel/","").replace(".csv","")] = i
df["file_order"] = df["session"].map(order)
df = df.sort_values(["split","file_order","pkt_idx"]).reset_index(drop=True)

# sessions / packets per class and split
sess = df.groupby(["Label","split"])["session"].nunique().unstack()[["train","val","test"]]
pk = df.groupby(["Label","split"]).size().unstack()[["train","val","test"]]
hub = df.assign(hub=df.src_mac.isin(["1c:5f:2b:aa:fd:4e","00:17:88:24:76:ff"])).groupby("Label")["hub"].mean()
tab = pd.concat({"sessions": sess, "packets": pk}, axis=1)
tab["hub_mac_frac"] = hub
tab.to_csv(os.path.join(OUT, "dataset_table.csv"))
print(tab.to_string()); print(tab.sum(numeric_only=True))
print("sessions per class total:", df.groupby("Label")["session"].nunique().to_dict())

rows = []
for split in ["train","val","test"]:
    d = df[df.split == split]
    sid = pd.factorize(d["session"])[0]; lab = d["Label"].values
    n = len(d)
    for L in range(2, 21):
        # window ending at packet i covers i-L+1..i; crosses boundary if session changes
        start_sid = sid[:n-L+1]; end_sid = sid[L-1:]
        cross = start_sid != end_sid
        lab_s = lab[:n-L+1]; lab_e = lab[L-1:]
        rows.append(dict(split=split, L=L, windows=n-L+1, crossing=int(cross.sum()),
                         crossing_frac=cross.mean(), other_device=int((lab_s != lab_e).sum())))
        if split == "test" and L == 18:
            per = pd.DataFrame({"label": lab_e, "cross": cross}).groupby("label")["cross"].agg(["sum","count","mean"])
            per.to_csv(os.path.join(OUT, "boundary_crossing_test_L18_per_class.csv"))
            print(per.sort_values("mean", ascending=False).head(10))
b = pd.DataFrame(rows); b.to_csv(os.path.join(OUT, "boundary_crossing.csv"), index=False)
print(b[b.split=="test"].to_string())
# short sessions
ls = df.groupby(["Label","session"]).size()
print("session length per class (median/min):"); print(ls.groupby("Label").agg(["median","min","max"]).to_string())
