"""Builds all tables/figures of the revision from the saved predictions (python report.py)."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from analyze import (FIG, RES, SEEDS, boot_index, boot_metric, brier, ece, family, fit_temperature,
                     load_run, metrics, nll, session_vote, softmax, summarize, window_vote)


def all_runs():
    names = sorted(d for d in os.listdir(C.RUNS) if not d.startswith("_"))
    return [n for n in names if all(os.path.exists(os.path.join(C.RUNS, n, f"seed{s}.npz")) for s in SEEDS)]


def L_of(name):
    return int(name.split("_L")[-1])


def main():
    data, le = C.load_data()
    names = le.classes_
    runs = all_runs()
    print(len(runs), "complete runs")
    # 1) summary of every run -------------------------------------------------
    rows = []
    for n in runs:
        for split in ("val", "test"):
            df = summarize(n, split)
            r = dict(run=n, split=split)
            for c in df.columns:
                if c != "seed":
                    r[c + "_mean"] = df[c].mean(); r[c + "_std"] = df[c].std(ddof=1)
            rows.append(r)
    S = pd.DataFrame(rows)
    # IoTDevID-style window voting on top of l=1 per-packet classifiers
    vote_rows = []
    for base in [n for n in runs if n.endswith("_L1")]:
        run = load_run(base)
        for split in ("val", "test"):
            sp = data[split]
            for L in range(2, 21):
                vals, svals = [], []
                for r in run:
                    pred = window_vote(r[f"{split}_sid"], sp.pos[r[f"{split}_idx"]], r[f"{split}_logits"], L)
                    vals.append(metrics(r[f"{split}_y"], pred))
                    lg = np.full(r[f"{split}_logits"].shape, -10.0); lg[np.arange(len(pred)), pred] = 0
                    ys, ps = session_vote(r[f"{split}_sid"], r[f"{split}_y"], lg)
                    svals.append(metrics(ys, ps))
                v, sv = pd.DataFrame(vals), pd.DataFrame(svals)
                d = dict(run=f"vote_{base}_L{L}", split=split)
                for c in v.columns:
                    d[f"w_{c}_mean"] = v[c].mean(); d[f"w_{c}_std"] = v[c].std(ddof=1)
                    d[f"s_{c}_mean"] = sv[c].mean(); d[f"s_{c}_std"] = sv[c].std(ddof=1)
                vote_rows.append(d)
    S = pd.concat([S, pd.DataFrame(vote_rows)], ignore_index=True)
    S.to_csv(os.path.join(RES, "all_runs_summary.csv"), index=False)

    def get(run, split, col="w_f1"):
        r = S[(S.run == run) & (S.split == split)]
        if not len(r) or col + "_mean" not in r:
            return (np.nan, np.nan)
        return (r[col + "_mean"].iloc[0], r[col + "_std"].iloc[0])

    # 2) selection of l* on validation (tuned LSTM, mean over seeds) -----------
    tuned = sorted([n for n in runs if n.startswith("tuned_lstm_L")], key=L_of)
    val_curve = pd.DataFrame([(L_of(n),) + get(n, "val") + get(n, "test") for n in tuned],
                             columns=["L", "val_f1", "val_std", "test_f1", "test_std"])
    val_curve.to_csv(os.path.join(RES, "tuned_lstm_curve.csv"), index=False)
    Lstar = int(val_curve.loc[val_curve.val_f1.idxmax(), "L"])
    best = f"tuned_lstm_L{Lstar}"
    json.dump(dict(Lstar=Lstar), open(os.path.join(RES, "selection.json"), "w"))
    print("selected l* =", Lstar)

    # 3) sweep table ------------------------------------------------------------
    fams = {"tuned_lstm": "LSTM (tuned)", "fixed_lstm": "LSTM (fixed)", "fixed_lstm_shuffled": "LSTM shuffled",
            "fixed_lstm_uni": "LSTM uni (fixed)", "tuned_gru": "GRU", "tuned_cnn": "1D-CNN",
            "tuned_mlpflat": "MLP (flat window)", "trees_rfflat": "RF (flat window)",
            "trees_xgbflat": "XGB (flat window)", "vote_trees_rf_L1": "RF + vote", "vote_trees_xgb_L1": "XGB + vote",
            "vote_trees_dt_L1": "DT + vote"}
    sweep = []
    for pre, lab in fams.items():
        for L in range(1, 21):
            n = f"{pre}_L{L}"
            for split in ("val", "test"):
                m, s = get(n, split)
                if not np.isnan(m):
                    ms_, ss_ = get(n, split, "s_f1")
                    sweep.append(dict(model=lab, L=L, split=split, f1=m, f1_std=s, sess_f1=ms_, sess_f1_std=ss_,
                                      acc=get(n, split, "w_acc")[0]))
    SW = pd.DataFrame(sweep); SW.to_csv(os.path.join(RES, "sweep.csv"), index=False)

    # 4) HPO summary ------------------------------------------------------------
    hrows = []
    for n in [r for r in runs if r.startswith("tuned_")]:
        h = json.load(open(os.path.join(C.RUNS, n, "hpo.json")))
        sd = json.load(open(os.path.join(C.RUNS, n, "result.json")))["seeds"]
        hrows.append(dict(run=n, L=L_of(n), **h["best_params"], hpo_best=h["best_value"],
                          pruned=sum(t["state"].endswith("PRUNED") for t in h["trials"]),
                          hpo_minutes=h["seconds"] / 60,
                          n_params=sd["0"]["n_params"],
                          latency_ms=1000 * (sd["0"]["cpu_latency_s"] or np.nan),
                          best_epochs=",".join(str(sd[k]["best_epoch"] + 1) for k in sd),
                          val_f1=get(n, "val")[0], val_std=get(n, "val")[1],
                          test_f1=get(n, "test")[0], test_std=get(n, "test")[1]))
    H = pd.DataFrame(hrows).sort_values(["run"]); H.to_csv(os.path.join(RES, "hpo_summary.csv"), index=False)
    lat = []
    for n in runs:
        p = os.path.join(C.RUNS, n, "result.json")
        if os.path.exists(p):
            sd = json.load(open(p))["seeds"]["0"]
            lat.append(dict(run=n, n_params=sd["n_params"], latency_ms=1000 * (sd["cpu_latency_s"] or np.nan)))
    pd.DataFrame(lat).to_csv(os.path.join(RES, "latency.csv"), index=False)

    # 5) bootstrap on the test set ---------------------------------------------
    rng = np.random.default_rng(0)
    te = data["test"]
    ref = load_run(best)
    y, sid = ref[0]["test_y"].astype(int), ref[0]["test_sid"].astype(int)
    reps, members = boot_index(sid, y, rng)
    comps = {"best": best, "lstm_L1": "tuned_lstm_L1", "mlp_L1": "tuned_mlp_L1", "rf_L1": "trees_rf_L1",
             "xgb_L1": "trees_xgb_L1", "dt_L1": "trees_dt_L1",
             "shuffled": f"fixed_lstm_shuffled_L{Lstar}", "fixed": f"fixed_lstm_L{Lstar}",
             "gru": f"tuned_gru_L{Lstar}", "cnn": f"tuned_cnn_L{Lstar}",
             "rfflat": f"trees_rfflat_L{Lstar}", "xgbflat": f"trees_xgbflat_L{Lstar}",
             "mlpflat": f"tuned_mlpflat_L{Lstar}"}
    dist = {}
    for k, n in comps.items():
        run = load_run(n)
        if run is None:
            continue
        assert all((r["test_idx"] == ref[0]["test_idx"]).all() for r in run)
        lgs = [r["test_logits"] for r in run]
        dist[(k, "window")] = boot_metric(lgs, y, sid, reps, members, "window")
        dist[(k, "session")] = boot_metric(lgs, y, sid, reps, members, "session")
    for k, n in (("rf_vote", "trees_rf_L1"), ("xgb_vote", "trees_xgb_L1"), ("dt_vote", "trees_dt_L1")):
        run = load_run(n)
        if run is None:
            continue
        lgs = []
        for r in run:
            pred = window_vote(r["test_sid"], te.pos[r["test_idx"]], r["test_logits"], Lstar)
            lg = np.full(r["test_logits"].shape, -10.0); lg[np.arange(len(pred)), pred] = 0
            lgs.append(lg)
        dist[(k, "window")] = boot_metric(lgs, y, sid, reps, members, "window")
        dist[(k, "session")] = boot_metric(lgs, y, sid, reps, members, "session")
        comps[k] = f"vote_{n}_L{Lstar}"
    brow = []
    for (k, lev), d in dist.items():
        r = dict(model=k, run=comps.get(k, k), level=lev, mean=d.mean(), lo=np.percentile(d, 2.5),
                 hi=np.percentile(d, 97.5))
        if k != "best":
            diff = dist[("best", lev)] - d
            r.update(diff=diff.mean(), diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5),
                     p_le0=(diff <= 0).mean())
        brow.append(r)
    B = pd.DataFrame(brow); B.to_csv(os.path.join(RES, "bootstrap_test.csv"), index=False)
    print(B.to_string())

    # 6) calibration of the selected model --------------------------------------
    crow, rel_all = [], {}
    for s, r in zip(SEEDS, ref):
        T = fit_temperature(r["val_logits"], r["val_y"].astype(int))
        yt = r["test_y"].astype(int)
        for tag, t in (("raw", 1.0), ("temp", T)):
            P = softmax(r["test_logits"], t)
            e, rel = ece(P, yt)
            crow.append(dict(seed=s, kind=tag, T=t, ece=e, brier=brier(P, yt), nll=nll(P, yt),
                             f1=f1_score(yt, P.argmax(1), average="macro")))
            if s == 0:
                rel_all[tag] = rel
    CAL = pd.DataFrame(crow); CAL.to_csv(os.path.join(RES, "calibration.csv"), index=False)
    print(CAL.groupby("kind").agg(["mean", "std"]).T)
    r = ref[0]; T = CAL[(CAL.seed == 0) & (CAL.kind == "temp")]["T"].iloc[0]
    P = softmax(r["test_logits"], T); conf = P.max(1); corr = P.argmax(1) == r["test_y"]
    thr = pd.DataFrame([dict(thr=t, coverage=(conf >= t).mean(), acc_kept=corr[conf >= t].mean(),
                             acc_rejected=corr[conf < t].mean() if (conf < t).any() else np.nan)
                        for t in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95)])
    thr.to_csv(os.path.join(RES, "confidence_threshold.csv"), index=False)
    print(thr)

    # 7) per-class results and confusion of the selected model ------------------
    K = len(names)
    pcs, cms, srec = [], [], []
    for r in ref:
        p, rr, f, sup = precision_recall_fscore_support(r["test_y"], r["test_logits"].argmax(1),
                                                         labels=range(K), zero_division=0)
        pcs.append(np.vstack([p, rr, f]))
        cms.append(confusion_matrix(r["test_y"], r["test_logits"].argmax(1), labels=range(K)))
        ys, ps = session_vote(r["test_sid"], r["test_y"], r["test_logits"])
        srec.append([(ps[ys == c] == c).sum() for c in range(K)])
    pcs = np.array(pcs)
    nsess = np.bincount(pd.DataFrame({"s": ref[0]["test_sid"], "y": ref[0]["test_y"]}).drop_duplicates("s")["y"],
                        minlength=K)
    PC = pd.DataFrame(dict(device=names, prec=pcs[:, 0].mean(0), rec=pcs[:, 1].mean(0), f1=pcs[:, 2].mean(0),
                           f1_std=pcs[:, 2].std(0, ddof=1), support=sup,
                           sess_correct=np.array(srec).mean(0), sessions=nsess))
    PC.to_csv(os.path.join(RES, "per_class_best.csv"), index=False)
    cm = np.mean(cms, 0); cmn = cm / cm.sum(1, keepdims=True)
    pd.DataFrame(cmn, index=names, columns=names).to_csv(os.path.join(RES, "cm_norm_best.csv"))
    fam = np.array([family(n) for n in names])
    off = cm.copy(); np.fill_diagonal(off, 0)
    same = sum(off[i, j] for i in range(K) for j in range(K) if fam[i] == fam[j])
    dl = [i for i, n in enumerate(names) if n in ("D-LinkSensor", "D-LinkSiren", "D-LinkSwitch", "D-LinkWaterSensor")]
    err = dict(total_errors=float(off.sum()), same_family_frac=float(same / off.sum()),
               dlink4_frac=float(off[dl].sum() / off.sum()),
               pairs={f"{names[i]}->{names[j]}": round(float(cmn[i, j]), 3) for i in range(K)
                      for j in range(K) if i != j and cmn[i, j] >= 0.10})
    json.dump(err, open(os.path.join(RES, "error_analysis.json"), "w"), indent=1)
    print(err)

    # 8) original vs corrected protocol at l = 18 --------------------------------
    orow = []
    sm = [list(names).index("SmarterCoffee"), list(names).index("iKettle2")]
    for n in [r for r in runs if r.startswith("orig_")]:
        f = [f1_score(r["test_y"], r["test_logits"].argmax(1), labels=sm, average=None, zero_division=0)
             for r in load_run(n)]
        for split in ("val", "test"):
            orow.append(dict(run=n, split=split, f1=get(n, split)[0], f1_std=get(n, split)[1],
                             acc=get(n, split, "w_acc")[0], acc_std=get(n, split, "w_acc")[1],
                             sess_f1=get(n, split, "s_f1")[0], sess_f1_std=get(n, split, "s_f1")[1],
                             smarter_f1_test=np.mean(f)))
    pd.DataFrame(orow).to_csv(os.path.join(RES, "original_vs_corrected.csv"), index=False)

    # 9) main comparison table -----------------------------------------------------
    trows = []
    for lab, n in [("LSTM, tuned, l*", best), ("LSTM, tuned, l=1", "tuned_lstm_L1"), ("MLP, l=1", "tuned_mlp_L1"),
                   ("DT, l=1", "trees_dt_L1"), ("RF, l=1", "trees_rf_L1"), ("XGBoost, l=1", "trees_xgb_L1"),
                   ("DT + vote over l*", f"vote_trees_dt_L1_L{Lstar}"),
                   ("RF + vote over l*", f"vote_trees_rf_L1_L{Lstar}"),
                   ("XGB + vote over l*", f"vote_trees_xgb_L1_L{Lstar}"),
                   ("RF, flat window l*", f"trees_rfflat_L{Lstar}"), ("XGB, flat window l*", f"trees_xgbflat_L{Lstar}"),
                   ("MLP, flat window l*", f"tuned_mlpflat_L{Lstar}"), ("1D-CNN, l*", f"tuned_cnn_L{Lstar}"),
                   ("GRU, l*", f"tuned_gru_L{Lstar}"), ("LSTM fixed, l*", f"fixed_lstm_L{Lstar}"),
                   ("LSTM fixed uni, l*", f"fixed_lstm_uni_L{Lstar}"),
                   ("LSTM fixed, shuffled, l*", f"fixed_lstm_shuffled_L{Lstar}")]:
        r = dict(model=lab, run=n)
        for split in ("val", "test"):
            for c in ("w_acc", "w_bacc", "w_f1", "w_kappa", "s_acc", "s_bacc", "s_f1"):
                m, s = get(n, split, c)
                r[f"{split}_{c}"] = m; r[f"{split}_{c}_std"] = s
        trows.append(r)
    pd.DataFrame(trows).to_csv(os.path.join(RES, "main_table.csv"), index=False)

    figures(SW, Lstar, rel_all, cmn, names, S)


def short(n):
    m = {"D-LinkCam": "DL-Cam", "D-LinkDayCam": "DL-DayCam", "D-LinkDoorSensor": "DL-Door",
         "D-LinkHomeHub": "DL-Hub", "D-LinkSensor": "DL-Sensor", "D-LinkSiren": "DL-Siren",
         "D-LinkSwitch": "DL-Switch", "D-LinkWaterSensor": "DL-Water", "EdimaxCam": "Edi-Cam",
         "EdimaxPlug1101W": "Edi-1101W", "EdimaxPlug2101W": "Edi-2101W", "EdnetCam": "Ednet-Cam",
         "EdnetGateway": "Ednet-GW", "HomeMaticPlug": "HomeMatic", "MAXGateway": "MAX!-GW",
         "SmarterCoffee": "SmCoffee", "TP-LinkPlugHS100": "TP-HS100", "TP-LinkPlugHS110": "TP-HS110",
         "WeMoInsightSwitch": "WeMoInsight"}
    return m.get(n, n)


def figures(SW, Lstar, rel_all, cmn, names, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    styles = [("LSTM (tuned)", "C0", "o", 0), ("LSTM (fixed)", "C1", "s", 0), ("LSTM shuffled", "C3", "x", 0), ("LSTM uni (fixed)", "C9", "<", 0),
              ("LSTM (tuned)", "C0", "o", 1), ("GRU", "C2", "^", 1), ("1D-CNN", "C4", "v", 1),
              ("MLP (flat window)", "C5", "d", 1), ("RF (flat window)", "C6", "P", 1),
              ("XGB (flat window)", "C7", "*", 1), ("RF + vote", "C8", ".", 1)]
    for lab, c, mk, a in styles:
        d = SW[(SW.model == lab) & (SW.split == "val")].sort_values("L")
        if len(d):
            ax[a].errorbar(d.L, d.f1, yerr=d.f1_std, color=c, marker=mk, ms=3, lw=1, capsize=1.5, label=lab)
    for a in ax:
        for lab, n, ls in (("RF, $\\ell$=1", "trees_rf_L1", ":"), ("MLP, $\\ell$=1", "tuned_mlp_L1", "--")):
            r = S[(S.run == n) & (S.split == "val")]
            if len(r):
                a.axhline(r.w_f1_mean.iloc[0], color="gray", ls=ls, lw=0.8, label=lab)
        a.set_xlabel("sequence length $\\ell$"); a.grid(alpha=0.3); a.legend(fontsize=5.5, loc="lower right", ncol=2)
        a.set_xticks(range(1, 21, 2))
    ax[0].set_ylabel("validation macro-F1 (mean $\\pm$ sd, 5 seeds)")
    ax[0].set_title("(a) LSTM variants"); ax[1].set_title("(b) other models")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "rev_sweep.pdf")); plt.close()

    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    for tag, c in (("raw", "C3"), ("temp", "C0")):
        rel = np.array(rel_all[tag])
        ax.plot(rel[:, 0], rel[:, 1], marker="o", ms=3, color=c,
                label={"raw": "uncalibrated", "temp": "temperature-scaled"}[tag])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "rev_reliability.pdf")); plt.close()

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    sn = [short(n) for n in names]
    ax.set_xticks(range(len(sn))); ax.set_xticklabels(sn, rotation=90, fontsize=6)
    ax.set_yticks(range(len(sn))); ax.set_yticklabels(sn, fontsize=6)
    for i in range(len(sn)):
        for j in range(len(sn)):
            if cmn[i, j] >= 0.05:
                t = "1" if cmn[i, j] > 0.995 else f"{cmn[i, j]:.2f}"[1:]
                ax.text(j, i, t, ha="center", va="center", fontsize=4.5,
                        color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.colorbar(im, fraction=0.04); plt.tight_layout(); plt.savefig(os.path.join(FIG, "rev_cm.pdf")); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k, L in enumerate(sorted(set([1, 6, 12, Lstar]))):
        p = os.path.join(C.RUNS, f"tuned_lstm_L{L}", "result.json")
        if not os.path.exists(p):
            continue
        h = json.load(open(p))["seeds"]["0"]
        e = np.arange(1, len(h["hist"]["train_loss"]) + 1)
        ax[0].plot(e, h["hist"]["train_loss"], color=f"C{k}", lw=1, label=f"$\\ell$={L}")
        ax[0].plot(e, h["hist"]["val_loss"], color=f"C{k}", lw=1, ls="--")
        ax[1].plot(e, h["hist"]["val_f1"], color=f"C{k}", lw=1, label=f"$\\ell$={L}")
        ax[1].plot(h["best_epoch"] + 1, h["val_f1"], "o", color=f"C{k}", ms=4)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("class-weighted CE loss"); ax[0].legend(fontsize=6)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation macro-F1"); ax[1].legend(fontsize=6)
    for a, t in zip(ax, ("(a)", "(b)")):
        a.grid(alpha=.3); a.set_title(t)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "rev_learning_curves.pdf")); plt.close()


if __name__ == "__main__":
    main()
