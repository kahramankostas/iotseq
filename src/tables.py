"""Writes LaTeX tables and number macros for the revised manuscript from results/*.csv.
Output: paper/generated/*.tex (override with TEX_DIR)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")
OUT = os.environ.get("TEX_DIR", os.path.join(os.path.dirname(HERE), "paper", "generated"))
os.makedirs(OUT, exist_ok=True)


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}"


def pm(m, s, d=3):
    if pd.isna(m):
        return "--"
    return f"{m:.{d}f}" + ("" if pd.isna(s) else f"$\\pm${s:.{d}f}")


def signed(x):
    """Signed number with a true minus sign in LaTeX."""
    return f"{x:+.3f}".replace("-", "$-$")


def w(name, s):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(s)


def main():
    macros = {}
    sel = json.load(open(os.path.join(RES, "selection.json")))
    Ls = sel["Lstar"]; macros["Lstar"] = str(Ls)

    # dataset table ------------------------------------------------------------
    df = pd.read_parquet(os.path.join(os.path.dirname(HERE), "data", "packets.parquet"))
    sess = df.groupby(["Label", "split"])["session"].nunique().unstack()
    pk = df.groupby(["Label", "split"]).size().unstack()
    med = df.groupby(["Label", "session"]).size().groupby("Label").median()
    hub = df.src_mac.isin(["1c:5f:2b:aa:fd:4e", "00:17:88:24:76:ff"]).groupby(df.Label).mean()
    rows = []
    check = "$\\checkmark$"
    for dev in sess.index:
        ss = "/".join(str(int(sess.loc[dev, s])) for s in ("train", "val", "test"))
        pp = "/".join(f"{int(pk.loc[dev, s]):,}" for s in ("train", "val", "test"))
        hb = check if hub[dev] > 0.5 else ""
        rows.append(f"{dev} & {ss} & {pp} & {med[dev]:.0f} & {hb} \\\\".replace(",", "{,}"))
    rows.append("\\midrule Total & " + "/".join(str(int(sess[s].sum())) for s in ("train", "val", "test")) + " & " +
                "/".join(f"{int(pk[s].sum()):,}".replace(",", "{,}") for s in ("train", "val", "test")) + " & & \\\\")
    w("tab_dataset.tex", "\n".join(rows))
    macros["nPackets"] = f"{len(df):,}".replace(",", "{,}")
    macros["nSessions"] = str(df.session.nunique())
    n_test = int(pk["test"].sum())  # test windows = test packets (one window per packet)
    macros["nTestWin"] = f"{n_test:,}".replace(",", "{,}")

    # boundary crossing -----------------------------------------------------------
    B = pd.read_csv(os.path.join(RES, "boundary_crossing.csv"))
    b18 = B[(B.split == "test") & (B.L == 18)].iloc[0]
    macros.update(crossN=f"{int(b18.crossing):,}".replace(",", "{,}"), crossPct=f"{100*b18.crossing_frac:.1f}",
                  crossOther=f"{int(b18.other_device)}", testWinOrig=f"{int(b18.windows):,}".replace(",", "{,}"))
    btr = B[(B.split == "train") & (B.L == 18)].iloc[0]
    macros["crossTrainPct"] = f"{100*btr.crossing_frac:.1f}"

    # tuned LSTM sweep + HPO --------------------------------------------------------
    H = pd.read_csv(os.path.join(RES, "hpo_summary.csv"))
    SW = pd.read_csv(os.path.join(RES, "sweep.csv"))
    h = H[H.run.str.startswith("tuned_lstm_")].sort_values("L")
    fx = SW[(SW.model == "LSTM (fixed)") & (SW.split == "val")].set_index("L")
    rows = []
    for _, r in h.iterrows():
        L = int(r.L)
        fixed = pm(fx.loc[L, "f1"], fx.loc[L, "f1_std"]) if L in fx.index else "--"
        b = "\\textbf{" if L == Ls else ""
        e = "}" if L == Ls else ""
        rows.append(f"{b}{L}{e} & {b}{pm(r.val_f1, r.val_std)}{e} & {fixed} & {'B' if r.bidirectional else 'U'} & "
                    f"{int(r.num_layers)} & {int(r.hidden_size)} & {1000*r.lr:.2f} & {int(r.pruned)} \\\\")
    w("tab_sweep.tex", "\n".join(rows))
    macros["nBi"] = str(int(h.bidirectional.sum())); macros["nSweep"] = str(len(h))
    best = h[h.L == Ls].iloc[0]
    macros.update(bestDir="bidirectional" if best.bidirectional else "unidirectional",
                  bestLayers=str(int(best.num_layers)), bestHidden=str(int(best.hidden_size)),
                  bestParams=f"{int(best.n_params):,}".replace(",", "{,}"), bestLatency=f"{best.latency_ms:.2f}",
                  bestValFone=f"{best.val_f1:.3f}", bestValFoneStd=f"{best.val_std:.3f}")

    # main comparison table ------------------------------------------------------------
    M = pd.read_csv(os.path.join(RES, "main_table.csv"))
    rows = []
    groups = {"LSTM, tuned, l*": "seq", "LSTM, tuned, l=1": "l1", "MLP, l=1": "l1", "DT, l=1": "l1", "RF, l=1": "l1",
              "XGBoost, l=1": "l1"}
    last_group = None
    for _, r in M.iterrows():
        lab = r.model.replace("l=1", "$\\ell=1$").replace("l*", f"$\\ell={Ls}$")
        rows.append(f"{lab} & {pm(r.val_w_f1, r.val_w_f1_std)} & {pm(r.test_w_acc, r.test_w_acc_std)} & "
                    f"{pm(r.test_w_f1, r.test_w_f1_std)} & {pm(r.test_s_acc, r.test_s_acc_std)} & "
                    f"{pm(r.test_s_f1, r.test_s_f1_std)} \\\\")
    w("tab_main.tex", "\n".join(rows))
    mb = M[M.model == "LSTM, tuned, l*"].iloc[0]
    for k in ("w_acc", "w_bacc", "w_f1", "w_kappa", "s_acc", "s_bacc", "s_f1"):
        macros["best" + k.replace("_", "")] = f"{mb['test_'+k]:.3f}"
        macros["best" + k.replace("_", "") + "Std"] = f"{mb['test_'+k+'_std']:.3f}"
    keys = {"LSTM, tuned, l=1": "lstmone", "MLP, l=1": "mlpone", "DT, l=1": "dtone", "RF, l=1": "rfone",
            "XGBoost, l=1": "xgbone", "DT + vote over l*": "dtvote", "RF + vote over l*": "rfvote",
            "XGB + vote over l*": "xgbvote", "RF, flat window l*": "rfflat", "XGB, flat window l*": "xgbflat",
            "MLP, flat window l*": "mlpflat", "1D-CNN, l*": "cnn", "GRU, l*": "gru", "LSTM fixed, l*": "fixed",
            "LSTM fixed uni, l*": "uni", "LSTM fixed, shuffled, l*": "shuf"}
    for _, r in M.iterrows():
        if r.model in keys:
            for c in ("val_w_f1", "test_w_f1", "test_s_f1", "test_w_acc", "test_s_acc"):
                macros[keys[r.model] + c.replace("_", "")] = f3(r[c])

    # order / direction ablation across l (fixed configuration) -------------------------
    rows = []
    for L in sorted(set(SW[SW.model == "LSTM shuffled"].L)):
        cells = [str(L)]
        for mdl in ("LSTM (fixed)", "LSTM shuffled", "LSTM uni (fixed)"):
            for sp in ("val", "test"):
                q = SW[(SW.model == mdl) & (SW.split == sp) & (SW.L == L)]
                cells.append(pm(q.f1.iloc[0], q.f1_std.iloc[0]) if len(q) else "--")
            q = SW[(SW.model == mdl) & (SW.split == "test") & (SW.L == L)]
            cells.append(f3(q.sess_f1.iloc[0]) if len(q) else "--")
        rows.append(" & ".join(cells) + " \\\\")
    w("tab_ablation.tex", "\n".join(rows))
    # xgb flat curve values for the text
    for L in (2, 6, 20):
        q = SW[(SW.model == "XGB (flat window)") & (SW.split == "val") & (SW.L == L)]
        if len(q):
            macros[f"xgbflatval{L}"] = f3(q.f1.iloc[0])

    # bootstrap ------------------------------------------------------------------------
    BS = pd.read_csv(os.path.join(RES, "bootstrap_test.csv"))
    lab = {"best": f"LSTM, tuned, $\\ell={Ls}$", "lstm_L1": "LSTM, $\\ell=1$", "mlp_L1": "MLP, $\\ell=1$",
           "rf_L1": "RF, $\\ell=1$", "xgb_L1": "XGBoost, $\\ell=1$", "dt_L1": "DT, $\\ell=1$",
           "rf_vote": f"RF + vote ($\\ell={Ls}$)", "xgb_vote": f"XGBoost + vote ($\\ell={Ls}$)",
           "dt_vote": f"DT + vote ($\\ell={Ls}$)",
           "shuffled": f"LSTM fixed, shuffled", "fixed": "LSTM fixed", "gru": "GRU", "cnn": "1D-CNN",
           "rfflat": "RF, flat window", "xgbflat": "XGBoost, flat window", "mlpflat": "MLP, flat window"}
    rows = []
    for k in lab:
        rw = BS[(BS.model == k) & (BS.level == "window")]
        rs = BS[(BS.model == k) & (BS.level == "session")]
        if not len(rw):
            continue
        rw, rs = rw.iloc[0], rs.iloc[0]
        def ci(r):
            return f"{r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]"
        def dci(r):
            return "--" if k == "best" else f"{signed(r['diff'])} [{signed(r.diff_lo)}, {signed(r.diff_hi)}]"
        rows.append(f"{lab[k]} & {ci(rw)} & {dci(rw)} & {ci(rs)} & {dci(rs)} \\\\")
        macros[f"bs{k.replace('_','')}W"] = ci(rw); macros[f"bs{k.replace('_','')}S"] = ci(rs)
        if k != "best":
            macros[f"bsd{k.replace('_','')}W"] = dci(rw); macros[f"bsd{k.replace('_','')}S"] = dci(rs)
    w("tab_bootstrap.tex", "\n".join(rows))

    # original vs corrected --------------------------------------------------------------
    try:
        O = pd.read_csv(os.path.join(RES, "original_vs_corrected.csv"))
    except pd.errors.EmptyDataError:
        O = pd.DataFrame(columns=["run", "split"])
    rows = []
    for mode, ml in (("concat", "joined sessions"), ("session", "within session")):
        for ro, rl in (("last_output", "last output"), ("hn", "final states")):
            n = f"orig_{mode}_{ro}_L18"
            v = O[(O.run == n) & (O.split == "val")]; t = O[(O.run == n) & (O.split == "test")]
            if not len(v):
                continue
            v, t = v.iloc[0], t.iloc[0]
            rows.append(f"{ml} & {rl} & {pm(v.f1, v.f1_std)} & {pm(t.acc, t.acc_std)} & {pm(t.f1, t.f1_std)} & "
                        f"{pm(t.sess_f1, t.sess_f1_std)} & {t.smarter_f1_test:.2f} \\\\")
    w("tab_orig.tex", "\n".join(rows))

    # per-class -----------------------------------------------------------------------
    P = pd.read_csv(os.path.join(RES, "per_class_best.csv"))
    rows = []
    for i, r in P.iterrows():
        rows.append(f"{i+1} & {r.device} & {r.prec:.2f} & {r.rec:.2f} & {r.f1:.2f}$\\pm${r.f1_std:.2f} & "
                    f"{int(r.support):,} & {r.sess_correct:.1f}/{int(r.sessions)} \\\\".replace(",", "{,}"))
    w("tab_perclass.tex", "\n".join(rows))
    E = json.load(open(os.path.join(RES, "error_analysis.json")))
    macros.update(sameFam=f"{100*E['same_family_frac']:.1f}", dlinkFour=f"{100*E['dlink4_frac']:.1f}")

    # calibration -----------------------------------------------------------------------
    CA = pd.read_csv(os.path.join(RES, "calibration.csv"))
    g = CA.groupby("kind")
    for kind in ("raw", "temp"):
        d = g.get_group(kind)
        for c in ("ece", "brier", "nll", "T"):
            macros[f"cal{kind}{c}"] = f"{d[c].mean():.3f}"
            macros[f"cal{kind}{c}Std"] = f"{d[c].std(ddof=1):.3f}"
    TH = pd.read_csv(os.path.join(RES, "confidence_threshold.csv"))
    t9 = TH[np.isclose(TH.thr, 0.9)].iloc[0]
    macros.update(thrCov=f"{100*t9.coverage:.1f}", thrAccKept=f"{100*t9.acc_kept:.1f}",
                  thrAccRej=f"{100*t9.acc_rejected:.1f}")

    # cost --------------------------------------------------------------------------------
    X = pd.read_csv(os.path.join(RES, "extraction_timing_sequential.csv"))
    macros["readUs"] = f"{1e6*X.t_read.sum()/X.n.sum():.0f}"
    macros["featUs"] = f"{1e6*X.t_feat.sum()/X.n.sum():.0f}"
    macros["featTotS"] = f"{(X.t_read.sum() + X.t_feat.sum()) / X.n.sum() * n_test:.1f}"  # estimate for the test set
    CD = pd.read_csv(os.path.join(RES, "collection_delay.csv")).set_index("L")
    for L in CD.index:
        macros[f"delayMed{['','one','two','three','four','five','six'][L] if L < 7 else L}"] = f"{CD.loc[L,'median_s']:.2f}"
    macros["delayMedLstar"] = f"{CD.loc[Ls,'median_s']:.1f}"; macros["delayPninety"] = f"{CD.loc[Ls,'p90_s']:.1f}"

    LI = pd.read_csv(os.path.join(RES, "latency_idle.csv")).set_index("run")
    labs = [("tuned_lstm_L1", "LSTM, tuned, $\\ell=1$", "lstmone"), (f"tuned_lstm_L{Ls}", f"LSTM, tuned, $\\ell={Ls}$", "lstm"),
            (f"fixed_lstm_L{Ls}", f"LSTM fixed (bi), $\\ell={Ls}$", "fixed"),
            (f"fixed_lstm_uni_L{Ls}", f"LSTM fixed (uni), $\\ell={Ls}$", "uni"),
            (f"tuned_gru_L{Ls}", f"GRU, $\\ell={Ls}$", "gru"), (f"tuned_cnn_L{Ls}", f"1D-CNN, $\\ell={Ls}$", "cnn"),
            ("tuned_mlp_L1", "MLP, $\\ell=1$", "mlpone"), (f"tuned_mlpflat_L{Ls}", f"MLP, flat, $\\ell={Ls}$", "mlpflat"),
            ("trees_rf_L1", "RF, $\\ell=1$", "rfone"), ("trees_xgb_L1", "XGBoost, $\\ell=1$", "xgbone"),
            (f"trees_rfflat_L{Ls}", f"RF, flat, $\\ell={Ls}$", "rfflat"),
            (f"trees_xgbflat_L{Ls}", f"XGBoost, flat, $\\ell={Ls}$", "xgbflat")]
    rows = []
    for run, lab, key in labs:
        if run not in LI.index:
            continue
        q = LI.loc[run]
        npar = "--" if pd.isna(q.n_params) else f"{int(q.n_params):,}".replace(",", "{,}")
        # estimated total for the whole test set, one window per call: median latency x number of
        # test windows (latency.py stores only the median, so this is an estimate, not a measurement)
        tot = q.latency_ms * n_test / 1000
        rows.append(f"{lab} & {npar} & {q.latency_ms:.2f} & {tot:.1f} \\\\")
        macros[f"lat{key}"] = f"{q.latency_ms:.2f}"
        macros[f"tot{key}"] = f"{tot:.1f}"
    w("tab_cost.tex", "\n".join(rows))

    NBR = pd.read_csv(os.path.join(RES, "bootstrap_neighbours.csv"))
    rows = []
    for L in sorted(NBR.L.unique()):
        cells = [str(L)]
        for sp in ("val", "test"):
            for lev in ("window", "session"):
                q = NBR[(NBR.L == L) & (NBR.split == sp) & (NBR.level == lev)].iloc[0]
                cells.append(f"{signed(q['diff'])} [{signed(q.lo)}, {signed(q.hi)}]")
        rows.append(" & ".join(cells) + " \\\\")
    w("tab_neighbours.tex", "\n".join(rows))

    def nm(k):  # LaTeX macro names: letters only
        rep = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
               "7": "seven", "8": "eight", "9": "nine"}
        return "".join(rep.get(c, c) for c in k)
    w("macros.tex", "\n".join(f"\\newcommand{{\\R{nm(k)}}}{{{v}}}" for k, v in macros.items()) + "\n")
    print(len(macros), "macros"); print(macros)


if __name__ == "__main__":
    main()
