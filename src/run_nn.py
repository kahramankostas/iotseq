"""Neural experiments of the revision (resumable job queue, several workers can run in parallel).

    python src/run_nn.py --worker 0

One worker per GPU is recommended (see README). A job is claimed with a file in
runs/_claims/, which is removed again if the job fails or is interrupted. After a hard
kill or a power failure, delete runs/_claims/ before restarting.

Every job = (experiment, architecture, l, variant). Tuned jobs run an Optuna HPO
(TPE, seeded, 10 random start-up trials + 10 TPE trials, class-weighted loss,
median pruning) and then train the selected configuration with 5 seeds.
Outputs: runs/<job>/hpo.json, runs/<job>/seed<k>.npz (val/test logits), result.json
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SEEDS = [0, 1, 2, 3, 4]
HPO_TRIALS, HPO_STARTUP, HPO_EPOCHS = 20, 10, 20
FINAL_EPOCHS, PATIENCE = 80, 20
BATCH = 512
# configuration selected for l=18 in the original submission (pre-specified, not tuned again)
FIXED_HP = dict(hidden_size=64, num_layers=1, bidirectional=True, lr=3.87e-3)


def space(trial, arch):
    if arch in ("lstm", "gru"):
        return dict(hidden_size=trial.suggest_categorical("hidden_size", [64, 128, 256]),
                    num_layers=trial.suggest_int("num_layers", 1, 3),
                    lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                    bidirectional=trial.suggest_categorical("bidirectional", [True, False]))
    if arch == "cnn":
        return dict(hidden_size=trial.suggest_categorical("hidden_size", [64, 128, 256]),
                    num_layers=trial.suggest_int("num_layers", 1, 3),
                    kernel=trial.suggest_categorical("kernel", [3, 5]),
                    lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True))
    if arch == "mlp":
        return dict(hidden_size=trial.suggest_categorical("hidden_size", [64, 128, 256, 512]),
                    num_layers=trial.suggest_int("num_layers", 1, 3),
                    lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True))
    raise ValueError(arch)


def jobs():
    J = []
    LS = [1, 2, 4, 6, 10, 14, 18, 20]                    # grid of the fixed-configuration sweep
    LA = [2, 6, 10, 18, 20]                               # grid for the other architectures (20 = selected l*)
    # E1/E2: tuned LSTM (main result) incl. l=1 degenerate case
    for L in [18, 1, 6, 2, 10, 14, 4, 12, 16, 20, 3, 5, 8]:
        J.append(dict(name=f"tuned_lstm_L{L}", arch="lstm", L=L, tune=True))
    J.append(dict(name="tuned_mlp_L1", arch="mlp", L=1, tune=True))
    # original vs corrected protocol at l=18 with the original configuration
    for mode in ("concat", "session"):
        for ro in ("last_output", "hn"):
            J.append(dict(name=f"orig_{mode}_{ro}_L18", arch="lstm", L=18, tune=False,
                          hp=dict(FIXED_HP, readout=ro), mode=mode))
    # E5: packet-order ablation (packets shuffled inside each window), fixed configuration
    for L in [2, 6, 10, 18, 20]:
        J.append(dict(name=f"fixed_lstm_shuffled_L{L}", arch="lstm", L=L, tune=False,
                      hp=FIXED_HP, shuffle=True))
    # E4: other architectures, tuned the same way
    for L in LA:
        J.append(dict(name=f"tuned_cnn_L{L}", arch="cnn", L=L, tune=True))
        J.append(dict(name=f"tuned_mlpflat_L{L}", arch="mlp", L=L, tune=True))
    for L in LA:
        J.append(dict(name=f"tuned_gru_L{L}", arch="gru", L=L, tune=True))
    # E3: fixed configuration for every l (separates length from configuration)
    for L in LS:
        J.append(dict(name=f"fixed_lstm_L{L}", arch="lstm", L=L, tune=False, hp=FIXED_HP))
    # controlled directionality: fixed configuration, unidirectional, same hidden size
    for L in LA:
        J.append(dict(name=f"fixed_lstm_uni_L{L}", arch="lstm", L=L, tune=False,
                      hp=dict(FIXED_HP, bidirectional=False)))
    return J


def run_hpo(job, data, out):
    import optuna
    path = os.path.join(out, "hpo.json")
    if os.path.exists(path):
        return json.load(open(path))["best_params"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        hp = space(trial, job["arch"])
        _, f1, ep, _ = C.train_model(job["arch"], hp, data, job["L"], HPO_EPOCHS,
                                     seed=1000 + trial.number, batch_size=BATCH, trial=trial)
        return f1

    sampler = optuna.samplers.TPESampler(seed=0, n_startup_trials=HPO_STARTUP)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    t0 = time.time()
    study.optimize(objective, n_trials=HPO_TRIALS)
    trials = [dict(number=t.number, state=str(t.state), value=t.value, params=t.params)
              for t in study.trials]
    json.dump(dict(best_params=study.best_params, best_value=study.best_value,
                   trials=trials, seconds=time.time() - t0), open(path, "w"), indent=1)
    return study.best_params


def run_job(job, data):
    out = os.path.join(C.RUNS, job["name"])
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "result.json")):
        return
    hp = run_hpo(job, data, out) if job.get("tune") else dict(job["hp"])
    mode, shuffle, L = job.get("mode", "session"), job.get("shuffle", False), job["L"]
    res = dict(job=job, hp=hp, seeds={})
    for s in SEEDS:
        t0 = time.time()
        model, vf1, ep, hist = C.train_model(job["arch"], hp, data, L, FINAL_EPOCHS, seed=s,
                                             mode=mode, shuffle=shuffle, batch_size=BATCH,
                                             patience=PATIENCE)
        extra = {}
        n_params = sum(p.numel() for p in model.parameters())
        lat = C.time_inference(model, data, L) if (s == 0 and mode == "session") else None
        C.save_predictions(os.path.join(out, f"seed{s}.npz"), model, data, L, mode, shuffle)
        res["seeds"][s] = dict(val_f1=vf1, best_epoch=ep, hist=hist, n_params=n_params,
                               cpu_latency_s=lat, train_seconds=time.time() - t0)
        print(f"  {job['name']} seed {s}: val F1 {vf1:.4f} (ep {ep}) {time.time()-t0:.0f}s",
              flush=True)
    json.dump(res, open(os.path.join(out, "result.json"), "w"))


def claim(name):
    os.makedirs(os.path.join(C.RUNS, "_claims"), exist_ok=True)
    try:
        fd = os.open(os.path.join(C.RUNS, "_claims", name), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--only", default=None, help="comma separated job-name prefixes")
    a = ap.parse_args()
    data, le = C.load_data()
    for job in jobs():
        if a.only and not any(job["name"].startswith(p) for p in a.only.split(",")):
            continue
        if os.path.exists(os.path.join(C.RUNS, job["name"], "result.json")):
            continue
        if not claim(job["name"]):
            continue
        print(f"[worker {a.worker}] {job['name']}", flush=True)
        t0 = time.time()
        try:
            run_job(job, data)
        except BaseException:  # also Ctrl-C: release the claim so that the job can be resumed
            traceback.print_exc()
            os.remove(os.path.join(C.RUNS, "_claims", job["name"]))
            raise
        print(f"[worker {a.worker}] done {job['name']} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
