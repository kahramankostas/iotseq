"""Shared code for the revision experiments.

Key differences from the original pipeline (lstm_pipeline.py):
  * windows are built inside each session (PCAP); a packet near the start of a
    session gets a shorter window (variable length, handled with packed sequences
    for RNNs and with a validity mask for CNN/MLP). Every packet therefore gets a
    prediction for every l, so all l are evaluated on exactly the same packets.
    mode="concat" reproduces the original protocol (windows over the concatenated
    stream, first l-1 packets of a split dropped) for the original-vs-corrected
    comparison.
  * the classifier uses the final hidden states h_n of both directions
    (forward: state after the last packet; backward: state after reading back to
    the first packet), instead of output[:, -1, :].
  * fixed seeds; class-weighted loss in HPO and in final training.
  * windows are gathered on the GPU from the packet matrix (no materialisation).
"""
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")

FEATURE_COLS = [
    'ARP', 'LLC', 'EAPOL', 'IP', 'ICMP', 'ICMP6', 'TCP', 'UDP', 'TCP_w_size',
    'HTTP', 'HTTPS', 'DHCP', 'BOOTP', 'SSDP', 'DNS', 'MDNS', 'NTP', 'IP_padding',
    'IP_add_count', 'IP_ralert', 'Portcl_src', 'Portcl_dst', 'Pck_size',
    'Pck_rawdata', 'Entropy'
]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─────────────────────────── data ───────────────────────────

class Split:
    """Packets of one split in capture order, grouped by session."""

    def __init__(self, df, scaler, le):
        # capture order, sessions in the order of the lists in pcap2csv.py (as in the
        # original concatenated CSVs)
        df = df.sort_values(["file_order", "pkt_idx"]).reset_index(drop=True)
        self.df = df
        self.raw = df[FEATURE_COLS].values.astype(np.float32)
        self.X = scaler.transform(self.raw).astype(np.float32)
        self.y = le.transform(df["Label"].values).astype(np.int64)
        self.session = df["session"].values
        self.sid = pd.factorize(df["session"])[0]
        self.pos = df.groupby("session").cumcount().values  # position in session
        self.n = len(df)
        # GPU copies; one extra all-zero row used as padding target
        Xp = np.vstack([self.X, np.zeros((1, self.X.shape[1]), np.float32)])
        self.Xg = torch.from_numpy(Xp).to(DEVICE)
        self.yg = torch.from_numpy(self.y).to(DEVICE)
        self.posg = torch.from_numpy(self.pos).to(DEVICE)

    def targets(self, L, mode):
        """Indices of packets that receive a prediction."""
        if mode == "concat":
            return np.arange(L - 1, self.n)
        return np.arange(self.n)


def file_order():
    import ast
    src = open(os.path.join(ROOT, "pcap2csv.py"), encoding="utf-8").read()
    order = {}
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("train", "validation", "test")):
            for i, f in enumerate(ast.literal_eval(node.value)):
                order[f.replace("captures_IoT-Sentinel/", "").replace(".csv", "")] = i
    return order


def load_data():
    df = pd.read_parquet(os.path.join(DATA, "packets.parquet"))
    df["file_order"] = df["session"].map(file_order())
    tr = df[df.split == "train"]
    scaler = StandardScaler().fit(tr[FEATURE_COLS].values.astype(np.float32))
    le = LabelEncoder().fit(tr["Label"].values)
    return {s: Split(df[df.split == s], scaler, le) for s in ("train", "val", "test")}, le


def gather(split, idx, L, mode="session", align="left", shuffle=False, gen=None):
    """Build a batch of windows ending at packet indices `idx` (LongTensor on GPU).

    Returns x (B, L, F), lengths (B,), valid mask (B, L).
    align="left": content in positions 0..len-1 (for packed RNNs)
    align="right": target packet always at position L-1 (for CNN / MLP / trees)
    """
    B = idx.shape[0]
    ar = torch.arange(L, device=DEVICE)
    if mode == "concat":
        lengths = torch.full((B,), L, device=DEVICE, dtype=torch.long)
    else:
        lengths = torch.clamp(split.posg[idx] + 1, max=L)
    if align == "left":
        valid = ar[None, :] < lengths[:, None]
        src = idx[:, None] - lengths[:, None] + 1 + ar[None, :]
    else:
        valid = ar[None, :] >= (L - lengths)[:, None]
        src = idx[:, None] - L + 1 + ar[None, :]
    if shuffle:  # permute the valid packets inside each window (order ablation)
        keys = torch.rand((B, L), device=DEVICE, generator=gen)
        keys = keys.masked_fill(~valid, 2.0)
        if align == "right":
            keys = keys.masked_fill(~valid, -1.0)
        perm = keys.argsort(dim=1)
        src = torch.gather(src, 1, perm)
    src = torch.where(valid, src, torch.full_like(src, split.n))  # pad -> zero row
    x = split.Xg[src]
    return x, lengths, valid


# ─────────────────────────── models ───────────────────────────

def reverse_within_length(x, lengths):
    """Reverse the first `len` steps of each left-aligned sequence (pads stay at the end)."""
    B, L = x.shape[:2]
    ar = torch.arange(L, device=x.device)[None, :]
    idx = torch.where(ar < lengths[:, None], lengths[:, None] - 1 - ar, ar)
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[2]))


class RNNClassifier(nn.Module):
    """(Bi)LSTM/GRU on left-aligned variable-length windows.

    Semantically identical to a stacked bidirectional nn.LSTM on packed sequences,
    but uses dense cuDNN kernels: the forward direction runs over the padded tensor
    (pads come after the valid steps, so they never influence them) and the backward
    direction runs over the sequence reversed *within its length*.

    readout="hn": final states of both directions (forward after the last packet,
                  backward after the first packet) -> used in the revision.
    readout="last_output": output at the last valid step, i.e. output[:, -1, :] of the
                  original code; for the backward direction this is the state after
                  reading only the last packet.
    """

    def __init__(self, n_in, n_classes, hidden_size=64, num_layers=1, bidirectional=False,
                 cell="lstm", dropout=0.3, readout="hn"):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        nd = 2 if bidirectional else 1
        self.layers = nn.ModuleList()
        for l in range(num_layers):
            d_in = n_in if l == 0 else hidden_size * nd
            self.layers.append(nn.ModuleList(
                [rnn(d_in, hidden_size, 1, batch_first=True) for _ in range(nd)]))
        self.bi = bidirectional
        self.readout = readout
        self.inter_drop = nn.Dropout(dropout if num_layers > 1 else 0.0)
        d = hidden_size * nd
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d, n_classes)
        self.left_aligned = True

    def forward(self, x, lengths, valid=None):
        B = x.shape[0]
        last = lengths - 1
        ar = torch.arange(B, device=x.device)
        h = x
        for li, dirs in enumerate(self.layers):
            if li > 0:
                h = self.inter_drop(h)
            fwd, _ = dirs[0](h)
            if self.bi:
                bwd_r, _ = dirs[1](reverse_within_length(h, lengths))
                bwd = reverse_within_length(bwd_r, lengths)  # aligned with time steps
                h = torch.cat([fwd, bwd], dim=2)
            else:
                h = fwd
        H = h.shape[2] // (2 if self.bi else 1)
        if not self.bi:
            z = h[ar, last]
        elif self.readout == "hn":
            z = torch.cat([h[ar, last, :H], h[:, 0, H:]], dim=1)
        else:
            z = h[ar, last]
        return self.fc(self.drop(self.norm(z)))


class CNNClassifier(nn.Module):
    """1D-CNN over the window, masked global max pooling."""

    def __init__(self, n_in, n_classes, channels=64, num_layers=2, kernel=3, dropout=0.3):
        super().__init__()
        layers, c = [], n_in + 1
        for _ in range(num_layers):
            layers += [nn.Conv1d(c, channels, kernel, padding=kernel // 2), nn.ReLU()]
            c = channels
        self.conv = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(channels, n_classes)
        self.left_aligned = False

    def forward(self, x, lengths, valid):
        x = torch.cat([x, valid.unsqueeze(-1).float()], dim=-1).transpose(1, 2)
        h = self.conv(x)
        h = h.masked_fill(~valid.unsqueeze(1), -1e4).max(dim=2).values
        return self.fc(self.drop(self.norm(h)))


class MLPClassifier(nn.Module):
    """Feed-forward network on the flattened (right-aligned) window. l=1: single packet."""

    def __init__(self, n_in, n_classes, L=1, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        layers, d = [], (n_in + 1) * L
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden_size
        self.body = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, n_classes)
        self.left_aligned = False

    def forward(self, x, lengths, valid):
        x = torch.cat([x, valid.unsqueeze(-1).float()], dim=-1).flatten(1)
        return self.fc(self.norm(self.body(x)))


def build_model(arch, n_in, n_classes, L, hp):
    if arch in ("lstm", "gru"):
        return RNNClassifier(n_in, n_classes, hp["hidden_size"], hp["num_layers"],
                             hp["bidirectional"], cell=arch, readout=hp.get("readout", "hn"))
    if arch == "cnn":
        return CNNClassifier(n_in, n_classes, hp["hidden_size"], hp["num_layers"],
                             hp.get("kernel", 3))
    if arch == "mlp":
        return MLPClassifier(n_in, n_classes, L, hp["hidden_size"], hp["num_layers"])
    raise ValueError(arch)


# ─────────────────────────── training ───────────────────────────

_CACHE = {}


def window_cache(split, L, mode, align):
    """All windows of a split, materialised once on the GPU (row k = k-th target)."""
    key = (id(split), L, mode, align)
    if key not in _CACHE:
        if len(_CACHE) > 6:
            _CACHE.clear()
        idx_all = torch.from_numpy(split.targets(L, mode)).to(DEVICE)
        xs, ls, vs = [], [], []
        for s in range(0, len(idx_all), 8192):
            x, ln, va = gather(split, idx_all[s:s + 8192], L, mode, align)
            xs.append(x); ls.append(ln); vs.append(va)
        _CACHE[key] = (torch.cat(xs), torch.cat(ls), torch.cat(vs), idx_all)
    return _CACHE[key]


def predict(model, split, L, mode="session", shuffle=False, batch=4096, seed=12345):
    model.eval()
    align = "left" if model.left_aligned else "right"
    out = []
    with torch.no_grad():
        if shuffle:
            idx_all = torch.from_numpy(split.targets(L, mode)).to(DEVICE)
            gen = torch.Generator(device=DEVICE).manual_seed(seed)
            for s in range(0, len(idx_all), batch):
                x, ln, va = gather(split, idx_all[s:s + batch], L, mode, align, True, gen)
                out.append(model(x, ln, va).float())
        else:
            X, Ln, V, idx_all = window_cache(split, L, mode, align)
            for s in range(0, len(idx_all), batch):
                out.append(model(X[s:s + batch], Ln[s:s + batch], V[s:s + batch]).float())
    return torch.cat(out).cpu().numpy(), idx_all.cpu().numpy()


def macro_f1(logits, y):
    return f1_score(y, logits.argmax(1), average="macro", zero_division=0)


def train_model(arch, hp, data, L, epochs, seed, mode="session", shuffle=False,
                batch_size=256, trial=None, log_every=0, patience=None):
    """Train with class-weighted CE; keep weights of the best validation macro-F1 epoch.
    Stops early if the validation macro-F1 has not improved for `patience` epochs."""
    set_seed(seed)
    tr, va = data["train"], data["val"]
    n_classes = int(tr.y.max()) + 1
    model = build_model(arch, tr.X.shape[1], n_classes, L, hp).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], fused=DEVICE.type == "cuda")
    tidx = tr.targets(L, mode)
    w = compute_class_weight("balanced", classes=np.arange(n_classes), y=tr.y[tidx])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    tidx_g = torch.from_numpy(tidx).to(DEVICE)
    align = "left" if model.left_aligned else "right"
    if not shuffle:
        Xc, Lc, Vc, _ = window_cache(tr, L, mode, align)
    ytr = tr.yg[tidx_g]
    yv = va.y[va.targets(L, mode)]
    hist = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1, best_state, best_ep = -1, None, -1
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tidx_g), device=DEVICE, generator=gen)
        tl, nb = torch.zeros((), device=DEVICE), 0
        for s in range(0, len(perm), batch_size):
            k = perm[s:s + batch_size]
            if shuffle:
                x, ln, vm = gather(tr, tidx_g[k], L, mode, align, True, gen)
            else:
                x, ln, vm = Xc[k], Lc[k], Vc[k]
            loss = crit(model(x, ln, vm), ytr[k])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.detach(); nb += 1
        tl = tl.item()
        logits, _ = predict(model, va, L, mode, shuffle)
        vl = crit(torch.from_numpy(logits).to(DEVICE), torch.from_numpy(yv).to(DEVICE)).item()
        f1 = macro_f1(logits, yv)
        hist["train_loss"].append(tl / nb); hist["val_loss"].append(vl); hist["val_f1"].append(f1)
        if f1 > best_f1:
            best_f1, best_ep = f1, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if log_every and (ep + 1) % log_every == 0:
            print(f"    ep {ep+1:3d} loss {tl/nb:.4f} val_loss {vl:.4f} val_f1 {f1:.4f}", flush=True)
        if trial is not None:
            import optuna
            trial.report(best_f1, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if patience is not None and ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    return model, best_f1, best_ep, hist


def save_predictions(path, model, data, L, mode="session", shuffle=False, extra=None):
    """Save logits (float16), labels and session ids for val and test."""
    out = {}
    for s in ("val", "test"):
        logits, idx = predict(model, data[s], L, mode, shuffle)
        out[f"{s}_logits"] = logits.astype(np.float16)
        out[f"{s}_idx"] = idx.astype(np.int32)
        out[f"{s}_y"] = data[s].y[idx].astype(np.int16)
        out[f"{s}_sid"] = data[s].sid[idx].astype(np.int16)
    if extra:
        out.update(extra)
    np.savez_compressed(path, **out)


def time_inference(model, data, L, n_rep=10, batch=1):
    """CPU latency per window (batch=1), median over windows."""
    model = model.to("cpu").eval()
    split = data["test"]
    rng = np.random.default_rng(0)
    idx = rng.choice(split.n, 500, replace=False)
    Xc, posc = split.Xg.cpu(), split.posg.cpu()
    times = []
    with torch.no_grad():
        for i in idx:
            ln = min(L, int(posc[i]) + 1)
            if model.left_aligned:
                x = Xc[i - ln + 1:i + 1].unsqueeze(0)
                va = torch.ones(1, ln, dtype=torch.bool)
            else:
                x = torch.zeros(1, L, Xc.shape[1]); x[0, L - ln:] = Xc[i - ln + 1:i + 1]
                va = torch.zeros(1, L, dtype=torch.bool); va[0, L - ln:] = True
            lt = torch.tensor([ln])
            t0 = time.perf_counter()
            for _ in range(n_rep):
                model(x, lt, va)
            times.append((time.perf_counter() - t0) / n_rep)
    model.to(DEVICE)
    return float(np.median(times))
