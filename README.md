# LSTM-Based IoT Device Identification: Effect of Sequence Length and the Role of Packet Context

Code, processed data and results for the study of LSTM-based IoT device
identification on the Aalto IoT device captures (IoT Sentinel) dataset.
The study asks how the sequence length (the number of consecutive packets
the LSTM sees) affects device-type identification, and whether the gain
comes from **packet order** or from **multi-packet context**.

## Main findings

| Model (test set, 5 seeds) | Window macro-F1 | Session macro-F1 |
|---|---|---|
| LSTM, single packet (ℓ = 1) | 0.555 | 0.748 |
| LSTM, tuned, ℓ* = 20 packets | 0.715 ± 0.009 | 0.824 ± 0.015 |
| LSTM, packets randomly permuted within each window (ℓ = 20) | 0.716 | 0.816 |
| GRU / 1D-CNN, ℓ = 20 | 0.711 / 0.723 | 0.837 / 0.847 |
| RF / XGBoost, single packet | 0.630 / 0.626 | 0.807 / 0.817 |
| RF / XGBoost on the flattened window, ℓ = 20 | 0.732 / 0.758 | 0.818 / 0.864 |

* Packet context helps the LSTM considerably. Macro-F1 rises steeply over
  the first 6–10 packets and reaches a plateau at about 14 packets.
* Shuffling the packets of a window, or using a unidirectional LSTM,
  leaves the results essentially unchanged. The gain comes from
  multi-packet context, not from packet order. Non-sequential models
  given the same windows match or exceed the LSTM.
* Windows that cross capture-session boundaries, as in the original
  protocol, inflate the **window-level** macro-F1 by 0.02–0.03
  (test: 0.736–0.741 instead of 0.715 at ℓ = 18). Session-level
  macro-F1 is not measurably affected: the two protocols differ by less
  than one standard deviation (0.814–0.828 vs. 0.820–0.827).
* Temperature scaling reduces the ECE of the LSTM from 0.153 to 0.050.
  At a confidence threshold of 0.9, 61.9 % of the windows are classified
  with 95.3 % accuracy.

All numbers in the manuscript are produced by the scripts below from the
saved predictions. `results/` holds the outputs of the runs reported in
the paper.

## Repository layout

```
├── pcap2csv.py              original feature extractor; also defines the fixed
│                            train / validation / test lists of capture sessions
├── src/
│   ├── extract_features.py  PCAP -> data/packets.parquet (25 IoTDevID features per
│   │                        packet + session id, source MAC, timestamp)
│   ├── common.py            data loading, within-session windows, models
│   │                        (LSTM/GRU/CNN/MLP), training, prediction, timing
│   ├── run_nn.py            resumable job queue for all neural experiments
│   │                        (Optuna HPO + 5 seeds)
│   ├── run_trees.py         DT / RF / XGBoost at l = 1 and on flattened windows
│   ├── boundary_stats.py    dataset table, windows crossing session boundaries
│   ├── analyze.py           metrics, session voting, bootstrap, calibration
│   ├── report.py            builds all result tables and figures from the predictions
│   ├── neighbours.py        paired bootstrap of l* against neighbouring lengths
│   ├── latency.py           CPU inference latency (batch = 1) on an idle machine
│   ├── time_extraction.py   time per packet for Scapy reading and feature extraction
│   ├── text_stats.py        numbers quoted in the text (collection time, counter, ...)
│   └── tables.py            LaTeX tables and number macros for the manuscript
├── data/
│   ├── packets.parquet      extracted features (107,652 packets, 550 sessions)
│   └── extraction_times.csv per-file Scapy read / feature-extraction time
├── results/                 summary CSV/JSON files of all experiments
│   └── run_configs/         per-run hyper-parameters, HPO trials, per-seed
│                            training logs (no model weights / predictions)
├── paper/                   generated tables and figures (created by the scripts)
└── original_version/        code of the first submission (concatenated windows,
                             single seed); kept for reference
```

## Data

The raw captures are the public **IoT devices captures** dataset of Aalto
University (Miettinen et al., IoT Sentinel, ICDCS 2017):
<https://research.aalto.fi/en/datasets/iot-devices-captures>

`data/packets.parquet` already contains the extracted features, so the
PCAP files are needed only to repeat the feature extraction. To do so,
unpack the archive so that the captures are at

```
data/captures_IoT-Sentinel/<Device>/Setup-*.pcap
```

* **Classes and sessions:** 27 device types. One PCAP file is one capture
  session (550 sessions).
* **Split:** sessions are split 277 / 136 / 137 (train / validation / test)
  using the fixed file lists in `pcap2csv.py`. No session appears in more
  than one split.
* **Windows:** built strictly inside a session. A packet near the start
  of a session gets a shorter window, so every packet is evaluated at
  every ℓ.

## Installation

Python 3.11 was used. For the GPU, install the PyTorch build that matches
your CUDA version (see <https://pytorch.org>); then

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run all commands from the repository root.

```bash
# 1. (optional) feature extraction from the PCAPs; argument = number of processes
python src/extract_features.py 8

# 2. dataset statistics and session-boundary analysis
python src/boundary_stats.py

# 3. neural experiments: tuned LSTM sweep (l = 1..20), fixed-configuration sweep,
#    order ablation (shuffled), unidirectional LSTM, GRU, CNN, MLP,
#    original vs. corrected protocol. Resumable; finished jobs are skipped.
python src/run_nn.py --worker 0
#    a subset only:  python src/run_nn.py --only tuned_lstm,fixed_lstm

# 4. tree baselines (l = 1 and flattened windows)
python src/run_trees.py

# 5. tables, figures, bootstrap (NB = number of bootstrap replicates, default 2000)
python src/report.py
python src/neighbours.py
python src/latency.py
python src/text_stats.py
python src/time_extraction.py   # optional; needs the PCAPs
python src/tables.py
```

Outputs:

* `runs/<job>/`: model predictions (`seed<k>.npz`) and `result.json`.
* `results/`: summary tables.
* `paper/figures/` and `paper/generated/`: figures and LaTeX tables. Set
  the environment variables `FIG_DIR` and `TEX_DIR` to write them
  somewhere else.

`python src/tables.py` can be run directly on the provided `results/`
and reproduces the tables of the manuscript without retraining.

**Notes**

* **Seeds:** all runs use seeds 0–4 and Optuna's seeded TPE sampler.
  GPU non-determinism can still cause small run-to-run differences.
* **One GPU process:** `run_nn.py` can be started as several workers
  (`--worker 1`, ...). On a single consumer GPU, however, parallel
  workers slowed each other down considerably, so one worker per GPU is
  recommended.
* **Interrupted runs:** after a hard kill or a power failure, delete
  `runs/_claims/` before restarting. Finished jobs are kept.
* **Trained weights** are not included. The hyper-parameters and seeds in
  `results/run_configs/` allow the models to be trained again.
* **Selection rule:** ℓ* is the length with the highest mean validation
  macro-F1 of the tuned LSTM. The test set is used only for the final
  evaluation. It had been used once before, in the preliminary stage in
  `original_version/`.

## Protocol

* **Features:** the 25 packet-level features of the first version of
  IoTDevID (Kostas, Just and Lones, arXiv:2102.08866v1, 2021): the 23
  IoT Sentinel features plus payload entropy and TCP window size.
* **Note on the data:** in this dataset, `ICMP6` and `IP_padding` are zero
  for every packet, and `DHCP` and `BOOTP` are identical because both are
  set from UDP ports 67 and 68. All 25 features are kept so that the
  feature set stays the same as in IoTDevIDv1.
* **Models:**
  * Bi-/uni-directional LSTM (classifier on the final hidden states
    `h_n`), GRU, 1D-CNN and MLP on windows.
  * MLP, DT, RF and XGBoost on single packets; the tree models also with
    IoTDevID-style voting over the last ℓ packets.
  * RF, XGBoost and MLP on the flattened window.
* **HPO:** Optuna TPE with 20 trials (10 random), class-weighted
  cross-entropy and median pruning. The selected configuration is then
  trained with 5 seeds (≤ 80 epochs, early stopping with patience 20).
* **Evaluation:** macro-F1, accuracy, balanced accuracy and Cohen's κ at
  the window level and at the session level (majority vote).
  * Confidence intervals: stratified session bootstrap (2000 replicates)
    with paired differences.
  * Calibration: ECE, Brier score, NLL and temperature scaling.

## Citation

The paper is under review; citation details will be added after
publication.

## License

The code is released under the [MIT License](LICENSE). The raw captures
belong to the Aalto University dataset and are subject to its own terms.
