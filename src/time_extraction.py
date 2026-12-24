"""Sequential timing of PCAP reading and feature extraction (one process).

Repeats the measurement on the capture files listed in
results/extraction_timing_sequential.csv and overwrites the times in that file. Needs the
raw captures (see README). The times depend on the machine.
"""
import os

import pandas as pd

from extract_features import ROOT, process

CSV = os.path.join(ROOT, "results", "extraction_timing_sequential.csv")


def main():
    files = pd.read_csv(CSV)["file"].tolist()
    process(files[0])  # warm-up: importing Scapy is not part of the measurement
    rows = [process(f)[1] for f in files]
    t = pd.DataFrame(rows, columns=["file", "n", "t_read", "t_feat"])
    t.to_csv(CSV, index=False)
    print(f"{len(t)} files, {t.n.sum()} packets: read {1e6 * t.t_read.sum() / t.n.sum():.0f} us/packet, "
          f"features {1e6 * t.t_feat.sum() / t.n.sum():.0f} us/packet")


if __name__ == "__main__":
    main()
