"""Revision: per-session feature extraction.

Re-implements the packet-level feature extraction of pcap2csv.py *without changing
any feature definition*, but keeps the information that the revision needs:

  * session id (one PCAP = one session) and the original train/val/test assignment
    (taken verbatim from the lists in pcap2csv.py),
  * source MAC (to document how hub/bridge traffic is labelled),
  * packet timestamp (to measure the time needed to collect l packets),
  * per-file extraction time (to report the cost of Scapy feature extraction).

Output: data/packets.parquet  (one row per kept packet, capture order preserved)
        data/extraction_times.csv
"""
import ast
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

FEATURE_COLS = [
    'ARP', 'LLC', 'EAPOL', 'IP', 'ICMP', 'ICMP6', 'TCP', 'UDP', 'TCP_w_size',
    'HTTP', 'HTTPS', 'DHCP', 'BOOTP', 'SSDP', 'DNS', 'MDNS', 'NTP', 'IP_padding',
    'IP_add_count', 'IP_ralert', 'Portcl_src', 'Portcl_dst', 'Pck_size',
    'Pck_rawdata', 'Entropy'
]

# identical to pcap2csv.py
MAC_list = {
    '00:17:88:24:76:ff': 'Hue-Device', '00:1a:22:03:cb:be': 'MAXGateway',
    '00:1a:22:05:c4:2e': 'HomeMaticPlug', '00:24:e4:24:80:2a': 'Withings',
    '00:b5:6d:06:08:ba': 'unknown', '1c:5f:2b:aa:fd:4e': 'D-LinkDevice',
    '20:f8:5e:ca:91:52': 'Aria', '24:77:03:7c:ea:dc': 'unknown',
    '28:b2:bd:c3:41:79': 'unknown', '38:0b:40:ef:85:41': 'unknown',
    '50:c7:bf:00:c7:03': 'TP-LinkPlugHS110', '50:c7:bf:00:fc:a3': 'TP-LinkPlugHS100',
    '3c:49:37:03:17:db': 'EdnetCam', '3c:49:37:03:17:f0': 'EdnetCam',
    '5c:cf:7f:06:d9:02': 'iKettle2', '5c:cf:7f:07:ae:fb': 'SmarterCoffee',
    '6c:72:20:c5:17:5a': 'D-LinkWaterSensor', '74:da:38:23:22:7b': 'EdimaxPlug2101W',
    '74:da:38:4a:76:49': 'EdimaxPlug1101W', '74:da:38:80:79:fc': 'EdimaxCam',
    '74:da:38:80:7a:08': 'EdimaxCam', '84:18:26:7b:5f:6b': 'Lightify',
    '90:8d:78:a8:e1:43': 'D-LinkSensor', '90:8d:78:a9:3d:6f': 'D-LinkSwitch',
    '90:8d:78:dd:0d:60': 'D-LinkSiren', '94:10:3e:34:0c:b5': 'WeMoSwitch',
    '94:10:3e:35:01:c1': 'WeMoSwitch', '94:10:3e:41:c2:05': 'WeMoInsightSwitch',
    '94:10:3e:42:80:69': 'WeMoInsightSwitch', '94:10:3e:cd:37:65': 'WeMoLink',
    'ac:cf:23:62:3c:6e': 'EdnetGateway', 'b0:c5:54:1c:71:85': 'D-LinkDayCam',
    'b0:c5:54:25:5b:0e': 'D-LinkCam', 'bc:f5:ac:f4:c0:9d': 'unknown'
}
HUB_MACS = ["1c:5f:2b:aa:fd:4e", "00:17:88:24:76:ff"]
# folders whose sessions belong to one class (pcap2csv.py labels by MAC table)
FOLDER_TO_CLASS = {"EdimaxCam1": "EdimaxCam", "EdimaxCam2": "EdimaxCam",
                   "EdnetCam1": "EdnetCam", "EdnetCam2": "EdnetCam",
                   "WeMoSwitch2": "WeMoSwitch", "WeMoInsightSwitch2": "WeMoInsightSwitch"}


def port_class(port):
    if 0 <= port <= 1023:
        return 1
    elif 1024 <= port <= 49151:
        return 2
    elif 49152 <= port <= 65535:
        return 3
    return 0


def shannon(data):
    if not data:
        return 0.0
    n = len(data)
    freq = {}
    for c in data:
        freq[c] = freq.get(c, 0) + 1
    ent = 0.0
    for v in freq.values():
        f = v / n
        ent += f * math.log(f, 2)
    return -ent


def load_split_lists():
    src = open(os.path.join(ROOT, "pcap2csv.py"), encoding="utf-8").read()
    lists = {}
    for node in ast.parse(src).body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("train", "validation", "test")):
            lists[node.targets[0].id] = ast.literal_eval(node.value)
    split_of = {}
    for name, files in lists.items():
        for f in files:
            split_of[f.replace(".csv", ".pcap")] = {"validation": "val"}.get(name, name)
    return split_of


def process(rel_path):
    from scapy.all import rdpcap, IP, TCP, UDP, ICMP, ARP, LLC, EAPOL, Raw, IPOption_Router_Alert
    t0 = time.perf_counter()
    pkts = rdpcap(os.path.join(DATA, rel_path))
    t_read = time.perf_counter() - t0
    folder = rel_path.split("/")[1]
    rows = []
    ip_add_count, dst_ip_list = 0, []
    t1 = time.perf_counter()
    for p in pkts:
        f = dict.fromkeys(FEATURE_COLS, 0)
        f['Pck_size'] = len(p)
        if p.haslayer(ARP): f['ARP'] = 1
        if p.haslayer(LLC): f['LLC'] = 1
        if p.haslayer(EAPOL): f['EAPOL'] = 1
        if p.haslayer(ICMP): f['ICMP'] = 1
        if p.haslayer(IP):
            f['IP'] = 1
            if hasattr(p[IP], 'version') and p[IP].version == 6:
                f['ICMP6'] = 1
            dst_ip = p[IP].dst
            if dst_ip not in dst_ip_list:
                ip_add_count += 1
                dst_ip_list.append(dst_ip)
            if hasattr(p[IP], 'sport'): f['Portcl_src'] = port_class(p[IP].sport)
            if hasattr(p[IP], 'dport'): f['Portcl_dst'] = port_class(p[IP].dport)
            if p[IP].ihl > 5 and p.haslayer(IPOption_Router_Alert):
                f['IP_ralert'] = 1
                if "Padding" in repr(p[IPOption_Router_Alert]):
                    f['IP_padding'] = 1
        f['IP_add_count'] = ip_add_count
        if p.haslayer(UDP):
            f['UDP'] = 1
            s, d = p[UDP].sport, p[UDP].dport
            if 67 in (s, d) or 68 in (s, d): f['DHCP'] = 1; f['BOOTP'] = 1
            if 53 in (s, d): f['DNS'] = 1
            if 5353 in (s, d): f['MDNS'] = 1
            if 1900 in (s, d): f['SSDP'] = 1
            if 123 in (s, d): f['NTP'] = 1
        if p.haslayer(TCP):
            f['TCP'] = 1
            f['TCP_w_size'] = p[TCP].window
            s, d = p[TCP].sport, p[TCP].dport
            if 80 in (s, d): f['HTTP'] = 1
            if 443 in (s, d): f['HTTPS'] = 1
        if p.haslayer(Raw):
            f['Pck_rawdata'] = 1
            f['Entropy'] = shannon(list(p[Raw].original))
        mac = getattr(p, 'src', "")
        if mac in HUB_MACS:
            label = folder
        else:
            label = MAC_list.get(mac, mac)
        f['Label'] = label
        f['src_mac'] = mac
        f['ts'] = float(p.time)
        rows.append(f)
    t_feat = time.perf_counter() - t1
    df = pd.DataFrame(rows)
    df['session'] = rel_path.replace("captures_IoT-Sentinel/", "").replace(".pcap", "")
    df['folder'] = folder
    df['pkt_idx'] = np.arange(len(df))
    return df, (rel_path, len(pkts), t_read, t_feat)


def main():
    split_of = load_split_lists()
    files = sorted(split_of)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool:
        out = pool.map(process, files, chunksize=4)
    dfs, times = zip(*out)
    df = pd.concat(dfs, ignore_index=True)
    df['split'] = df['session'].map(lambda s: split_of["captures_IoT-Sentinel/" + s + ".pcap"])
    n_all = len(df)
    # same filter as pcap2csv.py: drop label "unknown" (gateway etc.)
    df = df[df['Label'] != 'unknown'].copy()
    df['Label'] = df['Label'].replace(FOLDER_TO_CLASS)
    df['session_class'] = df['folder'].replace(FOLDER_TO_CLASS)
    print("packets total", n_all, "kept", len(df))
    print("labels", sorted(df['Label'].unique()))
    mism = (df['Label'] != df['session_class']).sum()
    print("packets whose label != session device:", mism)
    print(df.loc[df['Label'] != df['session_class'], ['session', 'Label', 'src_mac']].value_counts().head(30))
    df.to_parquet(os.path.join(DATA, "packets.parquet"), index=False)
    pd.DataFrame(times, columns=["file", "n_packets", "t_read_s", "t_features_s"]).to_csv(
        os.path.join(DATA, "extraction_times.csv"), index=False)


if __name__ == "__main__":
    main()
