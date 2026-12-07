"""Synthetic CICIDS-like BENIGN/DDoS generator for demos and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.data import LABEL_COLUMN

FEATURE_NAMES: list[str] = """
Destination Port
Flow Duration
Total Fwd Packets
Total Backward Packets
Total Length of Fwd Packets
Total Length of Bwd Packets
Fwd Packet Length Max
Fwd Packet Length Min
Fwd Packet Length Mean
Fwd Packet Length Std
Bwd Packet Length Max
Bwd Packet Length Min
Bwd Packet Length Mean
Bwd Packet Length Std
Flow Bytes/s
Flow Packets/s
Flow IAT Mean
Flow IAT Std
Flow IAT Max
Flow IAT Min
Fwd IAT Total
Fwd IAT Mean
Fwd IAT Std
Fwd IAT Max
Fwd IAT Min
Bwd IAT Total
Bwd IAT Mean
Bwd IAT Std
Bwd IAT Max
Bwd IAT Min
Fwd PSH Flags
Bwd PSH Flags
Fwd URG Flags
Bwd URG Flags
Fwd Header Length
Bwd Header Length
Fwd Packets/s
Bwd Packets/s
Min Packet Length
Max Packet Length
Packet Length Mean
Packet Length Std
Packet Length Variance
FIN Flag Count
SYN Flag Count
RST Flag Count
PSH Flag Count
ACK Flag Count
URG Flag Count
CWE Flag Count
ECE Flag Count
Down/Up Ratio
Average Packet Size
Avg Fwd Segment Size
Avg Bwd Segment Size
Fwd Header Length.1
Fwd Avg Bytes/Bulk
Fwd Avg Packets/Bulk
Fwd Avg Bulk Rate
Bwd Avg Bytes/Bulk
Bwd Avg Packets/Bulk
Bwd Avg Bulk Rate
Subflow Fwd Packets
Subflow Fwd Bytes
Subflow Bwd Packets
Subflow Bwd Bytes
Init_Win_bytes_forward
Init_Win_bytes_backward
act_data_pkt_fwd
min_seg_size_forward
Active Mean
Active Std
Active Max
Active Min
Idle Mean
Idle Std
Idle Max
Idle Min
""".strip().splitlines()

_COMMON_PORTS = np.array([80, 443, 53, 22, 8080, 3389, 25, 110, 143, 993, 3306, 5432])


def _generate(rng: np.random.Generator, size: int, attack: bool) -> dict[str, np.ndarray]:
    if attack:
        duration = np.clip(rng.lognormal(6.6, 1.0, size), 1, 2e6)
        fwd_packets = np.clip(rng.lognormal(5.9, 0.75, size), 30, 60_000).round()
        bwd_packets = np.clip(rng.lognormal(0.5, 0.9, size), 0, 200).round()
        fwd_size = np.clip(rng.normal(75, 30, size), 20, 1460)
        bwd_size = np.clip(rng.normal(45, 40, size), 0, 600)
        syn_p, ack_l, psh_p, rst_p, fin_p = 0.62, 0.4, 0.08, 0.10, 0.01
        ports = rng.choice([80, 443, 53, 8080], size=size, p=[0.55, 0.20, 0.10, 0.15])
        init_fwd = rng.choice([1024, 8192, 64240], size=size, p=[0.5, 0.3, 0.2])
        init_bwd = rng.choice([0, 1024, 8192], size=size, p=[0.7, 0.2, 0.1])
        seg = rng.choice([20, 32, 0], size=size, p=[0.6, 0.2, 0.2])
    else:
        duration = np.clip(rng.lognormal(11.2, 2.1, size), 100, 1.2e8)
        fwd_packets = np.clip(rng.lognormal(1.6, 1.0, size), 1, 2000).round()
        bwd_packets = np.clip(rng.lognormal(1.5, 1.0, size), 0, 2000).round()
        fwd_size = np.clip(rng.normal(190, 120, size), 20, 1460)
        bwd_size = np.clip(rng.normal(240, 180, size), 0, 1460)
        syn_p, ack_l, psh_p, rst_p, fin_p = 0.03, 1.4, 0.35, 0.02, 0.05
        ports = rng.choice(_COMMON_PORTS, size=size)
        init_fwd = rng.choice([8192, 29200, 65535, 64240], size=size, p=[0.2, 0.3, 0.2, 0.3])
        init_bwd = rng.choice([0, 8192, 29200, 65535], size=size, p=[0.15, 0.2, 0.3, 0.35])
        seg = rng.choice([20, 32, 0], size=size, p=[0.55, 0.35, 0.10])

    seconds = np.maximum(duration / 1e6, 1e-6)
    total_packets = fwd_packets + bwd_packets
    fwd_bytes, bwd_bytes = fwd_packets * fwd_size, bwd_packets * bwd_size
    total_bytes = fwd_bytes + bwd_bytes

    iat_mean = duration / np.maximum(total_packets, 1)
    iat_std = iat_mean * rng.uniform(0.1, 1.2, size)
    iat_max = iat_mean * rng.uniform(1.5, 6.0, size)
    iat_min = iat_mean * rng.uniform(0.01, 0.6, size)

    fwd_iat_total = duration * rng.uniform(0.25, 0.85, size)
    fwd_iat_mean = fwd_iat_total / np.maximum(fwd_packets, 1)
    fwd_iat_std = fwd_iat_mean * rng.uniform(0.1, 1.0, size)
    fwd_iat_max = fwd_iat_mean * rng.uniform(1.5, 5.0, size)
    fwd_iat_min = fwd_iat_mean * rng.uniform(0.01, 0.5, size)
    bwd_iat_total = np.maximum(duration - fwd_iat_total, 0)
    bwd_iat_mean = bwd_iat_total / np.maximum(bwd_packets, 1)
    bwd_iat_std = bwd_iat_mean * rng.uniform(0.1, 1.0, size)
    bwd_iat_max = bwd_iat_mean * rng.uniform(1.5, 5.0, size)
    bwd_iat_min = bwd_iat_mean * rng.uniform(0.01, 0.5, size)

    fwd_max = np.clip(fwd_size * rng.uniform(1.1, 1.9, size), 0, 1500)
    fwd_min = np.clip(fwd_size * rng.uniform(0.15, 0.8, size), 0, 1500)
    bwd_max = np.clip(bwd_size * rng.uniform(1.1, 1.9, size), 0, 1500)
    bwd_min = np.clip(bwd_size * rng.uniform(0.15, 0.8, size), 0, 1500)
    pkt_mean = total_bytes / np.maximum(total_packets, 1)
    pkt_std = pkt_mean * rng.uniform(0.05, 0.5, size)

    syn = rng.binomial(1, syn_p, size)
    ack = rng.poisson(ack_l, size)
    psh = rng.binomial(1, psh_p, size)
    rst = rng.binomial(1, rst_p, size)
    fin = rng.binomial(1, fin_p, size)
    urg = rng.binomial(1, 0.005, size)

    active_mean = (duration * rng.beta(6 if attack else 2, 2 if attack else 4, size)) / np.maximum(
        1, total_packets * 0.15
    )
    idle_mean = (duration * rng.beta(1, 12 if attack else 5, size)) / np.maximum(
        1, total_packets * 0.10
    )

    return {
        "Destination Port": ports.astype(int),
        "Flow Duration": duration.round(),
        "Total Fwd Packets": fwd_packets.astype(int),
        "Total Backward Packets": bwd_packets.astype(int),
        "Total Length of Fwd Packets": fwd_bytes.round(),
        "Total Length of Bwd Packets": bwd_bytes.round(),
        "Fwd Packet Length Max": fwd_max.round(3),
        "Fwd Packet Length Min": fwd_min.round(3),
        "Fwd Packet Length Mean": fwd_size.round(3),
        "Fwd Packet Length Std": (fwd_size * rng.uniform(0.05, 0.45, size)).round(3),
        "Bwd Packet Length Max": bwd_max.round(3),
        "Bwd Packet Length Min": bwd_min.round(3),
        "Bwd Packet Length Mean": bwd_size.round(3),
        "Bwd Packet Length Std": (bwd_size * rng.uniform(0.05, 0.45, size)).round(3),
        "Flow Bytes/s": np.clip(total_bytes / seconds, 0, 1e12).round(3),
        "Flow Packets/s": np.clip(total_packets / seconds, 0, 1e12).round(3),
        "Flow IAT Mean": iat_mean.round(3),
        "Flow IAT Std": iat_std.round(3),
        "Flow IAT Max": iat_max.round(3),
        "Flow IAT Min": iat_min.round(3),
        "Fwd IAT Total": fwd_iat_total.round(3),
        "Fwd IAT Mean": fwd_iat_mean.round(3),
        "Fwd IAT Std": fwd_iat_std.round(3),
        "Fwd IAT Max": fwd_iat_max.round(3),
        "Fwd IAT Min": fwd_iat_min.round(3),
        "Bwd IAT Total": bwd_iat_total.round(3),
        "Bwd IAT Mean": bwd_iat_mean.round(3),
        "Bwd IAT Std": bwd_iat_std.round(3),
        "Bwd IAT Max": bwd_iat_max.round(3),
        "Bwd IAT Min": bwd_iat_min.round(3),
        "Fwd PSH Flags": psh,
        "Bwd PSH Flags": (rng.random(size) < 0.2).astype(int),
        "Fwd URG Flags": urg,
        "Bwd URG Flags": (rng.random(size) < 0.01).astype(int),
        "Fwd Header Length": fwd_packets * 20,
        "Bwd Header Length": bwd_packets * 20,
        "Fwd Packets/s": np.clip(fwd_packets / seconds, 0, 1e12).round(3),
        "Bwd Packets/s": np.clip(bwd_packets / seconds, 0, 1e12).round(3),
        "Min Packet Length": np.minimum(fwd_min, bwd_min).round(3),
        "Max Packet Length": np.maximum(fwd_max, bwd_max).round(3),
        "Packet Length Mean": pkt_mean.round(3),
        "Packet Length Std": pkt_std.round(3),
        "Packet Length Variance": (pkt_std**2).round(3),
        "FIN Flag Count": fin,
        "SYN Flag Count": syn,
        "RST Flag Count": rst,
        "PSH Flag Count": psh,
        "ACK Flag Count": ack,
        "URG Flag Count": urg,
        "CWE Flag Count": np.zeros(size, dtype=int),
        "ECE Flag Count": np.zeros(size, dtype=int),
        "Down/Up Ratio": (bwd_packets / np.maximum(fwd_packets, 1)).round(3),
        "Average Packet Size": pkt_mean.round(3),
        "Avg Fwd Segment Size": fwd_size.round(3),
        "Avg Bwd Segment Size": bwd_size.round(3),
        "Fwd Header Length.1": fwd_packets * 20,
        "Fwd Avg Bytes/Bulk": np.zeros(size),
        "Fwd Avg Packets/Bulk": np.zeros(size),
        "Fwd Avg Bulk Rate": np.zeros(size),
        "Bwd Avg Bytes/Bulk": np.zeros(size),
        "Bwd Avg Packets/Bulk": np.zeros(size),
        "Bwd Avg Bulk Rate": np.zeros(size),
        "Subflow Fwd Packets": fwd_packets.astype(int),
        "Subflow Fwd Bytes": fwd_bytes.round(),
        "Subflow Bwd Packets": bwd_packets.astype(int),
        "Subflow Bwd Bytes": bwd_bytes.round(),
        "Init_Win_bytes_forward": init_fwd,
        "Init_Win_bytes_backward": init_bwd,
        "act_data_pkt_fwd": (fwd_packets * rng.uniform(0.6, 0.95, size)).round(),
        "min_seg_size_forward": seg,
        "Active Mean": active_mean.round(3),
        "Active Std": (active_mean * rng.uniform(0.1, 0.9, size)).round(3),
        "Active Max": (active_mean * rng.uniform(1.2, 3.0, size)).round(3),
        "Active Min": (active_mean * rng.uniform(0.05, 0.7, size)).round(3),
        "Idle Mean": idle_mean.round(3),
        "Idle Std": (idle_mean * rng.uniform(0.1, 0.9, size)).round(3),
        "Idle Max": (idle_mean * rng.uniform(1.2, 3.0, size)).round(3),
        "Idle Min": (idle_mean * rng.uniform(0.05, 0.7, size)).round(3),
    }


def generate_demo_dataset(
    rows: int = 12_000,
    attack_fraction: float = 0.18,
    seed: int = 42,
) -> pd.DataFrame:
    rows = max(300, int(rows))
    attack_fraction = float(np.clip(attack_fraction, 0.02, 0.6))
    attack_rows = max(2, int(round(rows * attack_fraction)))
    benign_rows = max(2, rows - attack_rows)

    rng = np.random.default_rng(seed)
    benign = pd.DataFrame(_generate(rng, benign_rows, attack=False))
    attack = pd.DataFrame(_generate(rng, attack_rows, attack=True))
    benign[LABEL_COLUMN] = "BENIGN"
    attack[LABEL_COLUMN] = "DDoS"
    frame = pd.concat([benign, attack], ignore_index=True)

    noise = max(1, int(round(len(frame) * 0.012)))
    indices = rng.choice(len(frame), size=noise, replace=False)
    frame.loc[indices, LABEL_COLUMN] = frame.loc[indices, LABEL_COLUMN].map(
        {"BENIGN": "DDoS", "DDoS": "BENIGN"}
    )

    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return frame[FEATURE_NAMES + [LABEL_COLUMN]]
