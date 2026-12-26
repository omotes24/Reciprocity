"""The inner products of the logarithms of all covariance matrices (Section 3, Appendix C): all that the numbers of the paper need.

    python scripts/products.py --model l6svhn [--axes 1,0.5,0.25] [--in FOLDER] [--out results]

C: the covariance matrix of the coordinates y of a set under a change;  L = log C without its trace.  Every set is cut into two halves without common
images, the same cut for all changes.  With L1 and L2 from the two halves,

    gram[i, j] = (tr L1_i L2_j + tr L2_i L1_j) / 2          anti[i, j] = (tr L1_i L2_j - tr L2_i L1_j) / 2   (the size of the noise of gram)

-> results/<model>_law.npz: names (<set>@<change>, S: the training images), n, K, gram, anti;  <model>_law_0.5.npz, ...: with the leading share of the axes
of every part of the features;  <model>_mean.npz: the same for the means of the coordinates in which the state of balance of all sets has mean 0 and covariance 1.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.data import CODE, RUNS
from reciprocity.names import BALANCE


def moments(y):
    m = y.double().mean(0)
    y = y - m.float()
    return m, sum((c.T @ c).double() for c in y.split(5000)) / len(y)


def logarithm(C):
    w, v = torch.linalg.eigh(C)
    l = w.clamp_min(1e-12).log()
    return (v * (l - l.mean())) @ v.T


def root(C):
    """C^(-1/2)"""
    w, v = torch.linalg.eigh(C)
    return (v * w.clamp_min(1e-9).rsqrt()) @ v.T


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--axes", default="1,0.5,0.25")
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--out", default=f"{CODE}/results")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder, device, start = a.folder or f"{RUNS}/{a.model}", torch.device(a.device), time.time()
    meta = json.load(open(f"{folder}/meta.json"))
    K, parts, shares = meta["K"], meta["columns"], [float(x) for x in a.axes.split(",")]
    items = [(s, c) for s, m in meta["sets"].items() for c in m["changes"] if m["n"] / 2 > 1.2 * K]  # a covariance matrix needs more images than axes
    M, starts = len(items), np.cumsum([0] + parts)
    kept = {f: torch.from_numpy(np.concatenate([np.arange(round(k * f)) + b for k, b in zip(parts, starts)])).to(device) for f in shares}
    logs = {f: [torch.empty(M, len(q), len(q)) for _ in (0, 1)] for f, q in kept.items()}
    means, balance, n_of = torch.zeros(2, M, K).double(), [], []
    for j, (s, c) in enumerate(items):
        y = torch.from_numpy(np.load(f"{folder}/{s}@{c}.npy"))
        half = torch.from_numpy(np.random.RandomState(2 if s == "S" else 5).permutation(len(y)) % 2)
        n_of.append(len(y))
        for i in (0, 1):
            means[i, j], C = moments(y[half == i].to(device).float())
            if c == BALANCE:
                balance.append(C + means[i, j].to(device)[:, None] * means[i, j].to(device)[None])
            for f, q in kept.items():
                logs[f][i][j] = logarithm(C if f == 1 else C[q][:, q]).float().cpu()
        if j % 50 == 0:
            print(j, "of", M, f"{time.time() - start:.0f}s", flush=True)

    names = np.array([f"{s}@{c}" for s, c in items])
    os.makedirs(a.out, exist_ok=True)

    def save(tag, g, k):
        np.savez_compressed(f"{a.out}/{a.model}_{tag}.npz", names=names, n=np.array(n_of), K=k, gram=(g + g.T) / 2, anti=(g - g.T) / 2)

    for f, halves in logs.items():
        first, second = (h.view(M, -1) for h in halves)
        g = sum((first[:, r : r + 65536].to(device).double() @ second[:, r : r + 65536].to(device).double().T).cpu() for r in range(0, first.shape[1], 65536))
        save("law" if f == 1 else f"law_{f:g}", g.numpy(), len(kept[f]))
    center = means[:, [j for j, (_, c) in enumerate(items) if c == BALANCE]].mean((0, 1))
    z = (means - center) @ root(sum(balance) / len(balance) - center.to(device)[:, None] * center.to(device)[None]).cpu()
    save("mean", (z[0] @ z[1].T).numpy(), K)
    print(M, "sets under a change,", K, "axes", f"{time.time() - start:.0f}s")
