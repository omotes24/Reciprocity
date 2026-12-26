"""The law on other scales than the logarithm, and in coordinates that another state than the training images makes equal (Section 4.6).

    python scripts/scale.py --model l6svhn [--powers -1,-0.75,...,1]      -> results/<model>_scale.json

power p: (C^p - 1) / p instead of log C (p = 0), without its trace.  Coordinates: "training" (the training images have covariance 1), "balance" (the state of
balance of all sets together has covariance 1).  For every pair of the two: change, error and the explained share of the law, one set broken and both.
"""

import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.data import CODE, RUNS
from reciprocity.law import Network, summary
from reciprocity.names import BALANCE, TEN
from products import moments, root

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--powers", default="-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1")
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder, device, powers = a.folder or f"{RUNS}/{a.model}", torch.device(a.device), [float(x) for x in a.powers.split(",")]
    meta = json.load(open(f"{folder}/meta.json"))
    K, items, C = meta["K"], [(s, c) for s, m in meta["sets"].items() for c in ["I", *TEN, BALANCE] if m["n"] / 2 > 1.2 * meta["K"]], {}
    for s, c in items:
        y = torch.from_numpy(np.load(f"{folder}/{s}@{c}.npy"))
        half = torch.from_numpy(np.random.RandomState(2 if s == "S" else 5).permutation(len(y)) % 2)
        for i in (0, 1):
            C[s, c, i] = moments(y[half == i].to(device).float())[1].cpu()
    states = [C[s, BALANCE, i] for s, c in items if c == BALANCE for i in (0, 1)]
    out = dict(model=a.model, powers=powers, coordinates={})
    for name, W in {"training": torch.eye(K).double(), "balance": root((sum(states) / len(states)).to(device)).cpu()}.items():
        out["coordinates"][name], halves = {}, {q: ([], []) for q in powers}
        for s, c in items:
            for i in (0, 1):
                w, v = torch.linalg.eigh((W @ C[s, c, i] @ W).to(device))
                w = w.clamp_min(1e-9)
                for q in powers:
                    f = w.log() if q == 0 else (w**q - 1) / q
                    halves[q][i].append(((v * (f - f.mean())) @ v.T).float().cpu())
        for q in powers:
            first, second = (torch.stack(h).view(len(items), -1) for h in halves[q])
            g = sum((first[:, r : r + 65536].to(device).double() @ second[:, r : r + 65536].to(device).double().T).cpu() for r in range(0, K * K, 65536)).numpy()
            with tempfile.TemporaryDirectory() as t:
                np.savez(f"{t}/{a.model}_law.npz", names=np.array([f"{s}@{c}" for s, c in items]), K=K, gram=(g + g.T) / 2, anti=(g - g.T) / 2)
                net = Network(a.model, folder=t)
                out["coordinates"][name][f"{q:g}"] = dict(one=summary(net.one_side()), both=summary(net.both_sides()))
            print(name, q, out["coordinates"][name][f"{q:g}"]["one"], flush=True)
    json.dump(out, open(f"{CODE}/results/{a.model}_scale.json", "w"), indent=1)
