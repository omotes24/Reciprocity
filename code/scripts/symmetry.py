"""Three symmetries, image by image (Section 6.1, Table 3): how much of the coordinates of a changed image can be had from those of the image itself.

    python scripts/symmetry.py --model l6svhn        -> results/<model>_symmetry.json

unchanged   z(g(x)) = z(x), the network is invariant
rotated     z(g(x)) = U z(x) with the best orthogonal matrix U, the network is equivariant
linear      z(g(x)) = W z(x) with the best matrix W
Shares of the variance, for the five changes that are one map: fitted on one half of the training images, measured on the other.
Needs runs/<model>/S@<change>.npy (scripts/read.py).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.data import CODE, RUNS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder, device = a.folder or f"{RUNS}/{a.model}", torch.device(a.device)
    load = lambda c: torch.from_numpy(np.load(f"{folder}/S@{c}.npy")).to(device).float()
    x = load("I")
    fit = torch.from_numpy(np.random.RandomState(11).permutation(len(x)) % 2).to(device).bool()
    split = lambda y: (y[fit] - y[fit].mean(0), y[~fit] - y[fit].mean(0))
    x1, x2 = split(x)
    cholesky, out = torch.linalg.cholesky(x1.T.double() @ x1.double()), {}
    for c in ("T", "UD", "M", "Q2", "HS"):
        y1, y2 = split(load(c))
        both = x1.T.double() @ y1.double()
        u, _, v = torch.linalg.svd(both)
        explained = lambda guess: 1 - float((y2 - guess).double().square().sum() / y2.double().square().sum())
        out[c] = dict(unchanged=explained(x2), rotated=explained(x2 @ (u @ v).float()), linear=explained(x2 @ torch.cholesky_solve(both, cholesky).float()))
        print(a.model, c, {k: round(v, 3) for k, v in out[c].items()}, flush=True)
    json.dump(out, open(f"{CODE}/results/{a.model}_symmetry.json", "w"), indent=1)
