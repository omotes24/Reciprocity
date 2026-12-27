"""A linear read-out of the ten classes of CIFAR-10, fitted on training images under one change and tested on test images under another (Section 9.3).

    python scripts/readout.py --model small_10M        -> results/<model>_readout.json: accuracy[change of the training images][change of the test images]

Least squares without regularization.  Needs runs/<model>/ of a network whose training images are CIFAR-10, and data/npy/cifar10_{train,test}_y.npy.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.data import CODE, NPY, RUNS
from reciprocity.names import BALANCE, TEN

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder, device, changes = a.folder or f"{RUNS}/{a.model}", torch.device(a.device), ["I", *TEN, BALANCE]
    load = lambda s, c: torch.from_numpy(np.load(f"{folder}/{s}@{c}.npy")).to(device).float()
    label, wanted = (torch.from_numpy(np.load(f"{NPY}/cifar10_{s}_y.npy").astype(np.int64)).to(device) for s in ("train", "test"))
    target, tests, accuracy = torch.eye(10, device=device)[label], {c: load("cifar10_test", c) for c in changes}, {}
    for c in changes:
        x = load("S", c)
        center = x.mean(0)
        x = (x - center).double()
        w, v = torch.linalg.eigh(x.T @ x)
        kept = w > w[-1] * 1e-10
        weights = ((v[:, kept] / w[kept]) @ (v[:, kept].T @ (x.T @ (target - target.mean(0)).double()))).float()
        accuracy[c] = {b: float((((y - center) @ weights + target.mean(0)).argmax(1) == wanted).float().mean()) for b, y in tests.items()}
        print(a.model, "training images", c, {b: round(100 * v, 1) for b, v in accuracy[c].items()}, flush=True)
    json.dump(accuracy, open(f"{CODE}/results/{a.model}_readout.json", "w"), indent=1)
