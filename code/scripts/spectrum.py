"""The eigenvalues of the structure of the training images (Section 3.4).

    python scripts/spectrum.py --model l6svhn        -> results/<model>_spectrum.json

Needs runs/<model>/S@I.npy and S@P100+LO.npy (scripts/read.py).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.data import CODE, RUNS
from reciprocity.names import BALANCE
from products import logarithm, moments

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder = a.folder or f"{RUNS}/{a.model}"
    L = {c: logarithm(moments(torch.from_numpy(np.load(f"{folder}/S@{c}.npy")).to(a.device).float())[1]) for c in ("I", BALANCE)}
    values = torch.linalg.eigvalsh(L[BALANCE] - L["I"]).flip(0).tolist()
    json.dump([round(v, 4) for v in values], open(f"{CODE}/results/{a.model}_spectrum.json", "w"))
    print(a.model, len(values), "eigenvalues from", round(values[0], 2), "to", round(values[-1], 2))
