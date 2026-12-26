"""Telling images of other kinds from images of the kind that was learned (Section 7.3): break the image that is judged, or break the training images in advance.

    python scripts/judge.py --model l6svhn      -> results/<model>_judge.json

v(y, G) = y' G y / |y|^2: how much one image with the features y breaks the structure G.  G: the structure of the training images, G_a: what the change a leaves of it.
    judged   v(y(x), G) - v(y(a x), G)       the image is broken, and read once more for every change
    known    v(y(x), G) - v(y(x), G_a)       the training images are broken;  one reading of the image serves all changes
AUROC (images of the set against the test images of the kind that was learned), for every set and every change, and for the mean over the ten changes.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.data import CODE, CONFIG, RUNS
from reciprocity.names import BALANCE, TEN
from products import logarithm, moments


def broken_by(y, G):
    return ((y @ G) * y).sum(1) / y.pow(2).sum(1)


def auroc(known, other):
    """the probability that an image of `other` has the larger value, half for ties"""
    _, place, count = torch.unique(torch.cat([known, other]).double(), return_inverse=True, return_counts=True)
    rank = (count.cumsum(0) - (count - 1) / 2)[place]
    return float((rank[len(known) :].sum() - len(other) * (len(other) + 1) / 2) / (len(known) * len(other)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder, device, known_set = a.folder or f"{RUNS}/{a.model}", torch.device(a.device), CONFIG[a.model]["id_set"]
    read = lambda s, c: torch.from_numpy(np.load(f"{folder}/{s}@{c}.npy")).to(device).float()
    L = {c: logarithm(moments(read("S", c))[1]) for c in ["I", *TEN, BALANCE]}
    G = {c: (L[BALANCE] - L[c]).float() for c in ["I", *TEN]}
    mean, values = read("S", "I").mean(0), {}
    for s in json.load(open(f"{folder}/meta.json"))["sets"]:
        if s != "S":
            y = read(s, "I") - mean
            plain = broken_by(y, G["I"])
            values[s] = {"plain": plain, **{f"known {c}": plain - broken_by(y, G[c]) for c in TEN}, **{f"judged {c}": plain - broken_by(read(s, c) - mean, G["I"]) for c in TEN}}
            for k in ("known", "judged"):
                values[s][f"{k} all"] = sum(values[s][f"{k} {c}"] for c in TEN) / len(TEN)
    out = {s: {k: auroc(values[known_set][k], v[k]) for k in v} for s, v in values.items() if s != known_set}
    json.dump(out, open(f"{CODE}/results/{a.model}_judge.json", "w"), indent=1)
    for k in ("plain", "known all", "judged all"):
        print(f"{k:12s} {100 * np.mean([r[k] for r in out.values()]):.1f}")
