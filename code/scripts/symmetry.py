"""Three symmetries, image by image and set by set (Section 6.3, Table 4).

    python scripts/symmetry.py --model l6svhn        -> results/<model>_symmetry.json

Image by image: how much of the variance of the coordinates z of a changed image can be had from those of the image itself.
unchanged   z(g(x)) = z(x), the network is invariant
rotated     z(g(x)) = U z(x) with the best orthogonal matrix U, the network is equivariant
linear      z(g(x)) = W z(x) with the best matrix W
For the five changes that are one map g; fitted on one half of the training images, measured on the other.

Set by set: the overlap <aX, Y> of a changed set with another set, for all pairs of sets, from
rotated     C(aX) = U C(X) U^T
linear      C(aX) = W C(X) W^T + R,  R: the covariance matrix of what W leaves of the training images
law         <X, aY>
in the same normalisation as reciprocity/law.py.  "before": <X, Y>, what an invariant network would give.
Needs runs/<model>/<set>@<change>.npy (scripts/read.py).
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
from reciprocity.names import BALANCE, TEN
from products import logarithm, moments

FLIPS = ("T", "UD", "M", "Q2", "HS")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="folder", default="")
    p.add_argument("--out", default=f"{CODE}/results")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    folder, device, start = a.folder or f"{RUNS}/{a.model}", torch.device(a.device), time.time()
    load = lambda s, c: torch.from_numpy(np.load(f"{folder}/{s}@{c}.npy"))

    # the maps, from the training images
    x = load("S", "I").to(device).float()
    fit = torch.from_numpy(np.random.RandomState(11).permutation(len(x)) % 2).to(device).bool()
    split = lambda y: (y[fit] - y[fit].mean(0), y[~fit] - y[fit].mean(0))
    x1, x2 = split(x)
    cholesky, images, maps = torch.linalg.cholesky(x1.T.double() @ x1.double()), {}, {}
    for c in TEN:
        y1, y2 = split(load("S", c).to(device).float())
        both = x1.T.double() @ y1.double()
        u, _, v = torch.linalg.svd(both)
        U, W = u @ v, torch.cholesky_solve(both, cholesky)
        left = y2 - x2 @ W.float()
        maps[c] = U, W, moments(left)[1]
        if c in FLIPS:
            explained = lambda rest: 1 - float(rest.double().square().sum() / y2.double().square().sum())
            images[c] = dict(unchanged=explained(y2 - x2), rotated=explained(y2 - x2 @ U.float()), linear=explained(left))
            print(a.model, c, {k: round(q, 3) for k, q in images[c].items()}, f"{time.time() - start:.0f}s", flush=True)
    del x, x1, x2, y1, y2, left

    # the sets
    meta = json.load(open(f"{folder}/meta.json"))
    sets = [s for s, m in meta["sets"].items() if m["n"] / 2 > 1.2 * meta["K"]]

    def halves(s, c):
        y = load(s, c)
        half = torch.from_numpy(np.random.RandomState(2 if s == "S" else 5).permutation(len(y)) % 2)
        return [moments(y[half == i].to(device).float())[1] for i in (0, 1)]

    intact, balance = {s: halves(s, "I") for s in sets}, {s: [logarithm(C) for C in halves(s, BALANCE)] for s in sets}
    logs = {s: [logarithm(C) for C in intact[s]] for s in sets}
    G = [torch.stack([(balance[s][i] - logs[s][i]).float().flatten() for s in sets]) for i in (0, 1)]
    with_all = lambda pair: ((G[1] @ pair[0].float().flatten() + G[0] @ pair[1].float().flatten()) / 2).double().cpu().numpy()  # the two factors from halves without common images
    before = np.stack([with_all([g[i] for g in G]) for i in range(len(sets))])
    size = np.sqrt(np.diag(before))
    table = lambda rows: (np.stack(rows) / size[:, None] / size[None]).tolist()
    out = dict(images=images, sets=dict(names=sets, before=(before / size[:, None] / size[None]).tolist(), measured={}, rotated={}, linear={}))
    for c in TEN:
        U, W, R = maps[c]
        rows = dict(measured=[], rotated=[], linear=[])
        for s in sets:
            origin = balance[s]
            rows["measured"].append(with_all([origin[i] - logarithm(C) for i, C in enumerate(halves(s, c))]))
            rows["rotated"].append(with_all([origin[i] - U.T @ logs[s][i] @ U for i in (0, 1)]))
            rows["linear"].append(with_all([origin[i] - logarithm(W.T @ intact[s][i] @ W + R) for i in (0, 1)]))
        for k, r in rows.items():
            out["sets"][k][c] = table(r)
        m, w = np.array(out["sets"]["measured"][c]), np.array(out["sets"]["before"])
        off = ~np.eye(len(sets), dtype=bool)
        share = lambda guess: 1 - np.mean((m - guess)[off] ** 2) / np.mean((m - w)[off] ** 2)
        print(a.model, c, "sets: rotated %.3f linear %.3f law %.3f" % (share(np.array(out["sets"]["rotated"][c])), share(np.array(out["sets"]["linear"][c])), share(m.T)), f"{time.time() - start:.0f}s", flush=True)
        json.dump(out, open(f"{a.out}/{a.model}_symmetry.json", "w"))
