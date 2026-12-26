"""Reads the training images and all sets of images under every change, and writes their coordinates y.

    python scripts/read.py --model l6svhn [--changes I,T,UD,...] [--more P25,L25,P25+L25,...] [--train 50000] [--images 10000] [--batch 768]

-> $RECIPROCITY_ROOT/runs/<model>/<set>@<change>.npy [n, K] in half precision (the training images: S@<change>.npy), and meta.json.
The same images of a set serve all changes.  --batch: versions of images in one batch of the GPU;  --more: changes of the training images alone.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.axes import Axes
from reciprocity.changes import Changes
from reciprocity.data import CONFIG, RUNS, SETS, array, drawn, network, noise_level, to_tensor
from reciprocity.features import Features
from reciprocity.names import ALL

BATCH = {"edmc10": 384, "l6svhn": 768, "dpceleba": 255, "in64": 170, "fmnist": 768}


def read(images, index, names, feature, change, coordinates, files, batch, say):
    n = max(1, batch // len(names))
    for a in range(0, len(index), n):
        x = to_tensor(np.stack([images[int(i)] for i in index[a : a + n]]), change.device)
        m = len(x)
        x = torch.cat([x, x[-1:].expand(n - m, -1, -1, -1)]) if m < n else x  # every batch has the same size
        y = coordinates(feature(torch.cat([change(x, c) for c in names]))).view(len(names), n, -1)[:, :m].half().cpu().numpy()
        for c, name in enumerate(names):
            files[name][a : a + m] = y[c]
    print(say, len(index), "images,", len(names), "changes", f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(CONFIG))
    p.add_argument("--changes", default=",".join(ALL))
    p.add_argument("--more", default="")
    p.add_argument("--train", type=int, default=0, help="training images; 0: 50,000, and 40,000 of ImageNet-64")
    p.add_argument("--images", type=int, default=10000)
    p.add_argument("--sets", default="")
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--plain", action="store_true", help="without torch.compile")
    a = p.parse_args()
    start, key, device, torch.backends.cudnn.benchmark = time.time(), a.model, torch.device(a.device), True
    out, batch = a.out or f"{RUNS}/{key}", a.batch or BATCH[key]
    os.makedirs(out, exist_ok=True)
    train = array(CONFIG[key]["train"])
    den, net = network(key, device)
    feature = Features(den, net, to_tensor(train[:2], device), noise_level(CONFIG[key]["noise"]), compiled=not a.plain)

    # the axes, from the training images as they are
    index = drawn(len(train), 50000, 0)
    v = torch.cat([feature(to_tensor(np.stack([train[int(i)] for i in index[b : b + batch]]), device)).half().cpu() for b in range(0, len(index) // batch * batch, batch)])
    axes = Axes(v, feature.columns, device)
    print("axes", axes.columns, "K", axes.K, f"{time.time() - start:.0f}s", flush=True)
    del v

    change, meta = Changes(device), dict(model=key, K=axes.K, columns=axes.columns, sets={})
    names = a.changes.split(",")
    train_index = index[drawn(len(index), a.train or (40000 if key == "in64" else 50000), 1)]
    for s, images, chosen, wanted in [("S", train, train_index, names + [c for c in a.more.split(",") if c])] + [(s, array(s), None, names) for s in (a.sets.split(",") if a.sets else SETS[key])]:
        chosen = drawn(len(images), a.images, 4) if chosen is None else chosen
        files = {c: np.lib.format.open_memmap(f"{out}/{s}@{c}.npy", "w+", np.float16, (len(chosen), axes.K)) for c in wanted}
        read(images, chosen, wanted, feature, change, axes, files, batch, s)
        meta["sets"][s] = dict(n=len(chosen), changes=wanted)
        json.dump(meta, open(f"{out}/meta.json", "w"))
    change.pool.close()
