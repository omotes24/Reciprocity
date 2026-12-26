"""A classifier and a self-supervised network, layer by layer and with all layers together (Sections 4.4, 6.4 and 6.5).

    python scripts/layers.py --see vgg | dino [--untrained]        -> results/<see>_<layer>_law.npz, results/<see>_all_law.npz  (<see>0 for --untrained)

vgg    VGG16, trained with the labels of ImageNet: the last maps of its five stages            images: ImageNet-64, enlarged to 128 x 128
dino   DINOv2 ViT-B/14, trained without labels: the 64 image tokens after blocks 3, 6, 9, 12   images: ImageNet-64, enlarged to 112 x 112
Every channel gives u and w, as in the diffusion models (reciprocity/features.py).  The inner products are those of scripts/products.py.
--untrained: the weights are drawn as at the start of the training.  With DINOv2's layer scale of 1e-5 the blocks then still leave the tokens as they are, so one block is read.
The coordinates stay in memory (about 10 GB).
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.axes import Axes
from reciprocity.changes import Changes
from reciprocity.data import CODE, CONFIG, array, drawn, to_tensor
from reciprocity.features import describe
from reciprocity.names import BALANCE, TEN
from other_networks import SETS64, enlarged
from products import logarithm, moments, root

CHANGES = ["I", *TEN, BALANCE, "X"]


def forget(net, see):
    """weights as at the start of the training: the schemes of torchvision (VGG16) and of DINOv2"""
    init = torch.nn.init
    torch.manual_seed(0)
    for m in net.modules():
        if isinstance(m, torch.nn.Conv2d) and see == "vgg":
            init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            init.zeros_(m.bias)
        elif isinstance(m, torch.nn.Linear):
            init.trunc_normal_(m.weight, std=0.02)
            m.bias is not None and init.zeros_(m.bias)
        elif isinstance(m, torch.nn.LayerNorm):
            m.reset_parameters()
        elif type(m).__name__ == "LayerScale":
            m.gamma.data.fill_(1e-5)
    if see == "dino":
        net.patch_embed.proj.reset_parameters()
        init.trunc_normal_(net.pos_embed, std=0.02)
        init.normal_(net.cls_token, std=1e-6)


def network(see, device, untrained=False):
    """f(x) -> the features of all layers, their names"""
    maps = {}
    if see == "vgg":
        import torchvision

        net = torchvision.models.vgg16(weights="IMAGENET1K_V1").features
        places = dict(conv1_2=net[3], conv2_2=net[8], conv3_3=net[15], conv4_3=net[22], conv5_3=net[29])
        shape = lambda h: h
    else:
        net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        places = {f"block{b}": net.blocks[b - 1] for b in ((12,) if untrained else (3, 6, 9, 12))}
        shape = lambda h: h[:, 1:].transpose(1, 2)[..., None]  # the tokens of the image as a map
    if untrained:
        forget(net, see)
    for name, module in places.items():
        module.register_forward_hook(lambda _, __, out, name=name: maps.__setitem__(name, describe(shape(out))))
    f = enlarged(net.to(device).eval().requires_grad_(False), 128 if see == "vgg" else 112, device)

    def features(x):
        f(x)
        return torch.cat([part for name in places for part in maps[name]], 1), [part.shape[1] for name in places for part in maps[name]]

    return features, list(places)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--see", required=True, choices=["vgg", "dino"])
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--sets", default="")
    p.add_argument("--train", type=int, default=40000)
    p.add_argument("--images", type=int, default=10000)
    p.add_argument("--out", default=f"{CODE}/results")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    start, device = time.time(), torch.device(a.device)
    features, layers = network(a.see, device, a.untrained)
    train, change, coordinates = array(CONFIG["in64"]["train"]), Changes(device), {}
    pick = lambda images, index: to_tensor(np.stack([images[int(i)] for i in index]), device)
    index = drawn(len(train), a.train, 1)
    v = [features(pick(train, index[b : b + 256])) for b in range(0, len(index), 256)]
    axes = Axes(torch.cat([x.half().cpu() for x, _ in v]), v[0][1], device, whitened=False)
    del v
    for s in ["S", *(a.sets.split(",") if a.sets else SETS64)]:
        images = train if s == "S" else array(s)
        chosen = index if s == "S" else drawn(len(images), a.images, 4)
        rows = []
        for b in range(0, len(chosen), 32):
            x = pick(images, chosen[b : b + 32])
            rows.append(axes(features(torch.cat([change(x, c) for c in CHANGES]))[0]).view(len(CHANGES), len(x), -1).half().cpu())
        for c, y in zip(CHANGES, torch.cat(rows, 1)):
            coordinates[s, c] = y.clone()
        print(a.see, "K", axes.K, s, len(chosen), f"{time.time() - start:.0f}s", flush=True)
    change.pool.close()

    ends = np.cumsum([0] + axes.columns)
    columns = {n: slice(int(ends[2 * i]), int(ends[2 * i + 2])) for i, n in enumerate(layers)} | {"all": slice(0, axes.K)}
    for name, q in columns.items():
        W = root(moments(coordinates["S", "I"][:, q].to(device).float())[1])  # covariance 1 for the training images
        halves, items = ([], []), list(coordinates)
        for s, c in items:
            y = coordinates[s, c][:, q]
            half = torch.from_numpy(np.random.RandomState(2 if s == "S" else 5).permutation(len(y)) % 2)
            for i in (0, 1):
                halves[i].append(logarithm(W @ moments(y[half == i].to(device).float())[1] @ W).float().cpu().flatten())
        first, second = (torch.stack(h) for h in halves)
        g = sum((first[:, r : r + 65536].to(device).double() @ second[:, r : r + 65536].to(device).double().T).cpu() for r in range(0, first.shape[1], 65536)).numpy()
        np.savez_compressed(f"{a.out}/{a.see}{'0' if a.untrained else ''}_{name}_law.npz", names=np.array([f"{s}@{c}" for s, c in items]), n=np.array([len(y) for y in coordinates.values()]), K=len(W), gram=(g + g.T) / 2, anti=(g - g.T) / 2)
        print(name, "K", len(W), f"{time.time() - start:.0f}s", flush=True)
