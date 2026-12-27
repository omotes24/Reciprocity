"""The same for other ways of seeing an image than the five diffusion models (Sections 4.4 and 7.3, Table 3).  For all layers of VGG16 and DINOv2: layers.py.

    python scripts/other_networks.py --see pixels | small | small-patches | small-transposed | small-labels | vgg-last | dino-last [--million 10] [--sets ...]
    then:  python scripts/products.py --model <name> --axes 1

pixels      the values of all pixels                                                                   training images: CIFAR-10
small       a small diffusion model of CIFAR-10 after so many million images, 0: random weights,       training images: CIFAR-10
            read as the five models are;  small-patches, small-transposed: the same network, trained on changed images;  small-labels: trained to name
            the classes (train/diffusion.py)
vgg-last    VGG16, trained with the labels of ImageNet: channel means of the last convolution          training images: ImageNet-64, enlarged to 128 x 128
dino-last   DINOv2 ViT-B/14, trained without labels: the class token                                   training images: ImageNet-64, enlarged to 112 x 112
-> $RECIPROCITY_ROOT/runs/<name>/, name = pixels, small_0M ... small_10M, small_patches, small_transposed, small_labels, vgg_last, dino_last
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [CODE, f"{CODE}/train"]
from reciprocity import models
from reciprocity.axes import Axes
from reciprocity.changes import Changes
from reciprocity.data import CKPT, CONFIG, RUNS, SETS, array, drawn, noise_level, to_tensor
from reciprocity.features import Features
from reciprocity.names import BALANCE, TEN

SETS64 = "in64_imagenet_test in64_mnist_rgb in64_places365 in64_gtsrb_test in64_food101_test in64_celeba_test in64_eurosat in64_openimage_o in64_stl10_test".split()


def pixels(device):
    return (lambda x: x.reshape(len(x), -1)), [3072], 4000


def small(device, million=10, folder="small"):
    file = f"{CKPT}/{folder}/{'final' if million in (0, 10) else f'snapshot_{million:g}M'}.pt"
    den, net = models.load("own", file, device)
    if million == 0:
        from unet import EDMNet

        torch.manual_seed(0)
        net = EDMNet(torch.load(file, map_location="cpu", weights_only=False)["cfg"]).to(device).eval().requires_grad_(False)
        den = models.Denoiser(lambda y, sigma: net(y, sigma))
    f = Features(den, net, to_tensor(array("cifar10_train")[:2], device), noise_level(CONFIG["edmc10"]["noise"]), compiled=False)
    return f, f.columns, 600


def enlarged(net, size, device, centred=False):
    """the network after the preprocessing of ImageNet, for images of `size` pixels;  centred: it takes values from -1 to 1 instead"""
    mean, std = (torch.tensor(v, device=device)[None, :, None, None] for v in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))

    @torch.no_grad()
    def f(x):
        with torch.autocast("cuda", dtype=torch.float16):
            x = F.interpolate(x, size=size, mode="bicubic", antialias=True)
            return net(x if centred else (x * 0.5 + 0.5 - mean) / std)

    return f


def vgg(device):
    import torchvision

    net = torchvision.models.vgg16(weights="IMAGENET1K_V1").features.to(device).eval().requires_grad_(False)
    f = enlarged(net, 128, device)
    return (lambda x: f(x).float().mean((2, 3))), [512], 200


def dino(device):
    f = enlarged(torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval().requires_grad_(False), 112, device)
    return (lambda x: f(x).float()), [768], 200


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--see", required=True, choices=["pixels", "small", "small-patches", "small-transposed", "small-labels", "vgg-last", "dino-last"])
    p.add_argument("--million", type=float, default=10, help="of --see small: how many million images the network has been shown")
    p.add_argument("--sets", default="")
    p.add_argument("--images", type=int, default=10000)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    start, device, name = time.time(), torch.device(a.device), a.see.replace("-", "_") + (f"_{a.million:g}M" if a.see == "small" else "")
    feature, columns, batch = small(device, a.million, name if a.see != "small" else "small") if a.see.startswith("small") else {"pixels": pixels, "vgg-last": vgg, "dino-last": dino}[a.see](device)
    out, change, changes = f"{RUNS}/{name}", Changes(device), ["I", *TEN, BALANCE, "X"]
    os.makedirs(out, exist_ok=True)
    train = array(CONFIG["in64" if a.see in ("vgg-last", "dino-last") else "edmc10"]["train"])

    def read(images, index, c, then):
        return torch.cat([then(feature(change(to_tensor(np.stack([images[int(i)] for i in index[b : b + batch]]), device), c)).float()).half().cpu() for b in range(0, len(index), batch)])

    everything = drawn(len(train), 50000, 1)
    axes = Axes(read(train, everything, "I", lambda v: v), columns, device)
    meta = dict(model=name, K=axes.K, columns=axes.columns, sets={})
    for s in ["S", *(a.sets.split(",") if a.sets else SETS64 if a.see in ("vgg-last", "dino-last") else SETS["edmc10"])]:
        images = train if s == "S" else array(s)
        index = everything if s == "S" else drawn(len(images), a.images, 4)
        for c in changes:
            np.save(f"{out}/{s}@{c}.npy", read(images, index, c, axes).numpy())
        meta["sets"][s] = dict(n=len(index), changes=changes)
        json.dump(meta, open(f"{out}/meta.json", "w"))
        print(name, "K", axes.K, s, len(index), f"{time.time() - start:.0f}s", flush=True)
    change.pool.close()
