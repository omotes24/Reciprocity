"""Configurations, arrays of images and the sets of images that every network sees.

$RECIPROCITY_ROOT/data/npy/<name>.npy  images, uint8, [N, H, W, 3] or [N, H, W]  (data_prep/)
$RECIPROCITY_ROOT/ckpt/                checkpoints, under the file names of configs/models.json
$RECIPROCITY_ROOT/runs/                what the scripts write
"""

import json
import math
import os
from statistics import NormalDist

import numpy as np
import torch

from . import models

CODE, ROOT = models.CODE, models.ROOT
NPY, CKPT, RUNS = f"{ROOT}/data/npy", f"{ROOT}/ckpt", f"{ROOT}/runs"
CONFIG = json.load(open(f"{CODE}/configs/models.json"))
KEYS = list(CONFIG)

NATURAL = "cifar100_test textures tin_val lsun_fix imagenet_fix imagenet32_val places365_val stl10_test food101_test gtsrb_test eurosat caltech101 mnist_rgb32"
SETS = {
    "edmc10": f"cifar10_test svhn_test celeba_test {NATURAL}".split(),
    "l6svhn": f"svhn_test cifar10_test celeba_test {NATURAL}".split(),
    "dpceleba": f"celeba_test cifar10_test svhn_test {NATURAL}".split(),
    "in64": "in64_imagenet_test in64_mnist_rgb in64_places365 in64_gtsrb_test in64_celeba_test in64_eurosat in64_ssb_hard in64_food101_test in64_inaturalist in64_openimage_o in64_stl10_test in64_caltech101".split(),
    "fmnist": "g32_fmnist_test g32_mnist_test g32_kmnist_test g32_omniglot_eval g32_notmnist g32_emnist_letters g32_k49 g32_gtsrb_gray g32_svhn_gray g32_cifar10_gray".split(),
}


def noise_level(spec, q=1e-3):
    """sigma of the noise that is added to every image: the level below which a share q of the noise levels of the network's training lies

    lognormal   log sigma normal with mean and std (EDM, EDM2)
    vp          t uniform on [0, 1], beta(t) from b0 to b1 (VP-SDE)
    cosine      step t uniform on 1..steps, cosine schedule (iDDPM)
    """
    if spec["schedule"] == "lognormal":
        return math.exp(spec["mean"] + spec["std"] * NormalDist().inv_cdf(q))
    if spec["schedule"] == "vp":
        return math.sqrt(math.expm1(0.5 * (spec["b1"] - spec["b0"]) * q * q + spec["b0"] * q))
    if spec["schedule"] == "cosine":
        f = lambda u: math.cos((u + 0.008) / 1.008 * math.pi / 2) ** 2
        abar = f(round(q * spec["steps"]) / spec["steps"]) / f(0.0)
        return math.sqrt((1 - abar) / abar)
    raise ValueError(spec["schedule"])


def array(name):
    return np.load(f"{NPY}/{name}.npy", mmap_mode="r")


def to_tensor(images, device):
    """uint8 [n, H, W, 3] or [n, H, W] -> float [n, C, H, W] in [-1, 1]"""
    x = torch.from_numpy(np.array(images)).to(device)
    x = x[..., None] if x.ndim == 3 else x
    return x.permute(0, 3, 1, 2).float() / 127.5 - 1.0


def drawn(n, most, seed):
    """`most` of n images at random, or all of them where there are not more"""
    return np.sort(np.random.RandomState(seed).permutation(n)[:most]) if most < n else np.arange(n)


def network(key, device, checkpoint=None):
    """den, net of one of the five models (models.py)"""
    c = CONFIG[key]
    return models.load(c["kind"], checkpoint or f"{CKPT}/{c['checkpoint']}", device)
