"""Networks that have no map of 8 x 8 places of their own, or were not made to generate images: layer by layer and with all layers together (Sections 4.4 and 7.2 to 7.4).

    python scripts/layers.py --see vgg | inception | dino | uvit [--untrained]     -> results/<see>_<layer>_law.npz, results/<see>_all_law.npz  (<see>0 for --untrained)

vgg        VGG16, trained with the labels of ImageNet: the last maps of its five stages            images: ImageNet-64, enlarged to 128 x 128
inception  Inception-v3, trained with the labels of ImageNet, the weights that the FID uses: the last maps of its five stages      ImageNet-64, enlarged to 299 x 299
dino       DINOv2 ViT-B/14, trained without labels: the 64 image tokens after blocks 3, 6, 9, 12   images: ImageNet-64, enlarged to 112 x 112
uvit       U-ViT-S/2, a transformer trained to generate CIFAR-10: the 256 image tokens after blocks 3, 6, 9, 12 of 13               CIFAR-10, with a small noise
Every channel gives u and w, as in the five diffusion models (reciprocity/features.py).  The inner products are those of scripts/products.py.
--untrained (vgg, dino): the weights are drawn as at the start of the training.  With DINOv2's layer scale of 1e-5 the blocks then still leave the tokens as they are, so one
block is read.
The coordinates stay in memory (about 10 GB).  --keep: those of all layers together are also written to runs/<see>_all/, for scripts/symmetry.py.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.axes import Axes
from reciprocity.changes import Changes
from reciprocity.data import CKPT, CODE, CONFIG, RUNS, array, drawn, noise_level, to_tensor
from reciprocity.features import describe
from reciprocity.models import third_party
from reciprocity.names import BALANCE, TEN
from other_networks import SETS64, enlarged
from products import logarithm, moments, root

CHANGES = ["I", *TEN, BALANCE, "X"]
SETS32 = "cifar10_test svhn_test celeba_test textures tin_val gtsrb_test eurosat mnist_rgb32".split()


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


def u_vit(device):
    """U-ViT-S/2 (Bao et al., 2023) at the small noise of the five models: a VP-SDE in continuous time, as the model of SVHN"""
    third_party("U-ViT")
    from libs.uvit import UViT

    net = UViT(img_size=32, patch_size=2, embed_dim=512, depth=12, num_heads=8, mlp_ratio=4, qkv_bias=False, mlp_time_embed=False, num_classes=-1)
    net.load_state_dict(torch.load(f"{CKPT}/cifar10_uvit_small.pth", map_location="cpu", weights_only=True))
    net.to(device).eval().requires_grad_(False)
    sigma, b0, b1 = noise_level(CONFIG["l6svhn"]["noise"]), 0.1, 20.0
    time_ = 999 * (-b0 + math.sqrt(b0**2 + 2 * (b1 - b0) * math.log1p(sigma**2))) / (b1 - b0)
    noise = sigma * torch.randn([1, 3, 32, 32], generator=torch.Generator().manual_seed(0)).to(device)

    @torch.no_grad()
    def f(x):
        with torch.autocast("cuda", dtype=torch.float16):
            net((x + noise) / math.sqrt(1 + sigma**2), torch.full((len(x),), time_, device=device))

    return net, f


def network(see, device, untrained=False):
    """f(x) -> the features of all layers, their names"""
    maps, tokens = {}, lambda h: h[:, 1:].transpose(1, 2)[..., None]  # the tokens of the image as a map
    if see == "vgg":
        import torchvision

        net, shape = torchvision.models.vgg16(weights="IMAGENET1K_V1").features, lambda h: h
        places = dict(conv1_2=net[3], conv2_2=net[8], conv3_3=net[15], conv4_3=net[22], conv5_3=net[29])
    elif see == "inception":
        from pytorch_fid.inception import fid_inception_v3

        net, shape = fid_inception_v3(), lambda h: h
        places = dict(conv2b=net.Conv2d_2b_3x3, conv4a=net.Conv2d_4a_3x3, mixed5d=net.Mixed_5d, mixed6e=net.Mixed_6e, mixed7c=net.Mixed_7c)
    elif see == "dino":
        net, shape = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14"), tokens
        places = {f"block{b}": net.blocks[b - 1] for b in ((12,) if untrained else (3, 6, 9, 12))}
    else:
        (net, f), shape = u_vit(device), tokens
        order = [*net.in_blocks, net.mid_block, *net.out_blocks]
        places = {f"block{b}": order[b - 1] for b in (3, 6, 9, 12)}
    if untrained:
        forget(net, see)
    for name, module in places.items():
        module.register_forward_hook(lambda _, __, out, name=name: maps.__setitem__(name, describe(shape(out))))
    if see != "uvit":
        f = enlarged(net.to(device).eval().requires_grad_(False), dict(vgg=128, inception=299, dino=112)[see], device, centred=see == "inception")

    def features(x):
        f(x)
        return torch.cat([part for name in places for part in maps[name]], 1), [part.shape[1] for name in places for part in maps[name]]

    return features, list(places)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--see", required=True, choices=["vgg", "inception", "dino", "uvit"])
    p.add_argument("--untrained", action="store_true")
    p.add_argument("--cifar", action="store_true", help="CIFAR-10 instead of ImageNet-64 -> results/<see>c10_<layer>_law.npz")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--sets", default="")
    p.add_argument("--train", type=int, default=40000)
    p.add_argument("--images", type=int, default=10000)
    p.add_argument("--out", default=f"{CODE}/results")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    start, device = time.time(), torch.device(a.device)
    features, layers = network(a.see, device, a.untrained)
    small = a.see == "uvit" or a.cifar
    train, change, coordinates = array(CONFIG["edmc10" if small else "in64"]["train"]), Changes(device), {}
    pick = lambda images, index: to_tensor(np.stack([images[int(i)] for i in index]), device)
    index, batch = drawn(len(train), a.train, 1), 8 if a.see == "inception" else 32  # images under all changes at once
    v = [features(pick(train, index[b : b + 8 * batch])) for b in range(0, len(index), 8 * batch)]
    axes = Axes(torch.cat([x.half().cpu() for x, _ in v]), v[0][1], device, whitened=False)
    del v
    for s in ["S", *(a.sets.split(",") if a.sets else SETS32 if small else SETS64)]:
        images = train if s == "S" else array(s)
        chosen = index if s == "S" else drawn(len(images), a.images, 4)
        rows = []
        for b in range(0, len(chosen), batch):
            x = pick(images, chosen[b : b + batch])
            rows.append(axes(features(torch.cat([change(x, c) for c in CHANGES]))[0]).view(len(CHANGES), len(x), -1).half().cpu())
        for c, y in zip(CHANGES, torch.cat(rows, 1)):
            coordinates[s, c] = y.clone()
        print(a.see, "K", axes.K, s, len(chosen), f"{time.time() - start:.0f}s", flush=True)
    change.pool.close()

    ends = np.cumsum([0] + axes.columns)
    see = f"{a.see}{'0' if a.untrained else ''}{'c10' if a.cifar else ''}"
    columns = {n: slice(int(ends[2 * i]), int(ends[2 * i + 2])) for i, n in enumerate(layers)} | {"all": slice(0, axes.K)}
    for name, q in columns.items():
        W = root(moments(coordinates["S", "I"][:, q].to(device).float())[1])  # covariance 1 for the training images
        halves, items = ([], []), list(coordinates)
        if a.keep and name == "all":
            os.makedirs(f"{RUNS}/{see}_all", exist_ok=True)
            for (s, c), y in coordinates.items():
                np.save(f"{RUNS}/{see}_all/{s}@{c}.npy", (y.to(device).float() @ W.float()).half().cpu().numpy())
            sets = {s: dict(n=len(y), changes=CHANGES) for (s, c), y in coordinates.items() if c == "I"}
            json.dump(dict(model=f"{see}_all", K=axes.K, columns=axes.columns, sets=sets), open(f"{RUNS}/{see}_all/meta.json", "w"))
        for s, c in items:
            y = coordinates[s, c][:, q]
            half = torch.from_numpy(np.random.RandomState(2 if s == "S" else 5).permutation(len(y)) % 2)
            for i in (0, 1):
                halves[i].append(logarithm(W @ moments(y[half == i].to(device).float())[1] @ W).float().cpu().flatten())
        first, second = (torch.stack(h) for h in halves)
        g = sum((first[:, r : r + 65536].to(device).double() @ second[:, r : r + 65536].to(device).double().T).cpu() for r in range(0, first.shape[1], 65536)).numpy()
        np.savez_compressed(f"{a.out}/{see}_{name}_law.npz", names=np.array([f"{s}@{c}" for s, c in items]), n=np.array([len(y) for y in coordinates.values()]), K=len(W), gram=(g + g.T) / 2, anti=(g - g.T) / 2)
        print(name, "K", len(W), f"{time.time() - start:.0f}s", flush=True)
