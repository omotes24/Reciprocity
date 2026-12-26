"""The changes of an image (Section 3, Figure 2).  All act on the pixels, before the noise is added.

    I            nothing
    T UD M Q2    rows and columns exchanged;  upside down;  mirrored;  turned by 180 degrees
    HS           shifted by half the image, down and to the right, round the border
    P50 P100     half of the 8 x 8 patches, or all of them, in other places (a new order for every image)
    LO           the pixels inside every patch in another order (a new one for every patch of every image)
    E1 E3        shifted by a quarter of the image, down and to the right;  up and to the left (undoes E1)
    X            all pixels of the image in another order
    J R          saved as JPEG with the quality 75;  shrunk to half its size and enlarged again (both change the values of the pixels)
    P25 P75, L25 L50 L75   the same for other shares of the patches

Names joined by + are carried out one after another:  T+LO,  HS+LO,  P100+LO (the state of balance).
"""

import io
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

from .data import to_tensor


def _jpeg(images):
    out = np.empty_like(images)
    for i, a in enumerate(images):
        f = io.BytesIO()
        Image.fromarray(a).save(f, "JPEG", quality=75)
        out[i] = np.asarray(Image.open(f))
    return out


def _shrunk(images):
    out, size = np.empty_like(images), images.shape[1]
    for i, a in enumerate(images):
        out[i] = np.asarray(Image.fromarray(a).resize((size // 2, size // 2), Image.BICUBIC).resize((size, size), Image.BICUBIC))
    return out


def in_patches(x, change, k=8):
    """change acts on [n, C, k * k patches, pixels of a patch]"""
    n, C, H, W = x.shape
    c = H // k
    z = x.view(n, C, k, c, k, c).permute(0, 1, 2, 4, 3, 5).reshape(n, C, k * k, c * c)
    return change(z).reshape(n, C, k, k, c, c).permute(0, 1, 2, 4, 3, 5).reshape(n, C, H, W)


class Changes:
    def __init__(self, device, seed=1, processes=4):
        self.device, self.pool, self.generator = device, Pool(processes), torch.Generator(device).manual_seed(seed)

    def order(self, *shape):
        """a random order of the last dimension"""
        return torch.rand(*shape, generator=self.generator, device=self.device).argsort(-1)

    def patches(self, x, share):
        """that share of the patches, chosen at random, change places among themselves in a cycle: each of them moves"""

        def change(z):
            n, C, P, c = z.shape
            chosen = self.order(n, P)[:, : round(share * P)]
            o = torch.arange(P, device=self.device).repeat(n, 1).scatter(1, chosen, chosen.roll(1, 1))
            return z.gather(2, o[:, None, :, None].expand(-1, C, -1, c))

        return in_patches(x, change)

    def inside(self, x, share):
        def change(z):
            n, C, P, c = z.shape
            o = self.order(n, P, c)
            if share < 1:
                o = torch.where((self.order(n, P).argsort(1) >= round(share * P))[:, :, None], torch.arange(c, device=self.device), o)
            return z.gather(3, o[:, None].expand(-1, C, -1, -1))

        return in_patches(x, change)

    def pillow(self, x, f):
        a = ((x.permute(0, 2, 3, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        a = a[..., 0] if a.shape[3] == 1 else a
        return to_tensor(np.concatenate(self.pool.map(f, np.array_split(a, self.pool._processes))), self.device)

    def __call__(self, x, name):
        for step in name.split("+"):
            x = self.step(x, step)
        return x

    def step(self, x, name):
        n, C, H, W = x.shape
        if name == "I":
            return x
        if name == "T":
            return x.transpose(2, 3)
        if name == "UD":
            return x.flip(2)
        if name == "M":
            return x.flip(3)
        if name == "Q2":
            return x.flip(2, 3)
        if name in ("HS", "E1", "E3"):
            k = H // 4 * {"E1": 1, "HS": 2, "E3": 3}[name]
            return torch.roll(x, (k, k), (2, 3))
        if name == "X":
            return x.reshape(n, C, -1).gather(2, self.order(n, H * W)[:, None].expand(-1, C, -1)).view(n, C, H, W)
        if name == "LO":
            return self.inside(x, 1)
        if name == "J":
            return self.pillow(x, _jpeg)
        if name == "R":
            return self.pillow(x, _shrunk)
        if name[0] == "P":
            return self.patches(x, int(name[1:]) / 100)
        if name[0] == "L":
            return self.inside(x, int(name[1:]) / 100)
        raise KeyError(name)
