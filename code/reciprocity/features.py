"""What a diffusion model tells about an image in one pass (Section 3, Appendix A).

A small noise is added to the image, the same noise image for all images, and the outputs of all blocks are read whose maps have 8 x 8
places.  A channel with the mean m and the standard deviation s over the map gives two numbers:

    u = arsinh(m / s)
    w = log sqrt(m^2 + s^2)

Neither depends on where in the map the values are.  The features have four parts: u and w of the blocks of the encoder, u and w of those after it.
"""

import re

import torch

BLOCK_NAMES = [
    r"(^|\.)(enc|dec)\.\d+x\d+_(conv|block\d+|in\d+|up|down)$",  # EDM, EDM2, and the networks trained by us
    r"^(down_blocks\.\d+|mid_block|up_blocks\.\d+)$",  # diffusers UNet2DModel
    r"^(input_blocks\.\d+|middle_block|output_blocks\.\d+)$",  # improved-diffusion
]


class Stop(Exception):
    """raised after the last block that is read"""


def output(o):
    """the map of a block; diffusers blocks return (map, maps for the skip connections)"""
    return o[0] if isinstance(o, (tuple, list)) else o


def in_encoder(name):
    return bool(re.search(r"(^|\.)enc\.", name)) or name.startswith(("down_blocks", "input_blocks"))


def describe(h):
    """u and w [n, C] of the map h [n, C, H, W]"""
    h = h.float()
    m, square = h.mean((2, 3)), (h * h).mean((2, 3))
    s = (square - m * m).clamp_min(1e-20).sqrt()
    return torch.asinh(m / s), 0.5 * square.clamp_min(1e-12).log()  # a channel may be 0 everywhere (VGG16)


class Features:
    """features = Features(den, net, sample, sigma);  features(x) [n, D] for images x [n, C, H, W] in [-1, 1];  features.columns: the sizes of the four parts"""

    def __init__(self, den, net, sample, sigma, stage=8, compiled=True):
        self.den, self.sigma, modules = den, float(sigma), dict(net.named_modules())
        names, resolution, channels = self._blocks(modules, sample)
        self.first = next(b for b, r in enumerate(resolution) if r == stage)
        after = [b for b, r in enumerate(resolution) if b > self.first and r == 2 * stage and not in_encoder(names[b])]
        self.stage = [b for b in range(self.first, after[0]) if resolution[b] == stage]
        self.columns = [sum(channels[b] for b in self.stage if in_encoder(names[b]) == e) for e in (True, True, False, False)]
        generator = torch.Generator(device="cpu").manual_seed(0)
        self.noise = self.sigma * torch.randn([1, *sample.shape[1:]], generator=generator).to(sample.device)
        if compiled:  # fuses the small operations of a block; the numbers stay the same up to rounding
            for b in range(self.stage[-1] + 1):
                modules[names[b]].forward = torch.compile(modules[names[b]].forward, dynamic=False)
        for b in self.stage:
            modules[names[b]].register_forward_hook(self._read(b, in_encoder(names[b])))

    @torch.no_grad()
    def _blocks(self, modules, sample):
        """names of the blocks in the order of the pass, resolution and channels of their maps"""
        found, handles = [], []

        def look(name):
            def hook(module, inputs, out):
                h = output(out)
                if torch.is_tensor(h) and h.ndim == 4 and name not in [f[0] for f in found]:
                    found.append((name, h.shape[-1], h.shape[1]))

            return hook

        for name, module in modules.items():
            if any(re.search(p, name) for p in BLOCK_NAMES):
                handles.append(module.register_forward_hook(look(name)))
        self.den(sample[:2], 0.2)
        for h in handles:
            h.remove()
        return zip(*found)

    def _read(self, b, encoder):
        def hook(module, inputs, out):
            u, w = describe(output(out))
            self.parts[0 if encoder else 2].append(u)
            self.parts[1 if encoder else 3].append(w)
            if b == self.stage[-1]:
                raise Stop()

        return hook

    @torch.no_grad()
    def __call__(self, x):
        self.parts = [[], [], [], []]
        try:
            self.den(x + self.noise, self.sigma)
        except Stop:
            pass
        return torch.cat([torch.cat(p, 1) for p in self.parts], 1)
