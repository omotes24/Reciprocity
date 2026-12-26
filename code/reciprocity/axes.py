"""The coordinates y of an image (Appendix A): the principal axes of the training images that stand out from noise, scaled to covariance 1."""

import math

import numpy as np
import torch

CHUNK = 5000


def threshold(beta):
    """Gavish and Donoho (2014): the threshold for the singular values of a matrix whose noise level is unknown, in units of their median;
    beta: the shorter side of the matrix over the longer one"""
    low, high = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    x = (low + high) / 2 - (high - low) / 2 * np.cos(angle := np.linspace(0, math.pi, 200001))
    density = np.sqrt(np.maximum((high - x) * (x - low), 0)) / np.maximum(x, 1e-300) * np.sin(angle)
    below = np.concatenate([[0], np.cumsum(density[1:] + density[:-1])])
    median = np.interp(below[-1] / 2, below, x)  # of the Marchenko-Pastur distribution
    return math.sqrt((2 * (beta + 1) + 8 * beta / (beta + 1 + math.sqrt(beta**2 + 14 * beta + 1))) / median)


class Axes:
    """axes = Axes(v, columns, device) from the features v [N, D] of the training images (on the CPU), columns: the sizes of their parts
    axes(v) [n, K]: coordinates in which the training images have mean 0 and covariance 1;  axes.columns: how many axes each part has.

    whitened=False: the coordinates on the axes as they are.
    The axes of a part are sorted by the variance of the training images along them, the largest first."""

    def __init__(self, v, columns, device, whitened=True):
        N, ends = len(v), np.cumsum([0] + list(columns))
        self.device, self.sides = device, [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])]
        self.mean, self.axes = (sum(c.to(device).double().sum(0) for c in v.split(CHUNK)) / N).float(), []
        for part in self.sides:
            squares = sum(x.T @ x for c in v.split(CHUNK) for x in [c[:, part].to(device).float() - self.mean[part]])
            values, axes = torch.linalg.eigh(squares)
            values, axes, sides = values.flip(0).clamp_min(0).sqrt(), axes.flip(1), sorted((N, part.stop - part.start))
            self.axes.append(axes[:, : int((values[: sides[0]] > threshold(sides[0] / sides[1]) * values[: sides[0]].median()).sum())].clone())
        self.columns = [a.shape[1] for a in self.axes]
        self.K, self.whiten = sum(self.columns), None
        if not whitened:
            return
        x = [self(c).double() for c in v.split(CHUNK)]
        covariance = sum(c.T @ c for c in x) / N
        w, q = torch.linalg.eigh(covariance)
        self.whiten = ((q * w.rsqrt()) @ q.T).float()  # C^(-1/2): stays close to the axes, so that the axes keep their order

    def __call__(self, v):
        x = torch.cat([(v[:, part].to(self.device).float() - self.mean[part]) @ a for part, a in zip(self.sides, self.axes)], 1)
        return x if self.whiten is None else x @ self.whiten
