"""The quantities of the paper, from the matrices of inner products results/<network>_<tag>.npz (scripts/products.py).  No GPU, no images.

Structure of a set X under a change a (Section 3), L: logarithm of the covariance matrix without its trace, X0: the images of X in the state of balance,

    G(aX) = L(X0) - L(aX)

Overlap <aX, bY> = tr G(aX) G(bY), divided by the square root of <X, X> <Y, Y>: 1 means the same structure.  The law (Section 4):

    <aX, Y>  =  <X, aY>                one set is changed
    <aX, bY> =  <(a, then b) X, Y>     both sets are changed
"""

import itertools
import os

import numpy as np

from .names import BALANCE, TEN

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = f"{CODE}/results"
FLIPS = {frozenset(["M", "UD"]): "Q2", frozenset(["M", "Q2"]): "UD", frozenset(["UD", "Q2"]): "M"}


def rms(z):
    return float(np.sqrt(np.mean(np.square(z))))


def combined(a, b):
    """The change a followed by b, as one of the measured changes:  "I" nothing changes,  "0" the state of balance,  None not measured.
    Every change of TEN undoes itself or puts things in a random order, and those that are combined here may be exchanged."""
    A, B = (frozenset(c.split("+")) - {"I"} for c in (a, b))
    inside = "LO" in A | B
    A, B = A - {"LO"}, B - {"LO"}
    if "P100" in A | B:
        rest = (A | B) - {"P100"}
        if inside and rest <= {"HS", "P50", "T", "UD", "M", "Q2"}:
            return "0"
        return "P100" if not inside and rest <= {"HS", "P50"} else None
    if A == B:
        c = None if A == {"P50"} else "I"  # half of the patches twice is a change of its own
    elif not A or not B:
        c = "+".join(A or B)
    else:
        c = FLIPS.get(A | B)
    return {"I": "LO", "T": "T+LO", "HS": "HS+LO"}.get(c) if inside else c


class Network:
    """The structures of all sets as one network sees them.  S: the training images.

    origin   where they are measured from:  the state of balance of every set (as in the paper), "X": all pixels in another order,
             "S": the training images, "common": the mean of the states of balance of all sets
    """

    def __init__(self, name, tag="law", origin=BALANCE, folder=RESULTS):
        f = np.load(f"{folder}/{name}_{tag}.npz")
        self.name, self.K, self.origin, self.gram, self.anti = name, int(f["K"]), origin, f["gram"], f["anti"]
        self.at = {str(n): i for i, n in enumerate(f["names"])}
        self.sets = [s for s in dict.fromkeys(n.split("@")[0] for n in self.at) if not (origin == "S" and s == "S")]
        self.sign, self.vectors, self.products = -1, {}, {}
        self.size = {s: self.inner(s, "I", s, "I") ** 0.5 for s in self.sets}

    def has(self, *changes):
        return all(f"{s}@{c}" in self.at for s in self.sets for c in changes)

    def structure(self, s, a):
        """G(a s) as a combination of the logarithms"""
        if (s, a) not in self.vectors:
            x = np.zeros(len(self.at))
            x[self.at[f"{s}@{a}"]] += self.sign
            if self.origin == "common":
                b = [self.at[f"{t}@{BALANCE}"] for t in self.sets]
                x[b] -= self.sign / len(b)
            else:
                x[self.at["S@I" if self.origin == "S" else f"{s}@{self.origin}"]] -= self.sign
            self.vectors[s, a], self.products[s, a] = x, x @ self.gram
        return self.vectors[s, a]

    def inner(self, s, a, t, b):
        self.structure(s, a)
        return float(self.products[s, a] @ self.structure(t, b))

    def overlap(self, s, a, t, b):
        return self.inner(s, a, t, b) / self.size[s] / self.size[t]

    def left(self, s, a):
        """the share of its own structure that a leaves to s"""
        return self.inner(s, a, s, "I") / self.size[s] ** 2

    def parts(self, s="S", t="S"):
        """details, layout, relation:  the overlap of s and t split into what is left when the patches change places, what is left when the pixels
        inside the patches are mixed, and the rest (Proposition 4; mean of both sides)"""
        whole = self.overlap(s, "I", t, "I")
        details, layout = ((self.overlap(s, a, t, "I") + self.overlap(s, "I", t, a)) / 2 for a in ("P100", "LO"))
        return details, layout, whole - details - layout

    def directions(self, s="S"):
        """the share of the structure of s that changes its sign when the image is turned upside down, mirrored, or its rows and columns are exchanged"""
        return {a: (1 - self.left(s, a)) / 2 for a in ("UD", "M", "T")}

    def one_side(self, changes=TEN):
        """rows (a, X, Y, <aX, Y>, <X, aY>, <X, Y>) of all pairs of sets"""
        return [
            (a, s, t, self.overlap(s, a, t, "I"), self.overlap(s, "I", t, a), self.overlap(s, "I", t, "I"))
            for a in changes
            for i, s in enumerate(self.sets)
            for t in self.sets[:i]
        ]

    def both_sides(self, changes=TEN):
        """rows (a, b, c, X, Y, <aX, bY>, <cX, Y>, <X, Y>), c = a followed by b, of all ordered pairs of sets"""
        return [
            (a, b, c, s, t, self.overlap(s, a, t, b), 0.0 if c == "0" else self.overlap(s, c, t, "I"), self.overlap(s, "I", t, "I"))
            for a, b in itertools.product(changes, changes)
            for c in [combined(a, b)]
            if c
            for s in self.sets
            for t in self.sets
            if s != t
        ]

    def noise(self, changes=TEN):
        """the size of the noise in <aX, Y> - <X, aY>, from the difference between the two halves of the images"""
        n = lambda s, a, t, b: float(self.structure(s, a) @ self.anti @ self.structure(t, b)) / self.size[s] / self.size[t]
        return rms([n(s, a, t, "I") - n(s, "I", t, a) for a in changes for i, s in enumerate(self.sets) for t in self.sets[:i]])


class Means(Network):
    """The same for the means of the features, measured from the mean in the state of balance"""

    def __init__(self, name, folder=RESULTS):
        super().__init__(name, "mean", folder=folder)

    def structure(self, s, a):
        self.sign = 1
        return super().structure(s, a)


def summary(rows):
    """change: root mean square of the change of the overlap;  error: of the difference between the two sides of the law;  explained: the share of the change"""
    u, v, w = (np.array([r[i] for r in rows]) for i in (-3, -2, -1))
    change, error = rms(np.r_[u - w, v - w]), rms(u - v)
    return dict(n=len(rows), change=change, error=error, explained=1 - error**2 / change**2)


def own_share(net, rows):
    """the error of the idea that every set loses a share of its own"""
    left = {}
    share = lambda s, a: left.setdefault((s, a), net.left(s, a))
    if len(rows[0]) == 6:
        return rms([e for a, s, t, u, v, w in rows for e in (u - share(s, a) * w, v - share(t, a) * w)])
    return rms([u - share(s, a) * share(t, b) * w for a, b, c, s, t, u, v, w in rows])
