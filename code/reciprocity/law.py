"""The quantities of the paper, from the matrices of inner products results/<network>_<tag>.npz (scripts/products.py).  No GPU, no images.

Structure of a set X under a change a (Section 3), L: logarithm of the covariance matrix without its trace, X0: the images of X in the state of balance,

    G(aX) = L(X0) - L(aX)

Overlap <aX, bY> = tr G(aX) G(bY), divided by the square root of <X, X> <Y, Y>: 1 means the same structure.  The law (Section 4):

    <aX, Y>  =  <X, aY>                one set is changed: the table of all <aX, Y>, X down and Y across, is symmetric (reciprocity, Section 6)
    <aX, bY> =  <(a, then b) X, Y>     both sets are changed

P: the patches change places, Q: the pixels inside the patches are mixed.  For distributions of images both are orthogonal projections, and <PX, PY> = <PX, Y>.  In the
measured structures a shuffle is a projection times a number, the gain:  <PX, PY> = k <PX, Y>  with one k for all sets (Section 6.5).  Shares of details, layout and relation
(Section 7.1) and of directions (Section 7.5) are therefore taken in a way that does not depend on it.
"""

import itertools
import os

import numpy as np

from .names import BALANCE, TEN

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = f"{CODE}/results"
SHUFFLES = "P100", "LO"  # P: details stay;  Q: the layout stays
OWN_KIND = {"l6svhn": "svhn_test", "dpceleba": "celeba_test", "fmnist": "g32_fmnist_test"}  # the test images of the kind that was learned; the others: CIFAR-10 or ImageNet-64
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

    def both(self, s, a, t, b):
        """mean of <as, bt> and <bs, at>"""
        return (self.overlap(s, a, t, b) + self.overlap(s, b, t, a)) / 2

    def gain(self, a, s="S"):
        """<as, as> / <as, s>: how much stronger the structure that the shuffle a leaves looks when both sets are shuffled;  1 for a projection"""
        return self.overlap(s, a, s, a) / self.both(s, a, s, "I")

    def weights(self, s="S"):
        """p, q of the best sum  G(s) = p G(Ps) + q G(Qs) + rest,  the rest orthogonal to both;  1, 1 for projections"""
        c = [self.both(s, a, s, "I") for a in SHUFFLES]
        return np.linalg.solve([[self.both(s, a, s, b) for b in SHUFFLES] for a in SHUFFLES], c)

    def parts(self, s="S", t="S"):
        """details, layout, relation:  <s, t> with the structure of s as p G(Ps) + q G(Qs) + rest"""
        return self.split(self.weights(s), s, t)

    def split(self, weights, s, t):
        details, layout = (float(w * self.both(s, a, t, "I")) for w, a in zip(weights, SHUFFLES))
        return details, layout, self.overlap(s, "I", t, "I") - details - layout

    def shared(self):
        """details, layout, relation:  how much of its own the training images share with other kinds of images (mean over the sets); 1: as much as with test images of their
        own kind"""
        weights = self.weights()
        parts = {s: np.array(self.split(weights, "S", s)) for s in self.sets if s != "S"}
        own = parts.pop(next(s for s in (OWN_KIND.get(self.name), "cifar10_test", "in64_imagenet_test") if s in parts))
        return (np.mean(list(parts.values()), 0) / own).tolist()

    def parts_from_one(self, s="S", t="S"):
        """the same with p = q = 1:  <Ps, t>, <Qs, t> and the rest, one of the two sets shuffled"""
        details, layout = (self.both(s, a, t, "I") for a in SHUFFLES)
        return details, layout, self.overlap(s, "I", t, "I") - details - layout

    def parts_from_both(self, s="S", t="S"):
        """both sets shuffled:  <Ps, Pt>, <Qs, Qt> and the inner product of the two rests G - G(P) - G(Q)"""
        f = lambda x, y: self.overlap(s, x, t, y)
        P, Q = SHUFFLES
        rest = f("I", "I") + sum(f(x, y) for x in SHUFFLES for y in SHUFFLES) - sum(f(x, "I") + f("I", x) for x in SHUFFLES)
        return f(P, P), f(Q, Q), rest

    def angle(self, a, b, s="S"):
        """cosine of the angle between the structures of s under a and under b"""
        return self.both(s, a, s, b) / (self.overlap(s, a, s, a) * self.overlap(s, b, s, b)) ** 0.5

    def directions(self, s="S"):
        """the share of the structure of s that changes its sign when the image is turned upside down, mirrored, or its rows and columns are exchanged:
        (1 - cosine of the angle between the structures before and after) / 2, whatever the strength of the flipped images"""
        return {a: (1 - self.angle(a, "I", s)) / 2 for a in ("UD", "M", "T")}

    def superposition(self, changes=TEN):
        """for every set: its structure as a combination of the structures of the other sets, found on unbroken images.  {set: (share of the structure that it gives,
        {change: (the same with this combination for the changed sets, the same with the best combination for the changed sets)})}
        Directions of the matrix of inner products below its noise, the largest singular value of the half difference between the two halves of the images, are not used."""
        table = lambda M, a: np.array([[float(self.structure(s, a) @ M @ self.structure(t, a)) / self.size[s] / self.size[t] for t in self.sets] for s in self.sets])
        gram = {a: (g + g.T) / 2 for a in ["I", *changes] for g in [table(self.gram, a)]}
        noise = {a: np.linalg.svd(table(self.anti, a), compute_uv=False)[0] for a in gram}
        result = {}
        for i, s in enumerate(self.sets):
            others = [j for j in range(len(self.sets)) if j != i]

            def best(a):
                e, v = np.linalg.eigh(gram[a][np.ix_(others, others)])
                k = e > noise[a]
                return v[:, k] @ (v[:, k].T @ gram[a][others, i] / e[k])

            def share(a, c):
                rest = np.zeros(len(self.sets))
                rest[i], rest[others] = 1, -c
                return float(1 - rest @ gram[a] @ rest / gram[a][i, i])

            c = best("I")
            result[s] = share("I", c), {a: (share(a, c), share(a, best(a))) for a in changes}
        return result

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
