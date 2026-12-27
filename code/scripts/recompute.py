"""Every number of the paper that comes from the inner products, from results/*.npz.  Takes a minute; no GPU, no images.

    python scripts/recompute.py          -> results/numbers.json, and Tables 2 and 3 on the screen
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reciprocity.names import TEN
from reciprocity.law import OWN_KIND, RESULTS, SHUFFLES, Means, Network, own_share, rms, summary

MODELS = {"edmc10": "CIFAR-10", "l6svhn": "SVHN", "dpceleba": "CelebA", "in64": "ImageNet-64", "fmnist": "FashionMNIST"}
OTHERS = {
    "pixels": "pixels",
    "small_0M": "small diffusion model, not trained",
    "small_10M": "small diffusion model, trained",
    "small_transposed": "small diffusion model, trained on images half of which are transposed",
    "small_patches": "small diffusion model, trained on images with shuffled patches",
    "small_labels": "the same network, trained to name the classes",
    "uvit_all": "U-ViT, a transformer that generates",
    "vgg0_all": "VGG16, not trained",
    "vgg_all": "VGG16",
    "vgg_last": "VGG16, last layer",
    "inception_all": "Inception-v3",
    "vggc10_all": "VGG16, shown CIFAR-10",
    "dinoc10_all": "DINOv2, shown CIFAR-10",
    "dino0_all": "DINOv2, not trained",
    "dino_all": "DINOv2",
    "dino_last": "DINOv2, last layer",
}
LAYERS = [f"{v}_{n}" for v in ("vgg", "vgg0") for n in ("conv1_2", "conv2_2", "conv3_3", "conv4_3", "conv5_3")] 
LAYERS += [f"inception_{n}" for n in ("conv2b", "conv4a", "mixed5d", "mixed6e", "mixed7c")] + [f"{v}_block{b}" for v in ("dino", "uvit") for b in (3, 6, 9, 12)]
FLIPS = ["T", "UD", "M", "Q2", "HS"]  # changes that can be undone: flips and the shift
SHUFFLED = [a for a in TEN if a not in FLIPS]  # changes with a shuffle
SUMS = ["pixels", "small_0M", "small_10M", "small_labels", "uvit_all", *MODELS, "vgg0_all", "vgg_all", "inception_all", "dino0_all", "dino_all"]  # Section 6.2
there = lambda name, tag: os.path.exists(f"{RESULTS}/{name}_{tag}.npz")


def law(net):
    one, both = net.one_side(), net.both_sides()
    return dict(
        K=net.K,
        sets=len(net.sets),
        one={**summary(one), "own share": own_share(net, one)},
        both={**summary(both), "own share": own_share(net, both)},
        noise=net.noise(),
        kinds={"flips and shift": summary(net.one_side(FLIPS)), "shuffles": summary(net.one_side(SHUFFLED))},
        **principle(net),
    )


def principle(net):
    """Sections 6.5 and 7: how strong shuffled images look; details, layout and relation in the structure of the training images, counted in three ways, and how much of
    them is shared with images of other kinds; the shares that tell directions apart"""
    own = next(s for s in (OWN_KIND.get(net.name), "cifar10_test", "in64_imagenet_test") if s in net.sets)
    pairs = [(s, t) for i, s in enumerate(net.sets) for t in net.sets[:i] if "S" not in (s, t)]
    both = {a: np.array([(net.overlap(s, a, t, a), net.both(s, a, t, "I")) for s, t in pairs]) for a in SHUFFLES}
    return {
        "parts": net.parts(),
        "parts, one set shuffled": net.parts_from_one(),
        "parts, both sets shuffled": net.parts_from_both(),
        "cosine of details and layout": net.angle(*SHUFFLES),
        "directions": net.directions(),
        "gain": {a: net.gain(a) for a in SHUFFLES},
        "both sets shuffled": {a: {"error as a projection": rms(z[:, 0] - z[:, 1]), "error with the gain": rms(z[:, 0] - net.gain(a) * z[:, 1])} for a, z in both.items()},
        "shared with test images of the same kind": list(net.parts("S", own)),
        "shared with other kinds of images": np.mean([net.parts("S", s) for s in net.sets if s not in ("S", own)], 0).tolist(),
        "shared with other kinds, of what is shared with the same kind": net.shared(),
    }


def symmetry(name):
    """Section 6.3: the errors of the overlap of a changed set with another set, for all pairs of sets: if nothing changes, from the best orthogonal and the best linear
    map of single images, and from the law; and the shares that these maps explain of the features of single changed images"""
    q = json.load(open(f"{RESULTS}/{name}_symmetry.json"))
    before = np.array(q["sets"]["before"])
    off = ~np.eye(len(before), dtype=bool)

    def errors(changes):
        measured, rotated, linear = (np.array([q["sets"][k][a] for a in changes]) for k in ("measured", "rotated", "linear"))
        return {k: rms((measured - v)[:, off]) for k, v in dict(unchanged=before, rotated=rotated, linear=linear, law=measured.transpose(0, 2, 1)).items()}

    images = {k: float(np.mean([c[k] for c in q["images"].values()])) for k in ("unchanged", "rotated", "linear")}
    return {"single images": images, "sets, flips and shift": errors(FLIPS), "sets, shuffles": errors(SHUFFLED)}


def sums(net, changes=TEN):
    """Section 6.2: the share of the structure of a set that a combination of the other sets gives, mean over the sets: before the change, and after it with the same
    combination and with the best one"""
    r = net.superposition(changes)
    after = np.array([[q[a] for a in changes] for _, q in r.values()])
    return dict(sets=len(r), before=float(np.mean([b for b, _ in r.values()])), same=float(after[..., 0].mean()), best=float(after[..., 1].mean()))


def details(name):
    net = Network(name)
    r, one = law(net), net.one_side()
    left = {a: {s: net.left(s, a) for s in net.sets} for a in TEN}
    r["left"] = left
    r["every set"] = {s: {"parts": net.parts(s, s), "directions": net.directions(s), "shared with the training images": net.parts("S", s)} for s in net.sets}
    # Figure 6, grey: the details of both sets are shuffled; with the gain of the training images (Section 6.5)
    inside = np.array([(u, v) for a, b, c, s, t, u, v, _ in net.both_sides() if c != "0" and "LO" in a and "LO" in b and "S" not in (s, t)])
    r["details of both sets shuffled"] = {"error": rms(inside[:, 0] - inside[:, 1]), "error with the gain": rms(inside[:, 0] - net.gain("LO") * inside[:, 1])}
    # Table 2: one factor for every change, fitted to the measured values
    factors = {a: sum((u + v) * w for b, _, _, u, v, w in one if b == a) / sum(2 * w * w for b, *_, w in one if b == a) for a in TEN}
    r["one"]["one fitted factor per change"] = rms([e for a, _, _, u, v, w in one for e in (u - factors[a] * w, v - factors[a] * w)])
    middle = np.median([q[-1] for q in one])
    for k, rows in {"with the training images": [q for q in one if "S" in q[1:3]], "small overlap": [q for q in one if q[-1] < middle]}.items():
        r[k] = {**summary(rows), "own share": own_share(net, rows)}
    r["by change"] = {a: summary(net.one_side([a])) for a in [*TEN, "J", "R"] if net.has(a)}
    pairs = {}
    for a, b, c, _, _, u, v, w in net.both_sides():
        pairs.setdefault(f"{a} | {b} | {c}", []).append((v, u))
    r["by pair of changes"] = {k: dict(expected=float(np.mean([v for v, _ in z])), measured=float(np.mean([u for _, u in z])), error=rms([u - v for v, u in z])) for k, z in pairs.items()}
    # Section 4.5: where the structure is measured from
    r["origin"] = {o: summary(Network(name, origin=o).one_side()) for o in ("X", "S", "common")}
    # Section 5.4: both sets shifted by a quarter
    if net.has("E1", "E3"):
        P = [(s, t) for s in net.sets for t in net.sets if s != t]
        f = lambda a, b: np.array([net.overlap(s, a, t, b) for s, t in P])
        r["quarter shift"] = dict(before=f("I", "I").mean(), half_shift=f("HS", "I").mean(), same_way=(f("E1", "E1").mean() + f("E3", "E3").mean()) / 2, opposite_ways=(f("E1", "E3").mean() + f("E3", "E1").mean()) / 2)
        r["quarter shift"] = {k: float(v) for k, v in r["quarter shift"].items()}
    # Sections 8.1 and 8.2: the training images changed twice, and changed images of unknown kinds
    twice = [(a, b, f"{a}+{b}") for a, b in [("T", "LO"), ("UD", "LO"), ("HS", "LO"), ("T", "UD"), ("T", "HS"), ("UD", "HS")] + [(f"P{i}", f"L{j}") for i in (25, 50, 75) for j in (25, 50, 75)]] + [("M", "UD", "Q2")]
    r["training images changed twice"] = {
        f"{a} | {b}": dict(measured=net.left("S", c), law=net.overlap("S", a, "S", b), sum=net.left("S", a) + net.left("S", b) - 1) for a, b, c in twice if all(f"S@{x}" in net.at for x in (a, b, c))
    }
    unseen = [(net.overlap(s, a, "S", "I"), net.overlap(s, "I", "S", a), net.overlap(s, "I", "S", "I")) for a in TEN for s in net.sets if s != "S"]
    r["unknown images"] = summary(unseen)
    # Section 5.6: how much the features tell
    r["flipped twice"] = {a: net.overlap("S", a, "S", a) for a in FLIPS}
    r["fewer axes"] = {}
    for x in ("0.5", "0.25"):
        if there(name, f"law_{x}"):
            fewer = Network(name, f"law_{x}")
            r["fewer axes"][x] = dict(K=fewer.K, one=summary(fewer.one_side()), both=summary(fewer.both_sides()), **{"flipped twice": {a: fewer.overlap("S", a, "S", a) for a in FLIPS}})
    if there(name, "mean"):
        m = Means(name)
        rows, both = m.one_side(), m.both_sides()
        r["means of the features"] = dict(one={**summary(rows), "own share": own_share(m, rows)}, both={**summary(both), "own share": own_share(m, both)})
    return r


def table(title, results):
    print(f"\n{title}\n\n| | K | sets | change | own share | law | explained | change | own share | law | explained |\n|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
    for name, r in results.items():
        cells = [f"{r[k][x]:.3f}" if x != "explained" else f"{100 * r[k][x]:.1f}%" for k in ("one", "both") for x in ("change", "own share", "error", "explained")]
        print("|", " | ".join([name, str(r["K"]), str(r["sets"]), *cells]), "|")


if __name__ == "__main__":
    flips = lambda n: {"flipped twice": {a: n.overlap("S", a, "S", a) for a in FLIPS}}
    out = {"models": {m: details(m) for m in MODELS if there(m, "law")}, "others": {m: {**law(n), **flips(n)} for m in OTHERS if there(m, "law") for n in [Network(m)]}}
    out["others"] = {m: r | {"every set": {s: {"shared with the training images": n.parts("S", s), "directions": n.directions(s)} for s in n.sets}} for m, r in out["others"].items() for n in [Network(m)]}
    out["layers"] = {m: law(Network(m)) for m in LAYERS if there(m, "law")}
    # one network while it learns
    out["learning"] = {m: {"one": summary(n.one_side()), "both": summary(n.both_sides()), **principle(n)} for m in (0, 1, 2, 4, 10) if there(f"small_{m}M", "law") for n in [Network(f"small_{m}M")]}
    # Section 6.2: sums of structures, for the changes that keep the state of balance and for the two that do not
    out["sums"] = {m: sums(Network(m)) for m in SUMS if there(m, "law")}
    out["sums, JPEG and shrinking"] = {m: sums(Network(m), ["J", "R"]) for m in MODELS if there(m, "law")}
    # Section 6.3: three symmetries
    out["symmetry"] = {m: symmetry(m) for m in [*MODELS, *OTHERS] if os.path.exists(f"{RESULTS}/{m}_symmetry.json")}
    table("Table 2: five diffusion models (left: one set broken, right: both sets broken)", {MODELS[m]: r for m, r in out["models"].items()})
    table("Table 3: other representations", {OTHERS[m]: r for m, r in out["others"].items()})
    print("\nDetails, layout and relation in the structure of the training images\n\n| | details | layout | relation |\n|:--|--:|--:|--:|")
    for m, r in [*((OTHERS[m], r) for m, r in out["others"].items()), *out["layers"].items(), *((MODELS[m], r) for m, r in out["models"].items())]:
        print("|", m, "|", " | ".join(f"{100 * v:.0f}%" for v in r["parts"]), "|")
    json.dump(out, open(f"{RESULTS}/numbers.json", "w"), indent=1)
