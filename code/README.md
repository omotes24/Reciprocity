# A Reciprocity Law for Broken Images: code and results

Code of the paper "A Reciprocity Law for Broken Images". Take two sets of images, X and Y. Break the images of X and compare them with Y, or leave X as it is and break Y in the same way: seen by a network, the same amount of common structure is left. If both sets are broken, only the two ways of breaking put together matter.

```
reciprocity/        the package
  changes.py          the changes of an image, and the state of balance                          (3.2, 3.3, B)
  features.py         what a diffusion model tells about an image in one pass                    (3.1, A)
  axes.py             the coordinates in which the training images have covariance 1             (A)
  law.py              structures, overlaps, the law, the gain and the three parts, from the inner products (3 to 8)
  models.py           the five diffusion models as denoisers D(y, sigma)
  data.py             configurations, noise level, image arrays and sets
scripts/
  recompute.py        every number of the paper, from results/ alone
  read.py             images under every change -> coordinates
  products.py         coordinates -> inner products of all structures                            (3, C)
  spectrum.py         the eigenvalues of the structure of the training images                    (3.4)
  other_networks.py   raw pixels, a small diffusion model before, during and after training      (4.4, 7.3)
  layers.py           VGG16, Inception-v3, DINOv2 and U-ViT, layer by layer                      (4.4, 7.2 to 7.4)
  scale.py            other scales than the logarithm                                            (4.6, 9.2)
  symmetry.py         three symmetries: single images against sets of images                     (6.3)
  judge.py            telling images of other kinds: break the image, or the training images     (8.3)
  readout.py          accuracy of a linear read-out when one side is broken                      (9.3)
train/              the networks trained by us
data_prep/          from the distributed files to the image arrays
configs/            checkpoints and noise schedules of the five models
results/            inner products of all structures, and the numbers of the paper
```

In parentheses: the sections and appendices of the paper.

## The numbers of the paper, without images

```bash
python scripts/recompute.py
```

needs numpy only, no GPU and no images, and takes a few seconds. `results/<network>_law.npz` holds the inner products of all structures of a network; Tables 2 and 3 and the three parts appear on the screen, everything else is written to `results/numbers.json`.

```python
from reciprocity.law import Network

net = Network("l6svhn")                              # the diffusion model of SVHN; S: its training images
net.overlap("S", "LO", "cifar10_test", "I")          # training images with shuffled details, against CIFAR-10
net.overlap("S", "I", "cifar10_test", "LO")          # training images, against CIFAR-10 with shuffled details:  the same
net.overlap("S", "UD", "cifar10_test", "UD")         # both upside down:  as if nothing was done
net.overlap("S", "P100", "cifar10_test", "LO")       # the layout of one, the details of the other are broken:  nothing is left
net.parts("S", "cifar10_test")                       # details, layout and relation in what the two sets share
net.gain("P100")                                     # how many times stronger the images with shuffled patches look
net.directions("S")                                  # the shares of the structure that tell up from down, left from right, rows from columns
```

| `results/` | |
|:--|:--|
| `edmc10` `l6svhn` `dpceleba` `in64` `fmnist` | the diffusion models of CIFAR-10, SVHN, CelebA, ImageNet-64, FashionMNIST |
| `pixels` | the values of the pixels, CIFAR-10 |
| `small_0M` `small_1M` `small_4M` `small_10M` | a small diffusion model of CIFAR-10 after so many million images; 0: untrained |
| `small_transposed` `small_patches` `small_labels` | the same network, trained on images half of which are transposed; on images with shuffled patches; to name the classes |
| `uvit_<block>` `uvit_all` | U-ViT-S/2, a transformer that generates CIFAR-10: one block, all four |
| `vgg_<layer>` `vgg_all` `vgg_last` | VGG16: one layer, all five, the channel means of the last one; `vgg0_...`: untrained |
| `inception_<layer>` `inception_all` | Inception-v3: one layer, all five |
| `vggc10_...` `dinoc10_...` | VGG16 and DINOv2 shown the images of CIFAR-10 instead of ImageNet-64 |
| `dino_<block>` `dino_all` `dino_last` | DINOv2: one block, all four, the class token; `dino0_all`: untrained |

| ending | |
|:--|:--|
| `_law.npz` | inner products of the structures; `_0.5`, `_0.25`: with half and a quarter of the coordinates |
| `_mean.npz` | the same for the means of the features |
| `_judge.json` `_scale.json` `_spectrum.json` `_symmetry.json` `_readout.json` | outputs of the scripts of these names |

## The law

C is the covariance matrix of the features of a set of images. The structure of a set X is measured from its state of balance X0, in which the patches of every image and the pixels inside them are shuffled:

    G(X) = log C(X0) - log C(X),        <X, Y> = tr G(X) G(Y)

both without the trace, that is without an overall factor. aX is the set X with every image changed by a. For changes a and b that move pixels without changing their values, and that undo themselves or put things in a random order,

    <aX, Y>  = <X, aY>
    <aX, bY> = <(a, then b) X, Y>

This is a symmetry of the table of all <aX, Y>, changed sets down and unchanged sets across. It is equivalent to: on the structures of the sets, the change acts as a linear map whose transpose belongs to the inverse change (Section 6.2). `Network.superposition` tests the linear part: the structure of a set as a sum of the structures of the other sets, and the same sum after the change.

For the distributions of the images, flips are reflections and shuffles are orthogonal projections. With P, the patches in another order, and Q, the pixels inside every patch in another order, the difference from the state of balance is then a sum of three orthogonal parts: details (what P leaves), layout (what Q leaves), and their relation (the rest).

In the measured structures a shuffle is a projection times a number, the gain: with both sets shuffled the overlap is not that with one set shuffled, but

    <PX, PY> = k <PX, Y>,       k = <PS, PS> / <PS, S>,   S: the training images

with one k for each network and each shuffle, for all sets (`Network.gain`, Section 6.5). The gain is the same on both sides of the law with one set changed. The shares of details, layout and relation are taken so that they do not depend on it (`Network.parts`, Section 7.1): the structure of S as the best sum of the structures of PS and QS, and the rest,

    G(S) = p G(PS)  +  q G(QS)  +  rest
           details     layout      relation

`Network.parts_from_one` and `Network.parts_from_both` are the shares without p and q, from one shuffled set and from two; they agree for projections, and differ here.

| name | change |
|:--|:--|
| `T` `UD` `M` `Q2` | rows and columns exchanged; upside down; mirrored; turned by 180 degrees |
| `HS` | shifted by half the image in both directions, round the border |
| `P50` `P100` | half of the 8 x 8 patches, or all of them, in other places |
| `LO` | the pixels inside every patch in another order |
| `T+LO` `HS+LO` | one after the other |
| `P100+LO` | the state of balance |
| `E1` `E3` | shifted by a quarter, and back: they undo each other |
| `J` `R` | JPEG with the quality 75; shrunk to half its size and enlarged again: these change the state of balance, and the law does not hold for them in general |

## Setup

Python 3 with the packages of `requirements.txt` and a CUDA GPU. The paper used PyTorch 2.5.1 (CUDA 12.1) on RTX 2080 Ti cards (11 GB), one card for a run.

Everything lives in one work folder, `$RECIPROCITY_ROOT` (default `~/reciprocity_work`):

```
$RECIPROCITY_ROOT/ckpt/      checkpoints, under the file names of configs/models.json
$RECIPROCITY_ROOT/ext/       third-party code: edm, edm2, improved-diffusion
$RECIPROCITY_ROOT/data/raw/  distributed files of the data sets
$RECIPROCITY_ROOT/data/npy/  image arrays, written by data_prep/
$RECIPROCITY_ROOT/runs/      coordinates, written by scripts/read.py
```

Third-party code, cloned under these names: [edm](https://github.com/NVlabs/edm) (commit 008a4e5), [edm2](https://github.com/NVlabs/edm2) (4bf8162), [improved-diffusion](https://github.com/openai/improved-diffusion) (1bc7bbb).

| training images | key | checkpoint and its source | file in `ckpt/` | code |
|---|---|---|---|---|
| CIFAR-10 | `edmc10` | EDM, unconditional, VP ([file](https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-cifar10-32x32-uncond-vp.pkl)) | `edm-cifar10-32x32-uncond-vp.pkl` | edm |
| SVHN | `l6svhn` | VP-SDE model of Kamkari et al. (2024): `diffusion_svhn_regretless_ixiwzx2l_final` of [dgm_ood_detection](https://github.com/layer6ai-labs/dgm_ood_detection), renamed | `layer6_svhn_vpsde.pt` | diffusers |
| CelebA | `dpceleba` | iDDPM model of [DiffPath](https://github.com/clear-nus/diffpath) (Heng et al., 2024): [`celeba_ema_0.9999_499999.pt`](https://huggingface.co/ajrheng/diffpath/resolve/main/celeba_ema_0.9999_499999.pt), renamed | `diffpath_celeba32.pt` | improved-diffusion |
| ImageNet-64 | `in64` | EDM2-XS, unconditional ([file](https://nvlabs-fi-cdn.nvidia.com/edm2/raw-snapshots/edm2-img64-xs-uncond/edm2-img64-xs-uncond-2147483-0.100.pkl)) | `edm2-img64-xs-uncond-2147483-0.100.pkl` | edm2 |
| FashionMNIST | `fmnist` | trained by us: `python train/diffusion.py --data g32_fmnist_train --out fmnist_s` | `fmnist_s/final.pt` | edm |

VGG16, DINOv2 and Inception-v3 (the weights behind the FID, package `pytorch-fid`) are downloaded by their packages.  U-ViT-S/2 is the CIFAR-10 model of [U-ViT](https://github.com/baofff/U-ViT), `cifar10_uvit_small.pth` in `ckpt/`, with the code of that repository under `ext/U-ViT`.
The small networks of CIFAR-10 are trained by us; the commands stand at the top of `train/diffusion.py`.

The public weights are used as they are; neither they nor ours are part of this repository. A network trained again will not have identical weights. EDM and EDM2 define modules of the same names, so the two kinds are never loaded in one process.

Image sets are uint8 arrays `<name>.npy`, [N, H, W, 3] or [N, H, W]. `data_prep/sources.py` lists the folders of the data sets that have to be obtained by hand; the rest is downloaded.

| script | arrays |
|---|---|
| `prep_data.py`, `prep_gray.py`, `make_g32.py` | 32 x 32: CIFAR-10, CIFAR-100, SVHN, CelebA, Textures, TinyImageNet, LSUN, ImageNet, ImageNet-32, Places365; grey: FashionMNIST, MNIST, KMNIST, Omniglot, notMNIST |
| `prep_64.py` | 64 x 64: ImageNet, SSB-hard, iNaturalist, OpenImage-O (lists of OpenOOD v1.5), Places365, CelebA |
| `prep_more_a.py`, `prep_more_b.py`, `prep_eurosat.py` | STL-10, GTSRB, EuroSAT, Caltech-101, Food-101, MNIST, EMNIST, Kuzushiji-49, grey versions |

## From the images to the results

```bash
for m in edmc10 l6svhn dpceleba in64 fmnist; do
  python scripts/read.py --model $m                 # one to three hours on one GPU
  python scripts/products.py --model $m             # -> results/${m}_law.npz, _law_0.5, _law_0.25, _mean
  python scripts/judge.py --model $m                # -> results/${m}_judge.json
  python scripts/spectrum.py --model $m             # -> results/${m}_spectrum.json
  python scripts/symmetry.py --model $m             # -> results/${m}_symmetry.json
  python scripts/scale.py --model $m                # -> results/${m}_scale.json
done

for s in pixels small-patches small-transposed small-labels vgg-last dino-last; do python scripts/other_networks.py --see $s; done
for n in 0 1 4 10; do python scripts/other_networks.py --see small --million $n; done
for n in pixels small_0M small_1M small_4M small_10M small_patches small_transposed small_labels vgg_last dino_last; do python scripts/products.py --model $n --axes 1; done
for s in vgg inception dino uvit; do
  python scripts/layers.py --see $s --keep          # --keep: the coordinates, for symmetry.py
  python scripts/symmetry.py --model ${s}_all
done
for s in vgg dino; do
  python scripts/layers.py --see $s --untrained
  python scripts/layers.py --see $s --cifar --sets cifar10_test,svhn_test,celeba_test
done
for n in pixels small_0M small_10M small_labels; do python scripts/symmetry.py --model $n; done
for n in pixels small_0M small_10M small_labels edmc10; do python scripts/readout.py --model $n; done
python scripts/recompute.py
```

For the pairs of partial changes in Figure 22(a), read SVHN, CIFAR-10, CelebA and FashionMNIST with
`--more UD+LO,P25,P75,L25,L50,L75,P25+L25,P25+L50,P25+L75,P50+L25,P50+L50,P50+L75,P75+L25,P75+L50,P75+L75`, ImageNet-64 with `--more UD+LO`.
The coordinates of one model take up to 25 GB; they are not needed any more once the other scripts have run.
The shuffles are random, so a second reading differs from the first by about the size of the noise given in the paper. The results of `symmetry.py` for VGG16, Inception-v3 and DINOv2 come from such a second reading.
