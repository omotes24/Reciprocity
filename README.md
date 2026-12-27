<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/hero-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" width="100%" alt="天秤。左の皿には、細部を壊した数字の写真と、そのままの車や飛行機の写真。右の皿には、そのままの数字の写真と、細部を壊した車や飛行機の写真。共通の構造の量は左が0.30、右が0.31で、つり合っている。">
  </picture>
</p>

<p align="center"><b>A Reciprocity Law for Broken Images</b><br>Kotaro Omote、Jin Nakazawa（Keio University）</p>

<p align="center"><a href="paper/Reciprocity_JA.pdf">論文（PDF）</a>　／　<a href="paper/ja">LaTeX</a>　／　<a href="code">コード</a>　／　<a href="code/results">結果の数値</a></p>

視覚表現は、学習の目的も、ネットワークの構造もさまざまです。すべてに共通する規則は、あるのでしょうか。

画像の集合を2つ、XとYとします。Xを壊してから、Yと比べる。あるいは、Xはそのままにして、Yを同じように壊してから比べる。2つは別の実験で、壊れる画像も、失われるものも違います。それなのに、表現から見て、両者に共通して残る構造の量は等しくなります。これを**相反則**と呼びます。

```math
\langle aX,\,Y\rangle=\langle X,\,aY\rangle
```

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/law-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/law-dark.svg">
    <img src="assets/law-light.svg" width="100%" alt="左：片方の集合だけを壊したときの両辺の値、5,410点。右：両方の集合を壊したときの値、40,034点。どちらも、傾き1の直線に沿って並ぶ。">
  </picture>
</p>

5つの拡散モデルで、画像の集合のすべての組を10通りに壊した結果です（左は5,410点、右は40,034点）。壊したことによる変化のうち、片方を壊したときは96.7%以上、両方を壊したときは94.5%以上を、この関係だけで説明できます。合わせる係数はありません。

## 両方を壊すと、重ねた結果だけが効く

XもYも壊したときは、2つの壊し方を重ねた、1つの壊し方だけで決まります。

```math
\langle aX,\,bY\rangle=\langle baX,\,Y\rangle
```

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/both-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/both-dark.svg">
    <img src="assets/both-light.svg" width="100%" alt="両方の集合を壊す3つの例。同じように裏返すと、何もしないのと同じ。一方の配置と、もう一方の細部を壊すと、何も残らない。一方の縦横を入れ替え、もう一方の細部を壊すと、片方に両方を重ねたのと同じ。">
  </picture>
</p>

どの例も、左の4枚がX（SVHNの学習画像）、右の4枚がY（CIFAR-10）です。大きな数字は、SVHNのモデルから見た共通の構造の量で、どちらも壊さないときは0.57です。「求めた値」は、片方だけを壊した実験から求めました。

## なぜ等しいのか

画像を8×8の区画に分け、区画の場所も、区画の中の画素も、ばらばらに並べ替えます。こうしてできた画像は、裏返しても、もう一度並べ替えても、もう変わりません。壊すという変化の**つり合いの状態**です。

ここから見ると、壊すことは可逆な変化になります。可逆な変化では、XからYへの移りやすさと、YからXへの移りやすさが等しくなります。化学反応の平衡と同じ理屈です。

そこで、集合Xの構造を、つり合いの状態 $`X_\circ`$ からのへだたりとして測ります。Cは、特徴の共分散行列です。

```math
\mathbf{G}_X=\log\mathbf{C}_{X_\circ}-\log\mathbf{C}_X
```

共通の構造の量は、2つの構造の内積です。

```math
\langle X,\,Y\rangle=\mathrm{tr}(\mathbf{G}_X\mathbf{G}_Y)
```

測る原点を学習画像に移すと、両辺の差は変化の1.3から1.4倍になり、相反則は消えます。

## どの表現の構造も、細部と配置と関係に分かれる

相反則によれば、裏返しは鏡映、並べ替えは射影としてふるまいます。そのため、どの表現の構造も、部分の中の**細部**、部分の**配置**、両者の**関係**の3つに、重なりなく分かれます。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/parts-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/parts-dark.svg">
    <img src="assets/parts-light.svg" width="100%" alt="上：車の画像。区画を並べ替えると細部が、区画の中を並べ替えると配置が残り、両方を並べ替えると何も残らない。下：それぞれのネットワークから見た、構造の内訳。">
  </picture>
</p>

表現の違いは、法則の違いではなく、この内訳の違いです。内訳は、**何を見て、何のために学習したか**で決まります。

- **何のために。** 同じ画像を見せると、画像の生成を学習したネットワークは、見分けることを学習したネットワークよりも、関係を多く捉えます。ImageNetの画像では43%と20〜25%、CIFAR-10の画像では52〜68%と24〜44%です。同じネットワークに、同じ画像で、クラスを当てることだけを学習させると、関係は52%から24%に、細部は12%から2%に減ります。
- **何を見て。** 同じ拡散モデルを、区画を毎回並べ替えた画像で学習させると、自然の画像を見せても、関係は52%ではなく15%しか捉えられません。学習が書き込むのは、学習画像に含まれる規則です。

どの場合も、相反則は同じように成り立ちます。法則は、学習によりません。

## 画像の種類を分けるのは、関係

2つの集合が似ている理由も、同じ3つに分けられます。学習画像の細部、配置、関係のうち、ほかの種類の画像とも共有される割合を、層の深さごとに測りました。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/depth-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/depth-dark.svg">
    <img src="assets/depth-light.svg" width="100%" alt="ほかの種類の画像とも共有される割合。VGG16でもDINOv2でも、細部と配置の割合は、深さによらず7割から8割ほどで変わらない。関係の割合だけが、深い層ほど下がる。学習の前のネットワークには、この変化はない。">
  </picture>
</p>

細部は、浅い層でも深い層でも、同じように共有されます。学習のあとは、層が深くなるほど、関係だけが、画像の種類ごとに違っていきます。学習の前には、この変化はありません。5つの拡散モデルでも、細部は81%以上が共有されるのに、関係は15〜44%しか共有されません。

## 世界の対称性が、表現に映る

裏返しが鏡映なので、向きを区別する構造の割合も測れます。CIFAR-10、SVHN、CelebAでそれぞれ学習した3つの拡散モデルから見た値（%）です。

<table>
<tr><th align="left">画像の集合</th><th align="right">上下の区別</th><th align="right">左右の区別</th></tr>
<tr><td nowrap>EuroSAT（衛星写真）</td><td align="right">0、1、0</td><td align="right">0、0、0</td></tr>
<tr><td nowrap>CelebA（顔）</td><td align="right">10、9、18</td><td align="right">0、0、0</td></tr>
<tr><td nowrap>Places365（風景）</td><td align="right">5、3、3</td><td align="right">0、0、0</td></tr>
<tr><td nowrap>Caltech-101（物の写真）</td><td align="right">7、3、3</td><td align="right">2、1、1</td></tr>
<tr><td nowrap>GTSRB（標識）</td><td align="right">8、8、10</td><td align="right">5、4、6</td></tr>
<tr><td nowrap>MNIST（数字）</td><td align="right">9、7、6</td><td align="right">10、7、6</td></tr>
</table>

真上から撮った衛星写真には、特別な向きがありません。重力は上下を区別しますが、左右は区別しません。左右の決まった形があるのは、数字や標識のような、人が作った記号です。写真でも、人が物の向きをそろえると、左右の区別が現れます。Caltech-101では、物が同じ側を向くように、一部の種類の写真が手作業で裏返されています。どのモデルから見ても、その画像を学習したかどうかによらず、同じ違いが現れます。

## どこまで成り立つか

壊したことによる変化のうち、相反則で説明できる割合です。

<table>
<tr><th align="left"></th><th align="left">学習画像、表現</th><th align="right">特徴<br>の数</th><th align="right" nowrap>集合</th><th align="right">片方を<br>壊す</th><th align="right">両方を<br>壊す</th></tr>
<tr><td nowrap rowspan="5">拡散モデル</td><td nowrap>CIFAR-10</td><td align="right">1,738</td><td align="right">17</td><td align="right"><b>99.3%</b></td><td align="right"><b>99.1%</b></td></tr>
<tr><td nowrap>SVHN</td><td align="right">215</td><td align="right">17</td><td align="right"><b>99.4%</b></td><td align="right"><b>98.7%</b></td></tr>
<tr><td nowrap>CelebA</td><td align="right">1,258</td><td align="right">17</td><td align="right"><b>99.2%</b></td><td align="right"><b>99.6%</b></td></tr>
<tr><td nowrap>ImageNet-64</td><td align="right">2,598</td><td align="right">13</td><td align="right"><b>96.7%</b></td><td align="right"><b>96.1%</b></td></tr>
<tr><td nowrap>FashionMNIST</td><td align="right">911</td><td align="right">11</td><td align="right"><b>97.4%</b></td><td align="right"><b>94.5%</b></td></tr>
<tr><td nowrap rowspan="12">ほかの表現</td><td nowrap>画素の値（CIFAR-10）</td><td align="right">1,249</td><td align="right">17</td><td align="right"><b>99.8%</b></td><td align="right"><b>99.8%</b></td></tr>
<tr><td nowrap>小さな拡散モデル、学習の前（CIFAR-10）</td><td align="right">1,048</td><td align="right">17</td><td align="right"><b>99.6%</b></td><td align="right"><b>99.2%</b></td></tr>
<tr><td nowrap>小さな拡散モデル、学習のあと（CIFAR-10）</td><td align="right">766</td><td align="right">17</td><td align="right"><b>99.4%</b></td><td align="right"><b>99.1%</b></td></tr>
<tr><td nowrap>同じネットワーク、クラスを学習（CIFAR-10）</td><td align="right">856</td><td align="right">17</td><td align="right"><b>99.3%</b></td><td align="right"><b>98.7%</b></td></tr>
<tr><td nowrap>生成のTransformer U-ViT（CIFAR-10）</td><td align="right">1,107</td><td align="right">9</td><td align="right"><b>98.6%</b></td><td align="right"><b>99.6%</b></td></tr>
<tr><td nowrap>VGG16、学習の前（ImageNet-64）</td><td align="right">970</td><td align="right">10</td><td align="right"><b>99.3%</b></td><td align="right"><b>99.2%</b></td></tr>
<tr><td nowrap>分類器 VGG16（ImageNet-64）</td><td align="right">752</td><td align="right">10</td><td align="right"><b>98.9%</b></td><td align="right"><b>99.1%</b></td></tr>
<tr><td nowrap>VGG16の最後の層だけ（ImageNet-64）</td><td align="right">136</td><td align="right">10</td><td align="right"><b>95.1%</b></td><td align="right"><b>97.3%</b></td></tr>
<tr><td nowrap>分類器 Inception-v3（ImageNet-64）</td><td align="right">1,824</td><td align="right">10</td><td align="right"><b>98.1%</b></td><td align="right"><b>96.5%</b></td></tr>
<tr><td nowrap>DINOv2、学習の前（ImageNet-64）</td><td align="right">490</td><td align="right">10</td><td align="right"><b>100.0%</b></td><td align="right"><b>100.0%</b></td></tr>
<tr><td nowrap>自己教師あり学習 DINOv2（ImageNet-64）</td><td align="right">1,425</td><td align="right">10</td><td align="right"><b>99.1%</b></td><td align="right"><b>98.9%</b></td></tr>
<tr><td nowrap>DINOv2の最後の層だけ（ImageNet-64）</td><td align="right">150</td><td align="right">10</td><td align="right"><b>96.9%</b></td><td align="right"><b>96.1%</b></td></tr>
</table>

## 試していない実験の結果を求める

- **2つの壊し方を重ねる。** 学習画像を2通りに壊したあとに残る構造は、1つずつ壊した実験から求められます。56通りで、測った値との差は0.05です。失われる量を足し算する考えでは差が0.31になり、39通りで、残る構造が負になります。
- **壊れた未知の画像。** 学習していない種類の画像を壊したときの見え方を、その画像を1枚も壊さずに求められます。のべ700通りで、変化の99.4%を説明します。
- **判定する画像は、壊さなくてよい。** 見慣れない画像を見分けるAUROCは、判定する画像を10通りに壊して90.2%、学習画像のほうを壊しておいて91.8%です（5つのモデルの平均）。1枚につきネットワークを1回通すだけですみます。

## 限界

- 相反則は近似です。両方の集合の細部を並べ替えると、共通の構造は、求めた値より平均で最大0.08大きくなります。ImageNet-64のモデルでは、両方の区画を並べ替えると、求めた値の0.27に対して0.41に、FashionMNISTのモデルでは、両方を半分ずらすと、0.39に対して0.55になります。
- 場所だけを変える壊し方の法則です。縮小のように画素の値を変えると、つり合いの状態も変わり、両辺の差は変化の0.5から1.8倍になります。
- 等しいのは、集合に共通する構造の量です。1枚ごとの見え方や、クラスを見分ける正解率は、等しくなるとは限りません。

## 数値を確かめる

論文の数値は、画像もGPUも使わずに求め直せます。数秒で終わります。

```bash
pip install numpy
python code/scripts/recompute.py
```

```python
import sys; sys.path.insert(0, "code")
from reciprocity.law import Network

net = Network("l6svhn")                          # SVHNの拡散モデル。Sは学習画像
net.overlap("S", "LO", "cifar10_test", "I")      # 学習画像の細部を壊し、CIFAR-10と比べる：0.30
net.overlap("S", "I", "cifar10_test", "LO")      # CIFAR-10の細部を壊し、学習画像と比べる：0.31
net.overlap("S", "UD", "cifar10_test", "UD")     # どちらも上下に裏返す：0.58
net.overlap("S", "P100", "cifar10_test", "LO")   # 一方の配置と、もう一方の細部を壊す：−0.02
net.parts("S", "cifar10_test")                   # 共通の構造のうち、細部、配置、関係
net.directions("S")                              # 上下、左右、縦横を区別する構造の割合
```

画像から測り直す手順は、[`code/README.md`](code/README.md)にあります。学習済みの重みと、データセットは含みません。

## ファイルの構成

- [`paper`](paper)：論文の[PDF](paper/Reciprocity_JA.pdf)と、[LaTeXソース](paper/ja)
- [`code`](code)：特徴の読み取り、測定、解析のコードと、[結果の数値](code/results)
- [`assets`](assets)：このページの図
