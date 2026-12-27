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

## 3つ目の対称性

表現の対称性として調べられてきたのは、画像を変えても特徴が変わらない**不変性**と、特徴が決まった写像で動く**同変性**です。どちらも、1枚の画像の特徴がどう動くかを決めます。相反則は、これに続く、3つ目の対称性を表します。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/symmetry-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/symmetry-dark.svg">
    <img src="assets/symmetry-light.svg" width="100%" alt="不変性：画像を裏返しても、特徴は変わらない。同変性：画像を裏返すと、特徴は、決まった写像で動く。相反性：壊した集合を縦に、そのままの集合を横に並べた、共通する構造の表が、対角線について対称になる。">
  </picture>
</p>

壊した集合を縦に、そのままの集合を横に並べて、共通の構造の表を作ると、相反則は、この表が対称だということになります。これを**相反性**と呼びます。1枚の画像ではなく、2つの集合の関係についての対称性なので、部分を無作為に並べ替えるような、元に戻せない変え方にも成り立ちます。1枚ごとに見れば、学習したネットワークは、不変でも同変でもありません。裏返したりずらしたりした画像の特徴は、もとの画像の特徴から、最もよく合う直交行列で求めても、ばらつきの−33〜18%しか説明できません。それでも、相反性は現れます。

相反性は、壊すことが、集合の構造に、線形で対称に働くことと同じです。実際、ある集合の構造を、ほかの集合の構造の和で表しておくと、壊したあとも、同じ和がほとんどそのまま使えます（表せる割合は74.4%で、壊したあとに合わせ直しても75.1%）。JPEG圧縮や縮小も線形に働きますが、つり合いの状態を変えてしまうので、対称にはなりません。

## どの表現の構造も、細部と配置と関係に分かれる

画像を8×8の区画に分けます。区画の場所を並べ替えると、区画の中の**細部**だけが残ります。区画の中を並べ替えると、区画の**配置**だけが残ります。どちらを並べ替えても失われるのが、両者の**関係**です。画像の分布の上では、この3つは厳密に直交します。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/parts-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/parts-dark.svg">
    <img src="assets/parts-light.svg" width="100%" alt="上：車の画像。区画を並べ替えると細部が、区画の中を並べ替えると配置が残り、両方を並べ替えると何も残らない。下：それぞれのネットワークから見た、構造の内訳。">
  </picture>
</p>

表現から見た構造では、並べ替えた画像が、決まった倍率で強く、または弱く見えます。そのため、片方の集合だけを並べ替えたときと、両方を並べ替えたときとで、残る量は同じになりません（ImageNet-64の拡散モデルで区画を並べ替えると、両方のときは、片方のときの1.42倍）。この倍率は、ネットワークと並べ替え方ごとに1つで、学習画像だけから求めた値が、ほかの集合にも当てはまります（38通りのうち34通りで、誤差が小さくなります）。上の内訳は、倍率によらないように、学習画像の構造を、細部だけの画像の構造と、配置だけの画像の構造の、最もよく合う和で表し、残りを関係としたものです。

表現の違いは、法則の違いではなく、この内訳の違いです。内訳は、**何を見て、何のために学習したか**で変わります。

- **何のために。** 画像の生成を学習した7つのネットワークでは、どれも関係が最も大きく、56〜73%を占めます。同じネットワークに、同じ画像で、クラスを当てることだけを学習させると、関係は56%から29%に、細部は10%から1%に減ります。
- **何を見て。** 同じ拡散モデルを、区画を毎回並べ替えた画像で学習させると、自然の画像を見せても、関係は56%ではなく36%しか捉えられません。学習が書き込むのは、学習画像に含まれる規則です。

どの場合も、相反則は同じように成り立ちます。

## 画像の種類を分けるのは、関係

2つの集合が似ている理由も、同じ3つに分けられます。学習画像の細部、配置、関係のうち、ほかの種類の画像とも共有される割合を、層の深さごとに測りました。

<p align="center">
  <picture>
    <source media="(max-width: 500px)" srcset="assets/depth-phone.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/depth-dark.svg">
    <img src="assets/depth-light.svg" width="100%" alt="ほかの種類の画像とも共有される割合。細部は、VGG16でもDINOv2でも、深さによらず73〜82%。関係は、深い層ほど下がり、VGG16では82%から60%に、DINOv2では66%から55%になる。">
  </picture>
</p>

細部は、浅い層でも深い層でも、同じように共有されます（73〜82%）。関係は、深い層ほど、画像の種類ごとに違っていきます。学習した11の表現のすべてで、ほかの種類の画像と最も共有されないのは、関係です。5つの拡散モデルでは、細部の81%以上が共有されるのに、関係は20〜47%しか共有されません。

## 世界の対称性が、表現に映る

裏返しが鏡映なので、向きを区別する構造の割合も測れます。CIFAR-10、SVHN、CelebAでそれぞれ学習した3つの拡散モデルから見た値（%）です。

<table>
<tr><th align="left">画像の集合</th><th align="right">上下の区別</th><th align="right">左右の区別</th></tr>
<tr><td nowrap>EuroSAT（衛星写真）</td><td align="right" nowrap>1、0、0</td><td align="right" nowrap>1、0、0</td></tr>
<tr><td nowrap>CelebA（顔）</td><td align="right" nowrap>8、10、13</td><td align="right" nowrap>0、0、0</td></tr>
<tr><td nowrap>Places365（風景）</td><td align="right" nowrap>3、4、3</td><td align="right" nowrap>0、0、0</td></tr>
<tr><td nowrap>Caltech-101（物の写真）</td><td align="right" nowrap>6、3、3</td><td align="right" nowrap>2、1、1</td></tr>
<tr><td nowrap>GTSRB（標識）</td><td align="right" nowrap>8、8、10</td><td align="right" nowrap>5、4、6</td></tr>
<tr><td nowrap>MNIST（数字）</td><td align="right" nowrap>9、8、6</td><td align="right" nowrap>9、8、6</td></tr>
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

この割合は、変化の大きい並べ替えで、ほとんど決まります。並べ替えを含む5通りだけなら、どの表現でも96.8%以上です（最後の層だけの特徴を除く）。元に戻せる5通り（裏返しとずらし）だけで測ると、15の表現では86.3%以上ですが、ImageNetの画像を見せたVGG16、Inception-v3、DINOv2と、区画を並べ替えた画像で学習したネットワークでは、共通の構造がもともとほとんど変わらないので、相反則が成り立つかどうかを、はっきりとは確かめられません。

## 試していない実験の結果を求める

- **2つの壊し方を重ねる。** 学習画像を2通りに壊したあとに残る構造は、1つずつ壊した実験から求められます。56通りで、測った値との差は0.05です。失われる量を足し算する考えでは差が0.31になり、39通りで、残る構造が負になります。
- **壊れた未知の画像。** 学習していない種類の画像を壊したときの見え方を、その画像を1枚も壊さずに求められます。のべ700通りで、変化の99.4%を説明します。
- **判定する画像は、壊さなくてよい。** 見慣れない画像を見分けるAUROCは、判定する画像を10通りに壊して90.2%、学習画像のほうを壊しておいて91.8%です（5つのモデルの平均）。1枚につきネットワークを1回通すだけですみます。

## 限界

- 相反則は近似です。両方の集合の細部を並べ替えると、上の倍率のために、共通の構造は、求めた値より平均で最大0.08大きくなります。ImageNet-64のモデルでは、両方の区画を並べ替えると、求めた値の0.27に対して0.41に、FashionMNISTのモデルでは、両方を半分ずらすと、0.39に対して0.55になります。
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
net.gain("P100")                                 # 区画を並べ替えた画像が、何倍強く見えるか
net.directions("S")                              # 上下、左右、縦横を区別する構造の割合
```

画像から測り直す手順は、[`code/README.md`](code/README.md)にあります。学習済みの重みと、データセットは含みません。

## ファイルの構成

- [`paper`](paper)：論文の[PDF](paper/Reciprocity_JA.pdf)と、[LaTeXソース](paper/ja)
- [`code`](code)：特徴の読み取り、測定、解析のコードと、[結果の数値](code/results)
- [`assets`](assets)：このページの図
