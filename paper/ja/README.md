# 論文の LaTeX ソース

[`../Reciprocity_JA.pdf`](../Reciprocity_JA.pdf) のソースです。体裁には、NeurIPS 2026 の公式スタイル(`neurips_2026.sty`、変更なし)を、プレプリント用の設定で使っています。

`latexmk main.tex` で組めます(upLaTeX、upBibTeX、dvipdfmx。設定は `latexmkrc`)。Overleaf では、コンパイラに LaTeX を選びます。

| ファイル | 内容 |
|---|---|
| `main.tex`, `preamble.tex` | 題名、著者、概要、目次、パッケージとマクロ |
| `sec1.tex` – `sec10.tex` | 本文 |
| `appendix.tex`, `app1.tex` – `app4.tex` | 付録 |
| `tab_*.tex` | 表の中身。もとの数値は [`../../code/results`](../../code/results) にあります |
| `figs/*.tex`, `figs/pdf/*.pdf` | 図の TikZ ソースと、組版済みの図 |
| `refs.bib` | 参考文献 |
