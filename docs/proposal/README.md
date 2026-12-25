# Risk-Aware Opponent Shaping

[阅读两页原稿](proposal.pdf) · [LaTeX 主文件](proposal.tex) · [参考文献](references.bib)

这份 2026 年 11 月 2 日的课程提案讨论如何在多智能体强化学习中兼顾合作收益与面对不同对手时的个体回报。文中记录的是项目早期的研究计划。后续 HGE-MARL 与 TideLife 的方法和实验结果见[课程项目报告](../RESEARCH_REPORT_ZH.md)。

## 编译

源码采用 ICML 2024 模板，使用 XeLaTeX 和 BibTeX。请在包含 TeX Gyre Termes 字体的 TeX Live 环境中进入本目录，运行以下命令。

```sh
latexmk -xelatex -outdir=build proposal.tex
```

生成的 `build/proposal.pdf` 与目录中的原始 PDF 分开保存。
