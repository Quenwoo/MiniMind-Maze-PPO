# 报告模板来源与使用

当前报告使用作业指定的 [Overleaf 模板](https://www.overleaf.com/read/jngkwhzxrfkb)，项目标题为 **Skabelon til almindelige afleveringer**。

原始文件保存在 [template/](template/)，其中 [skabelon.tex](template/skabelon.tex) 为未经修改的模板源码，[skabelon.pdf](template/skabelon.pdf) 为模板原有示例。来源、原始文件 SHA256 和版式核对结果记录在 [PROVENANCE.json](template/PROVENANCE.json)。

## 沿用的设置

| 项目 | 模板与当前报告 |
| --- | --- |
| 文档类 | `memoir` |
| 类选项 | `a4paper,12pt,oneside,article` |
| 左右边距 | `\setlrmarginsandblock{3cm}{*}{1}` |
| 上下版心 | `\setulmarginsandblock{3cm}{*}{1}`，由模板自动计算并对齐正文行高 |
| 页眉高度 | `\setheadfoot{2cm}{\footskip}` |
| 段首缩进 | `0pt` |
| 正文字体 | Latin Modern |
| 标题 | 模板的 article 风格 `chapter` 标题，无独立封面 |
| 页眉 | 左侧姓名与学号同行；右侧课程，不显示日期；保留横线 |
| 页脚 | 居中显示当前页与总页数 |
| 图表标题 | 小字号、加粗标签 |

模板的丹麦语标签和语言设置改为英文，以满足英文报告要求；姓名保留中文。原有正文、实验数值、图表和参考文献保留。较宽的结果表格限制在模板版心内，不更改页面边距。

## 文件与编译

- [template-preamble.tex](template-preamble.tex)：实际使用的模板导言区及填写后的页眉页脚。
- [main.tex](main.tex)：报告正文入口，引用模板导言区。
- [student.tex](student.tex)：姓名、学号及待填写的 GitHub 仓库链接。
- [main.pdf](main.pdf)：按模板编译后的报告，当前为 14 页。

在项目根目录执行：

```bash
bash report/build.sh
```

需要 `pdflatex`、`bibtex`，以及 `memoir`、英文 `babel`、Latin Modern、CJK 中文字体、`adjustbox`、`siunitx` 等 LaTeX 依赖。编译脚本执行三轮 LaTeX 和一轮 BibTeX，使引用与总页数稳定。无需连接 Overleaf 即可在本地编译。
