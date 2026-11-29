# 贡献指南

1. 零第三方依赖（仅标准库）；
2. 确定性（固定 seed，可复现）；
3. 模块配套单测，`python -m unittest discover -s tests` 全绿；
4. 提交前 `python -m wideforge doctor` 自检；
5. docstring 讲清「是什么/怎么做/为什么」。
