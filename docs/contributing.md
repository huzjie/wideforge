# 贡献指南

1. 零第三方依赖：新代码只用标准库；
2. 确定性：任何随机都用固定 seed，保证可复现；
3. 每个模块配套单测（`tests/`），`python -m unittest discover -s tests` 全绿；
4. 架构决策写成 docstring，讲清「是什么/怎么做/为什么」；
5. 提交前 `python -m wideforge doctor` 自检。
