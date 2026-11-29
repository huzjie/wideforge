# 配方：8192 卡切分

```python
from wideforge import plan_parallelism
plan = plan_parallelism(8192, 45, 256)
print(plan.dp, plan.tp, plan.pp, plan.ep)
```

**复用要点**：dp·tp·pp·ep 必须整除设备数；偏好 DP 大省通信、TP 通信贵、PP 有空泡。
