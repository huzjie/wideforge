"""统一异常体系。

所有框架异常继承 :class:`WideForgeError`，方便上层一次捕获。
"""


class WideForgeError(Exception):
    """wideforge 根异常。"""


class ConfigError(WideForgeError):
    """配置缺失/非法。"""


class HardwareError(WideForgeError):
    """硬件画像非法。"""


class ArchitectureError(WideForgeError):
    """模型架构规格非法。"""


class ShapeError(WideForgeError):
    """张量维度不匹配。"""


class EngineError(WideForgeError):
    """推理引擎执行错误。"""


class ClusterError(WideForgeError):
    """集群并行切分错误。"""


__all__ = [
    "WideForgeError",
    "ConfigError",
    "HardwareError",
    "ArchitectureError",
    "ShapeError",
    "EngineError",
    "ClusterError",
]
