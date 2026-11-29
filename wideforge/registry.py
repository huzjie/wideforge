"""可插拔注册表。

用 ``@register("name")`` 装饰器把实现挂到全局注册表，运行时可按键取值，
用于多后端（硬件画像 / 注意力后端 / MoE 实现）的可扩展分发。
"""
from __future__ import annotations

from typing import Any, Callable, Dict


class Registry:
    def __init__(self, name: str):
        self.name = name
        self._items: Dict[str, Any] = {}

    def register(self, key: str | None = None):
        def deco(fn: Callable) -> Callable:
            k = key or fn.__name__
            self._items[k] = fn
            return fn

        return deco

    def get(self, key: str) -> Any:
        if key not in self._items:
            raise KeyError(
                f"{self.name} 注册表不存在 '{key}'，可用: {sorted(self._items)}"
            )
        return self._items[key]

    def keys(self):
        return list(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items


HARDWARE_PROFILES = Registry("hardware")
ARCH_PRESETS = Registry("arch")


def register(name: str):
    """通用注册装饰器（挂到模块级 *_REGISTRY）。"""
    def deco(fn: Callable) -> Callable:
        return fn
    return deco


__all__ = ["Registry", "HARDWARE_PROFILES", "ARCH_PRESETS", "register"]
