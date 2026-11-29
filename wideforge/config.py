"""配置加载：零依赖 YAML 解析 + JSON 兜底。

支持嵌套 dict 与简单 list / 标量，足够解析 configs/ 下的规格文件。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .errors import ConfigError


def _parse_scalar(s: str) -> Any:
    s = s.strip()
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if s in ("null", "None", "~", ""):
        return None
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    if (s.startswith('"') and s.endswith('"')) or \
       (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    # 内联 list: [a, b, c]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(x) for x in inner.split(",")]
    return s


def _strip_comment(line: str) -> str:
    """去注释（不误伤引号内 #）。"""
    in_s = in_d = False
    for i, ch in enumerate(line):
        if ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "'" and not in_d:
            in_s = not in_s
        elif ch == "#" and not in_s and not in_d:
            return line[:i]
    return line


def _parse_yaml(text: str) -> dict:
    """极简 YAML：支持缩进嵌套、标量、list-item（`- x`）。"""
    lines = [l for l in text.splitlines() if _strip_comment(l).strip()]
    root: dict = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    list_stack: list[Any] = []

    for raw in lines:
        stripped = raw.rstrip()
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()
        if not content:
            continue
        # 弹栈到 <= indent
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            # list item
            item_val = _parse_scalar(content[2:].strip())
            # 找到最近的 list 容器
            if not isinstance(parent, list):
                # 若父是 dict，需要给一个 key 建 list（调用方约定 key 已存在）
                raise ConfigError(f"YAML 列表项缺少父 list: {content}")
            parent.append(item_val)
            stack.append((indent, item_val if isinstance(item_val, (dict, list))
                          else parent))
            continue

        if ":" in content:
            k, _, v = content.partition(":")
            k = k.strip()
            v = v.strip()
            if v == "":
                # 嵌套 dict 或空 list
                child: Any = {}
                if isinstance(parent, dict):
                    parent[k] = child
                else:
                    raise ConfigError(f"列表内不能有命名 key: {content}")
                stack.append((indent, child))
            else:
                val = _parse_scalar(v)
                if isinstance(parent, dict):
                    parent[k] = val
                else:
                    raise ConfigError(f"非 dict 上下文出现 key: {content}")
        else:
            raise ConfigError(f"无法解析行: {content}")
    return root


def load_config(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"配置文件不存在: {path}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    return _parse_yaml(text)


def config_to_arch(cfg: dict) -> Any:
    from .arch import ArchSpec
    a = cfg.get("arch", cfg)
    return ArchSpec(
        name=a.get("name", "from-config"),
        n_layers=int(a.get("n_layers", 45)),
        hidden_size=int(a.get("hidden_size", 4096)),
        n_heads=int(a.get("n_heads", 32)),
        head_dim=int(a.get("head_dim", 128)),
        kv_latent_dim=int(a.get("kv_latent_dim", 512)),
        n_experts=int(a.get("n_experts", 256)),
        top_k=int(a.get("top_k", 12)),
        expert_hidden=int(a.get("expert_hidden", 3072)),
        shared_expert=bool(a.get("shared_expert", True)),
        vocab_size=int(a.get("vocab_size", 152064)),
        max_seq_len=int(a.get("max_seq_len", 1_000_000)),
    )


__all__ = ["load_config", "config_to_arch", "_parse_yaml", "_parse_scalar"]
