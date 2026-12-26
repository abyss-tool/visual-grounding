# -*- coding: utf-8 -*-
"""内置通道注册。导入本包即完成静态注册；自定义 registry 会重新登记同一批类。"""
from __future__ import annotations

from typing import Any, Optional

from ..registry import ChannelRegistry, default_registry


def register_builtins(registry: Optional[ChannelRegistry] = None) -> ChannelRegistry:
    # 导入触发各模块顶部的 @register_channel 装饰器
    from . import a11y, dom, llm, ocr  # noqa: F401
    reg = registry or default_registry()
    if reg is not default_registry():
        builtins = [
            a11y.A11yChannel, dom.DomChannel, ocr.OcrChannel,
            llm.SoMChannel, llm.CoordinateChannel, llm.CloudCoordinateChannel,
        ]
        for cls in builtins:
            reg.register(cls.name, cls, capabilities=cls().capabilities(), replace=True)
    return reg


__all__ = ["register_builtins", "A11yChannel", "DomChannel", "OcrChannel",
           "SoMChannel", "CoordinateChannel", "CloudCoordinateChannel"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import a11y, dom, llm, ocr
        for mod in (a11y, dom, ocr, llm):
            if hasattr(mod, name):
                return getattr(mod, name)
    raise AttributeError(name)
