# -*- coding: utf-8 -*-
"""通道插件注册与发现。

* 内置插件静态注册；第三方插件可通过 Python entry points
  （group = "grounding_kit.channels"）或显式 register_channel 注入；
* 插件声明 capabilities 与 cost_tier，路由器据此在 allow_llm=false / 离线模式
  下自动裁剪可用链；
* 插件缺依赖时注册为 unavailable，而不是整体导入报错。
"""
from __future__ import annotations

import importlib.metadata as _metadata
from typing import Any, Callable, Dict, List, Optional, Tuple

from .types import ChannelCapabilities, DependencyMissing

ENTRY_POINT_GROUP = "grounding_kit.channels"

ChannelFactory = Callable[..., Any]


class ChannelRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, ChannelFactory] = {}
        self._caps: Dict[str, ChannelCapabilities] = {}
        self._loaded_entry_points = False

    def register(self, name: str, factory: ChannelFactory,
                 capabilities: Optional[ChannelCapabilities] = None,
                 replace: bool = False) -> None:
        if name in self._factories and not replace:
            raise ValueError("通道已注册: %s（如需覆盖请传 replace=True）" % name)
        self._factories[name] = factory
        if capabilities is not None:
            self._caps[name] = capabilities

    def unregister(self, name: str) -> None:
        self._factories.pop(name, None)
        self._caps.pop(name, None)

    def names(self) -> List[str]:
        return list(self._factories.keys())

    def capabilities(self, name: str) -> ChannelCapabilities:
        cap = self._caps.get(name)
        if cap is None:
            try:
                ch = self.create(name)
                cap = ch.capabilities() if ch else ChannelCapabilities()
                if ch:
                    self._caps[name] = cap
            except Exception:
                cap = ChannelCapabilities()
        return cap or ChannelCapabilities()

    def create(self, name: str, options: Optional[Dict[str, Any]] = None) -> Any:
        factory = self._factories.get(name)
        if factory is None:
            raise DependencyMissing("未注册通道: %s" % name,
                                    hint="检查配置 channel_order 或调用 register_channel()")
        # options 允许为空；部分插件构造函数只接受关键字参数
        try:
            return factory(**(options or {}))
        except TypeError:
            return factory(options or {})

    def load_entry_points(self, group: str = ENTRY_POINT_GROUP) -> List[str]:
        """发现第三方插件；失败静默跳过，绝不影响核心可用性。"""
        loaded: List[str] = []
        try:
            eps = _metadata.entry_points()
            items = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
            for ep in items:
                try:
                    obj = ep.load()
                    name = getattr(obj, "name", ep.name)
                    if name not in self._factories:
                        self.register(name, lambda _o=obj, **kw: _o(**kw))
                        loaded.append(name)
                except Exception:
                    continue
        except Exception:
            pass
        self._loaded_entry_points = True
        return loaded

    def available_names(self, ctx: Any, allow_llm: bool = True,
                        allow_cloud: bool = False) -> List[str]:
        """按预算裁剪：needs_llm 且未授权 / 云端未授权 / 通道不可用的名字被剔除。"""
        out: List[str] = []
        for name in self.names():
            cap = self.capabilities(name)
            if cap.needs_llm and not allow_llm:
                continue
            if cap.cost_tier.value == "cloud_model" and not allow_cloud:
                continue
            try:
                ch = self.create(name)
                ok, _ = ch.available(ctx)
                if not ok:
                    continue
            except Exception:
                continue
            out.append(name)
        return out


_DEFAULT_REGISTRY = ChannelRegistry()


def default_registry() -> ChannelRegistry:
    return _DEFAULT_REGISTRY


def register_channel(name: str, *, capabilities: Optional[ChannelCapabilities] = None,
                     replace: bool = False, registry: Optional[ChannelRegistry] = None):
    """装饰器 / 直接调用两用的注册入口。

    用法::

        @register_channel("my_ocr", capabilities=ChannelCapabilities(...))
        class MyOcrChannel(PerceptionChannel): ...
    """
    reg = registry or _DEFAULT_REGISTRY

    def deco(obj):
        reg.register(name, obj, capabilities=capabilities, replace=replace)
        return obj

    return deco


def register_factory(name: str, factory: ChannelFactory,
                     capabilities: Optional[ChannelCapabilities] = None,
                     registry: Optional[ChannelRegistry] = None) -> None:
    (registry or _DEFAULT_REGISTRY).register(name, factory, capabilities, replace=True)


def build_chain(names: List[str], options_map: Optional[Dict[str, Dict[str, Any]]] = None,
                registry: Optional[ChannelRegistry] = None) -> List[Tuple[str, Any]]:
    """按名字实例化通道；单个插件失败只跳过它，不让整条链崩掉。"""
    reg = registry or _DEFAULT_REGISTRY
    built: List[Tuple[str, Any]] = []
    for name in names:
        try:
            built.append((name, reg.create(name, (options_map or {}).get(name, {}))))
        except Exception:
            continue
    return built
