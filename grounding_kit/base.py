# -*- coding: utf-8 -*-
"""稳定契约层：通道、屏幕源、平台适配器、执行器、验证器与运行时上下文。

上层 Agent 只依赖这里定义的接口；换 OCR 引擎、换坐标模型、换操作系统都不需要改调用方。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import EffectiveConfig, GroundingConfig
from .types import (
    Action, ActionOutcome, Candidate, ChannelCapabilities, CoordinateSpace,
    ElementNode, GroundingQuery, GroundingResult, ObserveResult,
    Screenshot, VerifyResult, VerifySpec,
)


# ---------------------------------------------------------------- 运行时上下文

@dataclass
class GroundingContext:
    """一次会话的可注入运行时。所有外部能力都通过这里注入，核心包不绑定任何平台 SDK。"""
    config: GroundingConfig = field(default_factory=GroundingConfig)
    telemetry: Any = None
    registry: Any = None
    screen_source: Any = None          # ScreenSource
    adapter: Any = None                # PlatformAdapter
    executor: Any = None               # ActionExecutor
    ocr_backend: Any = None            # adapters.ocr_backend.OcrBackend
    llm_client: Any = None             # adapters.llm_client.LLMClient（L3/L4）
    llm_selector: Any = None           # OCR 消歧用的小模型；None 时回落 llm_client
    cdp_client: Any = None             # 浏览器 CDP 调用器
    confirm_callback: Optional[Callable[[str, GroundingResult], bool]] = None
    snapshots: Any = None             # cache.SnapshotStore，由 CascadingGrounding 注入
    candidate_pool: List[Candidate] = field(default_factory=list)
    effective: Optional[EffectiveConfig] = None
    coordinate_space: CoordinateSpace = field(default_factory=CoordinateSpace)
    _screenshot_cache: Dict[str, Screenshot] = field(default_factory=dict)

    def selector(self) -> Any:
        return self.llm_selector or self.llm_client

    def capture(self, query: GroundingQuery, fresh: bool = True) -> Screenshot:
        if self.screen_source is None:
            return Screenshot(screen_id=query.screen_id, width=int(query.screen_size[0]),
                              height=int(query.screen_size[1]), layout_hash="")
        if not fresh:
            cached = self._screenshot_cache.get(query.screen_id)
            if cached is not None:
                return cached
        shot = self.screen_source.capture()
        shot.screen_id = query.screen_id or shot.screen_id
        if shot.width <= 0 and query.screen_size:
            shot.width, shot.height = int(query.screen_size[0]), int(query.screen_size[1])
        self._screenshot_cache[query.screen_id] = shot
        return shot

    def snapshot(self, query: GroundingQuery, fresh: bool = True) -> List[ElementNode]:
        if self.adapter is None:
            return []
        return list(self.adapter.snapshot(query.app_id, fresh=fresh) or [])

    def space(self, query: GroundingQuery) -> CoordinateSpace:
        w, h = query.screen_size
        space = self.coordinate_space
        if (w, h) != (0.0, 0.0):
            space.screen_size = (float(w), float(h))
        if self.adapter is not None and getattr(self.adapter, "space", None) is not None:
            adapter_space = self.adapter.space
            if isinstance(adapter_space, CoordinateSpace):
                space.scale_factor = adapter_space.scale_factor
                space.origin = adapter_space.origin
                space.window_origin = adapter_space.window_origin
        return space

    def add_candidates(self, candidates: List[Candidate]) -> None:
        """跨通道累积候选池：供 SoM 编号与失败重试 next-best 使用。"""
        known = {c.id for c in self.candidate_pool}
        for c in candidates:
            if c.id not in known:
                self.candidate_pool.append(c)
                known.add(c.id)

    def reset_pool(self) -> None:
        self.candidate_pool.clear()

    def invalidate_screenshot(self, screen_id: str = "") -> None:
        if screen_id:
            self._screenshot_cache.pop(screen_id, None)
        else:
            self._screenshot_cache.clear()


# ---------------------------------------------------------------- 感知通道

class PerceptionChannel(ABC):
    """所有感知通道的统一契约。

    约定：
    * 无候选时返回空列表，**不要抛异常**，由路由器统一决定升级；
    * 缺依赖 / 权限未授予 / 端点未配置时 available() 返回 (False, 原因)，级联跳过；
    * score() 只在通道内部归一到 0..1，跨通道不做统一 softmax；
    * 需要模型时把实际调用次数写进 ObserveResult.llm_calls。
    """
    name: str = "base"
    version: str = "0.1.0"

    def __init__(self, options: Optional[Dict[str, Any]] = None):
        self.options: Dict[str, Any] = dict(options or {})

    def capabilities(self) -> ChannelCapabilities:
        return ChannelCapabilities(version=self.version)

    def available(self, ctx: GroundingContext) -> Tuple[bool, str]:
        return True, ""

    @abstractmethod
    def observe(self, query: GroundingQuery, ctx: GroundingContext) -> ObserveResult:
        ...

    def score(self, candidate: Candidate, query: GroundingQuery) -> float:
        return max(0.0, min(1.0, candidate.score))

    def verification_for(self, result: GroundingResult, ctx: GroundingContext) -> VerifySpec:
        return VerifySpec(hint="观察执行后界面是否按预期变化", prefer_channel=self.name)

    def health(self, ctx: GroundingContext) -> bool:
        ok, _ = self.available(ctx)
        return ok


# ---------------------------------------------------------------- 屏幕源

class ScreenSource(ABC):
    @abstractmethod
    def capture(self) -> Screenshot:
        ...


class InMemoryScreenSource(ScreenSource):
    """零依赖屏幕源：注入截图对象；用于离线回放、测试与无平台环境。"""
    def __init__(self, screenshot: Optional[Screenshot] = None,
                 factory: Optional[Callable[[], Screenshot]] = None):
        self._screenshot = screenshot
        self._factory = factory

    def capture(self) -> Screenshot:
        if self._factory is not None:
            return self._factory()
        return self._screenshot or Screenshot(layout_hash="")


# ---------------------------------------------------------------- 执行器

class ActionExecutor(ABC):
    @abstractmethod
    def execute(self, result: GroundingResult, action: Action,
                ctx: GroundingContext) -> ActionOutcome:
        ...

    def execute_direct(self, action: Action, ctx: GroundingContext) -> ActionOutcome:
        """热键 / 返回 / 等待等无需 grounding 的动作直执。"""
        return ActionOutcome(success=False, message="未实现直执动作")


class DefaultExecutor(ActionExecutor):
    """affordances 优先使用原生语义动作，否则退回坐标点击。"""
    def __init__(self, adapter: Any = None):
        self.adapter = adapter

    def execute(self, result: GroundingResult, action: Action,
                ctx: GroundingContext) -> ActionOutcome:
        adapter = self.adapter or ctx.adapter
        if adapter is None:
            return ActionOutcome(False, message="未注入 PlatformAdapter")
        cand = result.candidate
        aff = set(cand.affordances if cand else [])
        native_op = ""
        if action.op == "type" and "set_value" in aff:
            native_op = "set_value"
        elif action.op in ("click", "select") and "native_press" in aff:
            native_op = "native_press"
        if native_op and cand and cand.ref and getattr(adapter, "capabilities", None):
            try:
                ok = adapter.native_action(cand.ref, native_op, action.args)
                if ok:
                    return ActionOutcome(True, native_used=True, message="原生语义动作成功")
            except Exception as exc:      # 原生动作失败 → 允许合成点击兜底
                return ActionOutcome(False, message="原生动作异常: %s" % exc)
        p = result.point or (cand.center() if cand else None)
        if p is None:
            return ActionOutcome(False, message="无可执行坐标", error=None)
        try:
            adapter.click(p.x, p.y)
            return ActionOutcome(True, native_used=False, message="坐标点击成功")
        except Exception as exc:
            return ActionOutcome(False, message="点击异常: %s" % exc)

    def execute_direct(self, action: Action, ctx: GroundingContext) -> ActionOutcome:
        adapter = self.adapter or ctx.adapter
        if adapter is None:
            return ActionOutcome(True, message="无适配器：仅记录直执动作")
        try:
            if action.op == "hotkey":
                adapter.hotkey(*action.args.get("keys", []))
            elif action.op == "back":
                adapter.hotkey("BACK")
            elif action.op == "wait":
                pass
            return ActionOutcome(True, message="直执完成")
        except Exception as exc:
            return ActionOutcome(False, message="直执异常: %s" % exc)


class CallableExecutor(ActionExecutor):
    """注入式执行器：fn(result, action, ctx) -> ActionOutcome。"""
    def __init__(self, fn: Callable[[GroundingResult, Action, GroundingContext], ActionOutcome],
                 direct_fn: Optional[Callable[[Action, GroundingContext], ActionOutcome]] = None):
        self._fn = fn
        self._direct_fn = direct_fn

    def execute(self, result: GroundingResult, action: Action,
                ctx: GroundingContext) -> ActionOutcome:
        return self._fn(result, action, ctx)

    def execute_direct(self, action: Action, ctx: GroundingContext) -> ActionOutcome:
        if self._direct_fn:
            return self._direct_fn(action, ctx)
        return ActionOutcome(True, message="直执（注入）")


# ---------------------------------------------------------------- 验证器

class Verifier(ABC):
    @abstractmethod
    def verify(self, result: GroundingResult, spec: VerifySpec,
               ctx: GroundingContext, fresh: bool = True) -> VerifyResult:
        ...
