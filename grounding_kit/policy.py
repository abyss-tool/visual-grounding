# -*- coding: utf-8 -*-
"""级联策略：动作类型路由、四级配置合并、预算裁剪与自适应路由。

级联不必然严格串行：热键/返回/等待直执；Chrome 把 DOM 提前；画布类应用直接跳到视觉通道；
按应用画像长期统计可把 a11y 提权或降权，且每次决策写入 trace 的 reason。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .config import NO_GROUNDING_ACTIONS, EffectiveConfig, GroundingConfig
from .registry import ChannelRegistry
from .types import ActionType, CostTier, GroundingQuery, GroundingResult
from .utils import short_hash


@dataclass
class AppProfile:
    attempts: int = 0
    hits: int = 0
    verify_pass: int = 0
    llm_free: int = 0
    by_channel: Dict[str, int] = field(default_factory=dict)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.attempts if self.attempts else 0.0

    @property
    def verify_rate(self) -> float:
        return self.verify_pass / self.attempts if self.attempts else 0.0


class CascadePolicy:
    def __init__(self, config: GroundingConfig, registry: ChannelRegistry,
                 telemetry: Any = None):
        self.config = config
        self.registry = registry
        self.telemetry = telemetry
        self._profiles: Dict[str, AppProfile] = {}
        self.profile_min_samples = 20

    def needs_grounding(self, action_type: ActionType) -> bool:
        return action_type not in NO_GROUNDING_ACTIONS

    def effective(self, query: GroundingQuery) -> EffectiveConfig:
        return self.config.effective(query)

    def resolve_chain(self, query: GroundingQuery, eff: EffectiveConfig) -> List[str]:
        order = list(eff.channel_order)

        # 自适应路由：有足够样本才调整，且决策可解释、可回滚
        if eff.adaptive_routing:
            key = short_hash(query.app_id or query.platform or "unknown")
            prof = self._profiles.get(key)
            if prof and prof.attempts >= self.profile_min_samples:
                if prof.hit_rate >= 0.95 and prof.verify_rate >= 0.95 and "a11y" in order:
                    order.remove("a11y")
                    order.insert(0, "a11y")
                elif prof.hit_rate < 0.30 and "a11y" in order and len(order) > 2:
                    order.remove("a11y")
                    order.append("a11y")   # 树质量差的应用降权，避免反复重试

        # 预算裁剪：allow_llm / allow_cloud / 动作支持性
        filtered: List[str] = []
        for name in order:
            if name in filtered:
                continue
            try:
                cap = self.registry.capabilities(name)
            except Exception:
                continue
            if cap.needs_llm and not eff.allow_llm:
                continue
            if cap.cost_tier is CostTier.CLOUD_MODEL and not eff.allow_cloud:
                continue
            if query.action_type not in cap.actions:
                continue
            filtered.append(name)
        # max_escalations 限制升级次数：链长 <= 首次尝试 + 升级次数
        max_len = max(1, eff.max_escalations + 1)
        return filtered[:max_len]

    def record_result(self, query: GroundingQuery, result: GroundingResult,
                      verified: bool = False) -> None:
        key = short_hash(query.app_id or query.platform or "unknown")
        prof = self._profiles.setdefault(key, AppProfile())
        prof.attempts += 1
        if result.ok:
            prof.hits += 1
            prof.by_channel[result.source_channel] = prof.by_channel.get(result.source_channel, 0) + 1
        if result.llm_calls == 0:
            prof.llm_free += 1
        if verified:
            prof.verify_pass += 1

    def mark_verified(self, query: GroundingQuery, result: GroundingResult) -> None:
        """闭环复检通过后只累加 verify_pass，不重复计入 attempts。"""
        key = short_hash(query.app_id or query.platform or "unknown")
        prof = self._profiles.setdefault(key, AppProfile())
        prof.verify_pass += 1

    def shadow(self, query: GroundingQuery, decision: str, detail: Dict[str, Any]) -> None:
        """影子模式：记录「若升级 / 若换通道会怎样」，用于离线调参而不影响线上。"""
        if self.telemetry and self.config.shadow_mode:
            self.telemetry.record("shadow_decision", decision=decision,
                                  app=short_hash(query.app_id), **detail)

    def profile(self, app_id: str) -> Optional[AppProfile]:
        return self._profiles.get(short_hash(app_id))
