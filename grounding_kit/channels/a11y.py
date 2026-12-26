# -*- coding: utf-8 -*-
"""L1：无障碍树查询通道（零 LLM 调用，默认首选）。

跨平台节点已由 PlatformAdapter 归一化；本通道只做 role/name 检索、树体裁剪、
ref 绑定与打分。树缺失、自绘画布、AXGroup 摊平、树陈旧都交给后续通道。
"""
from __future__ import annotations

from typing import Any, List

from ..base import GroundingContext, PerceptionChannel
from ..registry import register_channel
from ..types import (
    ActionType, Candidate, ChannelCapabilities, CostTier, GroundingQuery,
    GroundingResult, ObserveResult, VerifySpec, now_ms,
)
from ..utils import clamp, exact_match_score, normalize_role


@register_channel(
    "a11y",
    capabilities=ChannelCapabilities(
        platforms=["*"], actions=list(ActionType), cost_tier=CostTier.FREE,
        needs_llm=False, supports_ref=True, supports_native_action=True, version="0.1.0"),
)
class A11yChannel(PerceptionChannel):
    name = "a11y"
    version = "0.1.0"

    def __init__(self, max_elements: int = 300, interactive_only: bool = True,
                 min_candidate_score: float = 0.35, **kwargs: Any):
        super().__init__(kwargs)
        self.max_elements = max_elements
        self.interactive_only = interactive_only
        self.min_candidate_score = min_candidate_score

    def available(self, ctx: GroundingContext):
        if ctx.adapter is None:
            return False, "未注入 PlatformAdapter（无可用无障碍树）"
        caps = None
        try:
            caps = ctx.adapter.capabilities()
        except Exception:
            pass
        if caps is not None and getattr(caps, "can_query", True) is False:
            return False, "平台适配器声明 can_query=False（权限未授予或平台不支持）"
        return True, ""

    def observe(self, query: GroundingQuery, ctx: GroundingContext) -> ObserveResult:
        t0 = now_ms()
        # 布局未变化时复用候选集（缓存只存候选，不存坐标点）
        if query.snapshot_policy == "cache_ok" and ctx.effective and ctx.effective.cache_enabled:
            cached = [c for c in ctx.candidate_pool if c.source_channel == self.name]
            if cached:
                return ObserveResult(candidates=list(cached), latency_ms=now_ms() - t0,
                                     raw={"from_layout_cache": True})

        nodes = ctx.snapshot(query, fresh=True)
        if not nodes:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["a11y 树为空：升级到 OCR / 视觉通道"])

        selected = [n for n in nodes if (not self.interactive_only or n.is_interactive())]
        truncated = len(selected) > self.max_elements
        # 树体裁剪：先按可交互性与名称命中排序，避免整棵树灌进上下文
        target = query.text_hint or query.instruction
        selected.sort(key=lambda n: -exact_match_score(target, n.name or n.value or n.role))
        selected = selected[: self.max_elements]

        shot = ctx.capture(query, fresh=False)
        window_title = shot.metadata.get("window_title", "") if shot else ""
        cands: List[Candidate] = []
        for n in selected:
            label = n.name or n.value or n.role
            score = exact_match_score(target, label)
            if query.role_hint and normalize_role(n.role) != normalize_role(query.role_hint):
                score *= 0.6
            if not n.state.is_actionable():
                score *= 0.5
            cands.append(Candidate(
                id="ax-%s" % n.id, label=label, text=label, role=normalize_role(n.role),
                bbox=n.bbox, point=None, score=clamp(score),
                state=n.state, affordances=list(n.actions) or ["click"],
                source_channel=self.name,
                provenance={
                    "platform_raw": n.platform_raw, "completeness": n.completeness,
                    "source": n.source, "tree_nodes": len(nodes),
                    "truncated": truncated, "window_title": window_title,
                },
            ))
        cands.sort(key=lambda c: c.score, reverse=True)
        strong = [c for c in cands if c.score >= self.min_candidate_score]
        warnings: List[str] = []
        if truncated:
            warnings.append("a11y 节点超过 %d，已裁剪；建议 skeleton/compact 下钻" % self.max_elements)
        if not strong:
            warnings.append("a11y 仅有弱匹配，保留 top3 供 SoM / 重试使用")
            cands = cands[:3]
        else:
            cands = strong
        completeness = min((n.completeness for n in nodes), default=1.0)
        if completeness < 0.5:
            warnings.append("a11y 完整度低（%.2f）：该应用应降权树通道" % completeness)

        # ref 绑定快照：UI 变化后旧 ref 一律 STALE_REF
        if ctx.snapshots is not None and cands:
            ctx.snapshots.put(nodes, screen_id=query.screen_id, app_id=query.app_id,
                              window_title=window_title, candidates=cands)
        return ObserveResult(candidates=cands, latency_ms=now_ms() - t0,
                             warnings=warnings,
                             raw={"tree_nodes": len(nodes), "candidates": len(cands)})

    def score(self, candidate: Candidate, query: GroundingQuery) -> float:
        s = exact_match_score(query.text_hint or query.instruction,
                              candidate.label or candidate.text)
        if query.role_hint and normalize_role(candidate.role) != normalize_role(query.role_hint):
            s *= 0.6
        return clamp(s)

    def verification_for(self, result: GroundingResult,
                         ctx: GroundingContext) -> VerifySpec:
        return VerifySpec(
            expect={"state_changed": True, "visual_diff": True},
            hint="重新取一次 a11y 快照，比对值 / 选中态 / 窗口标题；弱证据判 UNVERIFIED",
            prefer_channel=self.name,
        )
