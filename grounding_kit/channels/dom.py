# -*- coding: utf-8 -*-
"""L1'：浏览器 CDP / DOM 通道。

Chrome 常把网页元素摊平成 AXGroup，此时把本通道提到 a11y 之前
（见 GroundingConfig.app_overrides["chrome"]）。零 LLM，坐标来自 DOM.getBoxModel。
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..base import GroundingContext
from ..registry import register_channel
from ..types import (
    ActionType, BBox, Candidate, ChannelCapabilities, CostTier, ElementState,
    GroundingQuery, ObserveResult, VerifySpec, now_ms,
)
from ..utils import clamp
from .a11y import A11yChannel


def _cdp(ctx: GroundingContext, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
    client = ctx.cdp_client
    if client is None:
        raise RuntimeError("未注入 CDP 客户端")
    if hasattr(client, "call"):
        return client.call(method, params) or {}
    if callable(client):
        return client(method, **params) or {}
    raise RuntimeError("CDP 客户端需实现 call(method, params) 或为可调用对象")


@register_channel(
    "dom",
    capabilities=ChannelCapabilities(
        platforms=["web", "chrome", "chromium", "*"], actions=list(ActionType),
        cost_tier=CostTier.FREE, needs_llm=False, supports_ref=True,
        supports_native_action=False, version="0.1.0"),
)
class DomChannel(A11yChannel):
    name = "dom"
    version = "0.1.0"

    def available(self, ctx: GroundingContext):
        if ctx.cdp_client is None:
            return False, "未注入 CDP 客户端（浏览器场景可把 dom 提前）"
        return True, ""

    def observe(self, query: GroundingQuery, ctx: GroundingContext) -> ObserveResult:
        t0 = now_ms()
        try:
            tree = _cdp(ctx, "Accessibility.getFullAXTree", {"depth": -1})
            raw_nodes = tree.get("nodes", []) or []
        except Exception as exc:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["CDP 调用失败: %s" % exc])

        target = query.text_hint or query.instruction
        cands: List[Candidate] = []
        interactive = {"button", "link", "textbox", "checkbox", "radio", "menuitem",
                       "combobox", "tab", "option", "switch", "slider"}
        for node in raw_nodes:
            role = str(((node.get("role") or {}).get("value") or "")).lower()
            name = str(((node.get("name") or {}).get("value") or ""))
            if role not in interactive and not name:
                continue
            backend_id = node.get("backendDOMNodeId")
            bbox = None
            if backend_id is not None:
                try:
                    box = _cdp(ctx, "DOM.getBoxModel", {"backendNodeId": backend_id})
                    content = (box.get("model") or {}).get("content", []) or []
                    xs, ys = content[0::2], content[1::2]
                    if xs and ys:
                        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                        bbox = BBox(x1, y1, x2 - x1, y2 - y1)
                except Exception:
                    bbox = None
            if bbox is None:
                continue
            from ..utils import exact_match_score
            s = exact_match_score(target, name)
            if query.role_hint and query.role_hint.lower() not in role:
                s *= 0.6
            state = ElementState(enabled=not node.get("disabled", False),
                                 offscreen=bool(node.get("hidden", False)))
            cands.append(Candidate(
                id="dom-%s" % node.get("nodeId", len(cands)), label=name or role,
                text=name, role=role, bbox=bbox, score=clamp(s), state=state,
                affordances=["click"], source_channel=self.name,
                provenance={"backendDOMNodeId": backend_id, "ax_role": role},
            ))
        cands.sort(key=lambda c: c.score, reverse=True)
        if ctx.snapshots is not None and cands:
            ctx.snapshots.put([], screen_id=query.screen_id, app_id=query.app_id,
                              window_title="cdp-dom", candidates=cands[: self.max_elements])
        return ObserveResult(candidates=cands[: self.max_elements],
                             latency_ms=now_ms() - t0,
                             raw={"ax_nodes": len(raw_nodes), "candidates": len(cands)})

    def verification_for(self, result, ctx) -> VerifySpec:
        return VerifySpec(expect={"state_changed": True, "visual_diff": True},
                          hint="比对 DOM 文本 / URL / 标题变化", prefer_channel=self.name)
