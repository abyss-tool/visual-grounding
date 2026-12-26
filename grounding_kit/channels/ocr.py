# -*- coding: utf-8 -*-
"""L2：OCR 文本框定位通道（默认零 LLM）。

消歧三档：
1) 唯一精确匹配 → 直接返回，零 LLM；
2) 多匹配 → 先用空间/序号规则消歧（region、第一个/最后一个/最右）；
3) 仍歧义 → 才把编号列表交给小模型选 ID（SoM 思路），这次调用计入 llm_calls。

OCR 框常与可点击区域不重合：支持居中、向左扩展、吸附最近 a11y 节点三种锚点策略；
跨源合并只在支持同一目标假设时进行（文本高度相似且框重合）。
"""
from __future__ import annotations

from typing import Any, List

from ..base import GroundingContext, PerceptionChannel
from ..registry import register_channel
from ..types import (
    ActionType, BBox, Candidate, ChannelCapabilities, CostTier, ElementState,
    GroundingQuery, GroundingResult, LLMResponse, ObserveResult, OcrBox,
    Point, VerifySpec, now_ms,
)
from ..utils import (clamp, ordinal_hint, parse_mark_id, spatial_rank,
                     text_similarity)


@register_channel(
    "ocr",
    capabilities=ChannelCapabilities(
        platforms=["*"], actions=list(ActionType), cost_tier=CostTier.FREE,
        needs_llm=False, supports_ref=False, supports_native_action=False,
        version="0.1.0"),
)
class OcrChannel(PerceptionChannel):
    name = "ocr"
    version = "0.1.0"

    def __init__(self, min_recognition: float = 0.60,
                 min_text_similarity: float = 0.80, anchor: str = "center",
                 expand_left_px: float = 24.0, disambiguate_with_llm: bool = True,
                 max_marks: int = 60, **kwargs: Any):
        super().__init__(kwargs)
        self.min_recognition = min_recognition
        self.min_text_similarity = min_text_similarity
        self.anchor = anchor                  # center | expand_left | snap_a11y
        self.expand_left_px = expand_left_px
        self.disambiguate_with_llm = disambiguate_with_llm
        self.max_marks = max_marks

    def available(self, ctx: GroundingContext):
        if ctx.ocr_backend is None:
            return False, "未注入 OCR 后端（可选依赖 ocr-tesseract / ocr-paddle / ocr-easyocr）"
        try:
            ok, why = ctx.ocr_backend.available()
        except Exception as exc:
            return False, "OCR 后端自检异常: %s" % exc
        return ok, why

    def observe(self, query: GroundingQuery, ctx: GroundingContext) -> ObserveResult:
        t0 = now_ms()
        eff = ctx.effective
        shot = ctx.capture(query, fresh=False)
        try:
            boxes: List[OcrBox] = list(ctx.ocr_backend.detect(shot, query.region) or [])
        except Exception as exc:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["OCR 检测异常: %s" % exc])

        target = query.text_hint or query.instruction
        min_rec = self.min_recognition
        min_sim = self.min_text_similarity
        if eff is not None:
            min_rec = eff.threshold("ocr_min_recognition")
            min_sim = eff.threshold("ocr_min_text_similarity")

        cands: List[Candidate] = []
        for b in boxes:
            if b.score < min_rec:
                continue
            sim = text_similarity(target, b.text)
            if sim < min_sim:
                continue
            pt = self._click_point(b.bbox, b.text, ctx)
            cands.append(Candidate(
                id="ocr-%s" % (b.line_id or len(cands)), label=b.text, text=b.text,
                role="text", bbox=b.bbox, point=pt,
                score=clamp(0.4 * b.score + 0.6 * sim),
                state=ElementState(), affordances=["click"],
                source_channel=self.name,
                provenance={"ocr_score": round(b.score, 4),
                            "text_similarity": round(sim, 4),
                            "anchor": self.anchor, "line_id": b.line_id},
            ))
        if not cands:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["OCR 无满足识别分/相似度门限的文本框"])

        # 唯一匹配（精确或显著领先）→ 零 LLM 短路
        cands.sort(key=lambda c: c.score, reverse=True)
        if len(cands) == 1 or (cands[0].score - cands[1].score) >= 0.15:
            return ObserveResult(candidates=[cands[0]], latency_ms=now_ms() - t0,
                                 raw={"boxes": len(boxes), "matched": 1})

        # 空间 / 序号规则消歧
        hint = ordinal_hint(query.instruction)
        ranked = spatial_rank(cands[: self.max_marks], hint) if hint else cands[: self.max_marks]
        if hint:
            return ObserveResult(candidates=[ranked[0]], latency_ms=now_ms() - t0,
                                 raw={"disambiguation": "spatial_rule", "hint": hint})

        # 仍歧义 → 小模型在候选 ID 上做分类（把回归变分类）
        client = ctx.selector()
        allow_llm = eff.allow_llm if eff is not None else True
        if self.disambiguate_with_llm and allow_llm and client is not None:
            try:
                ok, _ = client.available()
            except Exception:
                ok, _ = False, "客户端自检异常"
            if ok:
                index = "\n".join("[%d] %s @ (%d,%d)" % (
                    i + 1, c.text, int(c.center().x), int(c.center().y))
                    for i, c in enumerate(ranked) if c.center())
                prompt = ("界面 OCR 候选如下：\n%s\n\n目标：%s\n"
                          "只输出 JSON：{\"mark_id\": <编号>}。不要输出坐标。" % (index, query.instruction))
                try:
                    resp: LLMResponse = client.complete(prompt, expect_json=True)
                    mark = parse_mark_id(resp.text, len(ranked))
                    if mark is None:
                        return ObserveResult(
                            candidates=ranked, latency_ms=now_ms() - t0,
                            llm_calls=1, warnings=["模型输出非数字/越界，判 INVALID_OUTPUT"],
                            raw={"disambiguation": "llm_invalid"})
                    chosen = ranked[mark - 1].clone(
                        score=max(ranked[mark - 1].score, 0.85),
                        provenance=dict(ranked[mark - 1].provenance,
                                        disambiguation="llm_select_id", model=resp.model))
                    return ObserveResult(candidates=[chosen], latency_ms=now_ms() - t0,
                                         llm_calls=1,
                                         raw={"disambiguation": "llm_select_id",
                                              "model": resp.model})
                except Exception as exc:
                    return ObserveResult(candidates=ranked, latency_ms=now_ms() - t0,
                                         warnings=["选号模型调用失败: %s" % exc])
        return ObserveResult(candidates=ranked, latency_ms=now_ms() - t0,
                             raw={"disambiguation": "ambiguous", "boxes": len(boxes)})

    def score(self, candidate: Candidate, query: GroundingQuery) -> float:
        sim = text_similarity(query.text_hint or query.instruction, candidate.text)
        rec = float(candidate.provenance.get("ocr_score", 1.0))
        return clamp(0.4 * rec + 0.6 * sim)

    def verification_for(self, result: GroundingResult, ctx) -> VerifySpec:
        return VerifySpec(expect={"text_appears": [], "visual_diff": True},
                          hint="OCR / 窗口文本差分与截图差分复检", prefer_channel=self.name)

    # ------------------------------------------------------------ 锚点策略
    def _click_point(self, box: BBox, text: str, ctx: GroundingContext) -> Point:
        center = box.center()
        if self.anchor == "expand_left":
            return Point(center.x - self.expand_left_px, center.y)
        if self.anchor == "snap_a11y":
            # 跨源合并只在支持同一目标假设时发生：标签高度相似且框相邻/重合
            for c in ctx.candidate_pool:
                if c.source_channel != "a11y" or c.bbox is None:
                    continue
                near = c.bbox.iou(box) > 0.2 or (
                    abs(c.bbox.center().x - center.x) < 80
                    and abs(c.bbox.center().y - center.y) < 40)
                if near and text_similarity(text, c.text) > 0.9:
                    return c.bbox.center()
        return center
