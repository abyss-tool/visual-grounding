# -*- coding: utf-8 -*-
"""L3 / L4：模型兜底通道（只在结构化通道全部失败后才轮到）。

* SoMChannel：把前面通道累积的候选编号，模型只输出 mark_id（离散分类，比坐标回归稳），
  代码查表得坐标；限制标注密度、裁剪活动区域，避免整屏几百个标号让截图不可读。
* CoordinateChannel：端到端 VLM 直接输出 0..1000 归一化点，统一缩放回屏幕；
  模型输出必须经 schema 校验，越界/非数字一律判 INVALID_OUTPUT 而不是崩溃。
* 模型一律经 LLMClient 适配器接入：本地 sidecar 优先、云端显式开启；
  重模型与主进程隔离，插件不共享全局状态。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..base import GroundingContext, PerceptionChannel
from ..registry import register_channel
from ..types import (
    ActionType, Candidate, ChannelCapabilities, CostTier, ElementState,
    GroundingQuery, GroundingResult, LLMResponse, ObserveResult, Point,
    VerifySpec, now_ms,
)
from ..utils import clamp, parse_mark_id, parse_point_1000, safe_json


def _client(ctx: GroundingContext) -> Tuple[Optional[Any], str]:
    if ctx.effective is not None and not ctx.effective.allow_llm:
        return None, "allow_llm=false（纯确定性 / 离线模式）"
    client = ctx.llm_client
    if client is None:
        return None, "未注入 LLMClient（本地 sidecar 或 OpenAI 兼容端点）"
    try:
        ok, why = client.available()
    except Exception as exc:
        return None, "LLMClient 自检异常: %s" % exc
    return (client, "") if ok else (None, why)


def _call(ctx: GroundingContext, client: Any, channel: str, prompt: str,
          images: Optional[List[Any]] = None, expect_json: bool = True,
          timeout_ms: Optional[int] = None) -> LLMResponse:
    resp = client.complete(prompt, images=images, expect_json=expect_json,
                           timeout_ms=timeout_ms)
    if ctx.telemetry is not None:
        ctx.telemetry.on_llm_call(channel, resp.model, resp.input_tokens,
                                  resp.output_tokens, resp.latency_ms)
    return resp


def _render_marks(shot: Any, marks: List[Dict[str, Any]]) -> Any:
    """零 ML 的 Set-of-Marks 标注；PIL 不可用时退化为「原图 + 文本编号索引」。"""
    try:
        import io
        from PIL import Image, ImageDraw
        if isinstance(shot.data, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(shot.data))).convert("RGB")
        elif hasattr(shot.data, "convert"):
            img = shot.data.convert("RGB")
        else:
            return shot.data
        draw = ImageDraw.Draw(img)
        for m in marks:
            x, y, w, h = m["bbox"]
            draw.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=2)
            draw.rectangle([x, y, x + 18, y + 14], fill=(255, 40, 40))
            draw.text((x + 2, y), str(m["id"]), fill=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return shot.data if shot else None


@register_channel(
    "som",
    capabilities=ChannelCapabilities(
        platforms=["*"], actions=list(ActionType), cost_tier=CostTier.LOCAL_MODEL,
        needs_llm=True, supports_ref=False, supports_native_action=False,
        version="0.1.0"),
)
class SoMChannel(PerceptionChannel):
    name = "som"
    version = "0.1.0"

    def __init__(self, max_marks: int = 60, default_confidence: float = 0.75,
                 **kwargs: Any):
        super().__init__(kwargs)
        self.max_marks = max_marks
        self.default_confidence = default_confidence

    def available(self, ctx: GroundingContext):
        client, why = _client(ctx)
        if client is None:
            return False, why
        return True, ""

    def observe(self, query: GroundingQuery, ctx: GroundingContext) -> ObserveResult:
        t0 = now_ms()
        client, why = _client(ctx)
        if client is None:
            return ObserveResult(candidates=[], warnings=[why])

        pool = [c for c in ctx.candidate_pool if c.center() is not None
                and c.source_channel not in ("som", "coordinate")]
        if query.region is not None:
            pool = [c for c in pool if c.bbox is None or c.bbox.intersects_region(query.region)]
        pool.sort(key=lambda c: c.score, reverse=True)
        pool = pool[: self.max_marks]
        if not pool:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["候选池为空：SoM 依赖前序通道证据，直接走 L4 坐标模型"])

        marks: List[Dict[str, Any]] = []
        lines: List[str] = []
        for i, c in enumerate(pool, start=1):
            b = c.bbox
            box = b.as_tuple() if b is not None else (c.center().x - 10, c.center().y - 10, 20, 20)
            marks.append({"id": i, "bbox": box})
            lines.append("[%d] %s (%s)" % (i, c.label or c.text or c.role,
                                           c.source_channel))
        shot = ctx.capture(query, fresh=False)
        image = _render_marks(shot, marks) if shot is not None else None
        prompt = ("截图上已用编号标注可交互元素。候选索引：\n%s\n\n"
                  "目标：%s\n请只输出 JSON：{\"mark_id\": <编号>, \"confidence\": <0~1>}。"
                  "不要输出坐标，不要解释。" % ("\n".join(lines), query.instruction))
        try:
            resp = _call(ctx, client, self.name, prompt,
                         images=[image] if image is not None else None,
                         expect_json=True,
                         timeout_ms=ctx.effective.timeout(self.name) if ctx.effective else None)
        except Exception as exc:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["选号模型调用失败: %s" % exc])
        mark = parse_mark_id(resp.text, len(pool))
        if mark is None:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0, llm_calls=1,
                                 warnings=["模型输出非数字/越界，判 INVALID_OUTPUT"],
                                 raw={"model": resp.model})
        data = safe_json(resp.text) if isinstance(safe_json(resp.text), dict) else {}
        conf = clamp(float(data.get("confidence", self.default_confidence))) \
            if isinstance(data, dict) else self.default_confidence
        chosen = pool[mark - 1].clone(
            source_channel=self.name, score=max(conf, 0.5),
            provenance=dict(pool[mark - 1].provenance,
                            som_mark_id=mark, model=resp.model,
                            input_tokens=resp.input_tokens,
                            output_tokens=resp.output_tokens))
        return ObserveResult(candidates=[chosen], latency_ms=now_ms() - t0,
                             llm_calls=1, raw={"model": resp.model, "marks": len(pool)})

    def score(self, candidate: Candidate, query: GroundingQuery) -> float:
        return clamp(candidate.score)   # 模型自报置信度，仅作门限

    def verification_for(self, result: GroundingResult, ctx) -> VerifySpec:
        return VerifySpec(expect={"visual_diff": True},
                          hint="截图差分 + 模型复检；弱证据判 UNVERIFIED",
                          prefer_channel=self.name)


@register_channel(
    "coordinate",
    capabilities=ChannelCapabilities(
        platforms=["*"], actions=list(ActionType), cost_tier=CostTier.LOCAL_MODEL,
        needs_llm=True, supports_ref=False, supports_native_action=False,
        version="0.1.0"),
)
class CoordinateChannel(PerceptionChannel):
    name = "coordinate"
    version = "0.1.0"

    def __init__(self, default_confidence: float = 0.70,
                 normalized_grid: int = 1000, **kwargs: Any):
        super().__init__(kwargs)
        self.default_confidence = default_confidence
        self.normalized_grid = normalized_grid

    def available(self, ctx: GroundingContext):
        client, why = _client(ctx)
        if client is None:
            return False, why
        return True, ""

    def observe(self, query: GroundingQuery, ctx: GroundingContext) -> ObserveResult:
        t0 = now_ms()
        client, why = _client(ctx)
        if client is None:
            return ObserveResult(candidates=[], warnings=[why])
        shot = ctx.capture(query, fresh=True)
        w = shot.width or (query.screen_size[0] if query.screen_size else 0)
        h = shot.height or (query.screen_size[1] if query.screen_size else 0)
        prompt = ("屏幕尺寸 %d x %d。目标：%s\n"
                  "输出要点击的位置，使用 0..%d 归一化坐标，"
                  "只输出 JSON：{\"point\": [x, y], \"confidence\": <0~1>}。"
                  "不要输出多余文本。" % (int(w), int(h), query.instruction,
                                     self.normalized_grid))
        try:
            resp = _call(ctx, client, self.name, prompt,
                         images=[shot.data] if shot.data is not None else None,
                         expect_json=True,
                         timeout_ms=ctx.effective.timeout(self.name) if ctx.effective else None)
        except Exception as exc:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0,
                                 warnings=["坐标模型调用失败: %s" % exc])
        normalized = parse_point_1000(resp.text)
        if normalized is None or w <= 0 or h <= 0:
            return ObserveResult(candidates=[], latency_ms=now_ms() - t0, llm_calls=1,
                                 warnings=["模型输出越界 / 非数字 / 无屏幕尺寸，判 INVALID_OUTPUT"],
                                 raw={"model": resp.model})
        data = safe_json(resp.text)
        conf = self.default_confidence
        if isinstance(data, dict):
            try:
                conf = clamp(float(data.get("confidence", conf)))
            except Exception:
                conf = self.default_confidence
        point = Point.from_1000(normalized.x, normalized.y, w, h)
        cand = Candidate(
            id="vlm-point", label=query.instruction, text="", role="point",
            point=point, score=conf, state=ElementState(),
            affordances=["click"], source_channel=self.name,
            provenance={"model": resp.model, "input_tokens": resp.input_tokens,
                        "output_tokens": resp.output_tokens,
                        "normalized": [normalized.x, normalized.y],
                        "screen_size": [w, h]},
        )
        return ObserveResult(candidates=[cand], latency_ms=now_ms() - t0,
                             llm_calls=1, raw={"model": resp.model})

    def score(self, candidate: Candidate, query: GroundingQuery) -> float:
        return clamp(candidate.score)

    def verification_for(self, result: GroundingResult, ctx) -> VerifySpec:
        return VerifySpec(expect={"visual_diff": True},
                          hint="坐标点击后必须截图差分复检；弱证据判 UNVERIFIED",
                          prefer_channel=self.name)


@register_channel(
    "coordinate_cloud",
    capabilities=ChannelCapabilities(
        platforms=["*"], actions=list(ActionType), cost_tier=CostTier.CLOUD_MODEL,
        needs_llm=True, needs_network=True, supports_ref=False,
        supports_native_action=False, version="0.1.0"),
)
class CloudCoordinateChannel(CoordinateChannel):
    """云端坐标模型：默认不在链里，需 allow_cloud=True 且显式加入 channel_order。"""
    name = "coordinate_cloud"
    version = "0.1.0"
