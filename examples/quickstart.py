# -*- coding: utf-8 -*-
"""零第三方依赖的快速上手示例。

演示四个场景：
1) a11y 精确命中，零 LLM；
2) a11y 弱匹配 → OCR 命中，仍然零 LLM；
3) 所有结构化通道失败 + allow_llm=False → 明确 NOT_FOUND（不瞎点、数据不出端）；
4) 开启模型 → SoM 无候选 → 坐标模型兜底，llm_calls=1。

运行：python examples/quickstart.py
"""
from __future__ import annotations

import json

from grounding_kit import (
    Action, ActionType, BBox, CallableLLMClient, CallableOcrBackend,
    CascadingGrounding, ElementNode, GroundingConfig, GroundingLoop,
    GroundingQuery, InMemoryScreenSource, OcrBox, Screenshot,
    StaticNodesAdapter,
)

SCREEN = (1280, 720)


def make_nodes():
    return [
        ElementNode(id="1", role="button", name="保存",
                    bbox=BBox(100, 200, 80, 32), actions=["native_press"]),
        ElementNode(id="2", role="textfield", name="邮箱",
                    bbox=BBox(100, 120, 200, 32), actions=["set_value", "click"]),
        ElementNode(id="3", role="button", name="取消",
                    bbox=BBox(200, 200, 80, 32), actions=["native_press"]),
    ]


def fake_ocr(shot, region):
    """模拟 OCR 引擎：只返回画布里画出来的文字框。"""
    return [OcrBox("提交订单", BBox(500, 400, 90, 28), 0.95, "l1")]


def fake_llm(prompt, images, expect_json, timeout_ms):
    """模拟本地小模型：SoM 选号返回 mark_id，坐标模式返回 0..1000 归一化点。"""
    if "mark_id" in prompt:
        return {"mark_id": 1, "confidence": 0.90}
    return {"point": [880, 640], "confidence": 0.82}


def shot_source():
    return InMemoryScreenSource(
        Screenshot(width=SCREEN[0], height=SCREEN[1], layout_hash="stable-layout"))


def show(title, result):
    print("[%s] status=%s channel=%s llm_calls=%d confidence=%.2f" % (
        title, result.status.value, result.source_channel or "-",
        result.llm_calls, result.confidence))
    if result.error:
        print("        error=%s suggestion=%s" % (result.error.code.value,
                                                  result.error.suggestion))
    print("        trace=%s" % json.dumps(
        [a.as_dict() for a in result.channel_trace], ensure_ascii=False))


def main():
    # ---------- 纯确定性模式：allow_llm=False，整条链只有零模型通道 ----------
    cfg = GroundingConfig(allow_llm=False).with_preset_profiles()
    g = CascadingGrounding.assemble(
        config=cfg,
        adapter=StaticNodesAdapter(make_nodes()),
        screen_source=shot_source(),
        ocr_backend=CallableOcrBackend(fake_ocr),
    )

    q1 = GroundingQuery("点击保存按钮", ActionType.CLICK, text_hint="保存",
                        screen_size=SCREEN, app_id="demo-app")
    r1 = g.ground(q1)
    show("1 a11y 命中", r1)

    q2 = GroundingQuery("点击提交订单", ActionType.CLICK, text_hint="提交订单",
                        screen_size=SCREEN, app_id="demo-app")
    r2 = g.ground(q2)
    show("2 OCR 命中", r2)

    q3 = GroundingQuery("点击右下角齿轮图标", ActionType.CLICK,
                        text_hint="齿轮", screen_size=SCREEN, app_id="canvas")
    r3 = g.ground(q3)
    show("3 纯确定性失败", r3)

    # ---------- 闭环：执行后 fresh 复检，弱证据如实判 UNVERIFIED ----------
    loop = GroundingLoop(g, confirm_callback=lambda text, res: True)
    rec = loop.step(q1, action=Action(op="click", trace_id=""))
    print("[闭环] decision=%s verify=%s（截图未变化 → 弱证据不冒充成功）" % (
        rec.decision, rec.verify_result.outcome.value if rec.verify_result else "-"))

    # ---------- 开启模型：只在结构化通道全失败后才轮到 VLM ----------
    cfg2 = GroundingConfig(
        allow_llm=True, allow_cloud=False,
        channel_order=["a11y", "ocr", "som", "coordinate"],
    )
    g2 = CascadingGrounding.assemble(
        config=cfg2,
        adapter=StaticNodesAdapter([]),          # 无 a11y 节点
        screen_source=shot_source(),
        ocr_backend=CallableOcrBackend(fake_ocr),
        llm_client=CallableLLMClient(fake_llm, model="fake-local-vlm"),
    )
    q4 = GroundingQuery("点击右下角齿轮图标", ActionType.CLICK,
                        text_hint="齿轮", screen_size=SCREEN, app_id="canvas")
    r4 = g2.ground(q4)
    show("4 坐标模型兜底", r4)
    if r4.point:
        print("        point=%s" % (r4.point.as_tuple(),))

    # ---------- 遥测：主口径免 LLM 率 ----------
    print("\n[遥测·纯确定性模式]")
    print(json.dumps(g.telemetry_report(), ensure_ascii=False, indent=2))
    print("\n[遥测·开启模型] llm_free_rate_grounding =",
          g2.telemetry_report()["llm_free_rate_grounding"])


if __name__ == "__main__":
    main()
