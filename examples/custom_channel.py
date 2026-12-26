# -*- coding: utf-8 -*-
"""演示可插拔性：注册自定义通道、按应用覆盖路由、离线模式裁剪模型通道。

第三方插件也可以不 import 本示例，而是通过 entry point 发现：

    [project.entry-points."grounding_kit.channels"]
    dict_lookup = "my_package.channels:DictLookupChannel"

然后 ChannelRegistry().load_entry_points() 自动登记。
"""
from __future__ import annotations

from grounding_kit import (
    BBox, Candidate, CascadingGrounding, ChannelCapabilities,
    GroundingConfig, GroundingQuery, InMemoryScreenSource, ObserveResult,
    PerceptionChannel, PolicyOverride, Screenshot, StaticNodesAdapter,
    register_channel,
)


@register_channel(
    "dict_lookup",
    capabilities=ChannelCapabilities(platforms=["*"], needs_llm=False,
                                     supports_ref=False, version="1.0.0"),
    replace=True,
)
class DictLookupChannel(PerceptionChannel):
    """示例通道：从注入的字典里按 text_hint 查坐标（可换成任何私有检测服务）。"""
    name = "dict_lookup"
    version = "1.0.0"

    def __init__(self, table=None, **kwargs):
        super().__init__(kwargs)
        self.table = table or self.options.get("table") or {}

    def available(self, ctx):
        return (True, "") if self.table else (False, "未注入查表数据")

    def observe(self, query, ctx):
        hit = self.table.get(query.text_hint or query.instruction)
        if not hit:
            return ObserveResult(candidates=[])       # 无候选返回空列表，由级联升级
        x, y, w, h = hit
        return ObserveResult(candidates=[Candidate(
            id="dict-%s" % (query.text_hint or "q"), label=query.text_hint or "",
            text=query.text_hint or "", role="button",
            bbox=BBox(x, y, w, h), score=1.0,
            source_channel=self.name,
            provenance={"source": "private_lookup_table"},
        )])

    def score(self, candidate, query):
        return 1.0


def main():
    cfg = GroundingConfig(allow_llm=False).with_preset_profiles()
    cfg.channel_order = ["dict_lookup", "a11y", "ocr", "som", "coordinate"]
    cfg.channel_options["dict_lookup"] = {"table": {"导出报表": (900, 80, 100, 30)}}
    # 应用级覆盖：对自绘画布应用直接跳到视觉通道（本示例离线模式下等效于不调模型）
    cfg.app_overrides["design_canvas"] = PolicyOverride(
        channel_order=["dict_lookup", "som", "coordinate"],
        note="画布类应用跳过必然失败的 a11y/OCR")

    g = CascadingGrounding.assemble(
        config=cfg,
        adapter=StaticNodesAdapter([]),
        screen_source=InMemoryScreenSource(
            Screenshot(width=1440, height=900, layout_hash="h1")),
    )
    q = GroundingQuery("点击导出报表", text_hint="导出报表",
                       screen_size=(1440, 900), app_id="design_canvas")
    r = g.ground(q)
    print("status=%s channel=%s llm_calls=%d point=%s" % (
        r.status.value, r.source_channel, r.llm_calls,
        r.point.as_tuple() if r.point else None))
    print("链中模型通道被 allow_llm=False 裁剪：",
          [a.channel for a in r.channel_trace])


if __name__ == "__main__":
    main()
