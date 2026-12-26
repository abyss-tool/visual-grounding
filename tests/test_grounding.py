# -*- coding: utf-8 -*-
"""grounding_kit 的零第三方依赖测试：级联顺序、零 LLM 路径、模型兜底、复检证据、缓存、可插拔注册与遥测。

运行：python -m pytest -q
"""
from __future__ import annotations

import time

import pytest

from grounding_kit import (
    Action, ActionType, BBox, CallableLLMClient, CallableOcrBackend,
    CascadingGrounding, Candidate, ChannelCapabilities, ChannelRegistry, ElementNode, ErrorCode,
    GroundingConfig, GroundingError, GroundingLoop, GroundingQuery,
    GroundingStatus, InMemoryScreenSource, LayoutCache, ObserveResult,
    OcrBox, PerceptionChannel, PolicyOverride, Screenshot, SnapshotStore,
    StaticNodesAdapter, VerifyOutcome, VerifySpec, default_registry,
    register_channel,
)

SCREEN = (1280, 720)


def make_nodes():
    return [
        ElementNode(id="1", role="button", name="保存", bbox=BBox(100, 200, 80, 32), actions=["native_press"]),
        ElementNode(id="2", role="textfield", name="邮箱", bbox=BBox(100, 120, 200, 32), actions=["set_value", "click"]),
        ElementNode(id="3", role="button", name="取消", bbox=BBox(200, 200, 80, 32), actions=["native_press"]),
    ]


def fake_ocr(shot, region):
    return [OcrBox("提交订单", BBox(500, 400, 90, 28), 0.95, "l1")]


class FakeLLM:
    """记录调用次数的本地小模型替身：SoM 选号 / 坐标两种返回。"""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, images, expect_json, timeout_ms):
        self.calls += 1
        if "mark_id" in prompt:
            return {"mark_id": 1, "confidence": 0.90}
        return {"point": [880, 640], "confidence": 0.82}


def shot_source(layout_hash="stable-layout"):
    return InMemoryScreenSource(Screenshot(width=SCREEN[0], height=SCREEN[1], layout_hash=layout_hash))


def assemble(config=None, **extra):
    cfg = config or GroundingConfig(allow_llm=False).with_preset_profiles()
    kwargs = dict(config=cfg, adapter=StaticNodesAdapter(make_nodes()),
                  screen_source=shot_source(), ocr_backend=CallableOcrBackend(fake_ocr))
    kwargs.update(extra)
    return CascadingGrounding.assemble(**kwargs)


def q(text, app="demo-app"):
    return GroundingQuery("点击" + text, ActionType.CLICK, text_hint=text, screen_size=SCREEN, app_id=app)


class TestCascade:

    def test_a11y_exact_hit_is_llm_free(self):
        r = assemble().ground(q("保存"))
        assert r.status == GroundingStatus.FOUND
        assert r.source_channel == "a11y"
        assert r.llm_calls == 0
        assert r.confidence >= 0.99

    def test_ambiguous_a11y_falls_through_to_ocr_without_llm(self):
        r = assemble().ground(q("提交订单"))
        assert r.status == GroundingStatus.FOUND
        assert r.source_channel == "ocr"
        assert r.llm_calls == 0
        trace = [a.channel for a in r.channel_trace]
        assert trace.index("a11y") < trace.index("ocr")
        a11y = next(a for a in r.channel_trace if a.channel == "a11y")
        assert a11y.hit is False and a11y.reason == "ambiguous"

    def test_deterministic_failure_is_explicit_not_found(self):
        r = assemble().ground(q("齿轮", app="canvas"))
        assert r.status == GroundingStatus.NOT_FOUND
        assert r.llm_calls == 0
        assert r.error is not None
        assert r.point is None, "失败时不得给出可点击坐标（不瞎点）"

    def test_model_channels_are_trimmed_when_llm_disabled(self):
        cfg = GroundingConfig(allow_llm=False).with_preset_profiles()
        cfg.app_overrides["design_canvas"] = PolicyOverride(
            channel_order=["a11y", "ocr", "som", "coordinate"], note="画布类应用跳过 a11y/OCR")
        g = assemble(config=cfg, adapter=StaticNodesAdapter([]))
        r = g.ground(q("齿轮", app="design_canvas"))
        assert r.status == GroundingStatus.NOT_FOUND and r.llm_calls == 0
        tried = {a.channel for a in r.channel_trace}
        assert "a11y" in tried and "ocr" in tried
        assert not {"som", "coordinate"} & tried, "allow_llm=False 时模型通道不得进入链"

    def test_coordinate_model_is_last_resort_and_counted(self):
        llm = FakeLLM()
        cfg = GroundingConfig(allow_llm=True, allow_cloud=False,
                              channel_order=["a11y", "ocr", "som", "coordinate"])
        g = assemble(config=cfg, adapter=StaticNodesAdapter([]),
                     llm_client=CallableLLMClient(llm, model="fake-local-vlm"))
        r = g.ground(q("齿轮", app="canvas"))
        assert r.status == GroundingStatus.FOUND
        assert r.source_channel == "coordinate"
        assert r.llm_calls == 1 and llm.calls == 1
        # 模型返回 0..1000 归一化坐标，结果已换算到屏幕像素空间
        assert 0 <= r.point.x <= SCREEN[0] and 0 <= r.point.y <= SCREEN[1]

    def test_a11y_hit_never_touches_the_model_even_when_enabled(self):
        llm = FakeLLM()
        cfg = GroundingConfig(allow_llm=True, allow_cloud=False,
                              channel_order=["a11y", "ocr", "som", "coordinate"])
        g = assemble(config=cfg, llm_client=CallableLLMClient(llm, model="fake-local-vlm"))
        r = g.ground(q("保存"))
        assert r.source_channel == "a11y" and llm_calls_total(g) == 0 and llm.calls == 0

    def test_telemetry_reports_llm_free_rates(self):
        g = assemble()
        g.ground(q("保存"))
        g.ground(q("提交订单"))
        report = g.telemetry_report()
        assert report["llm_free_rate_grounding"] == 1.0
        assert report["actions"]["total"] == 2
        assert report["actions"]["llm_calls_total"] == 0
        assert report["target_llm_free_rate"] == 0.8


def llm_calls_total(g):
    return g.telemetry_report()["actions"]["llm_calls_total"]


class TestVerify:

    def test_verify_without_expectations_is_unverified(self):
        g = assemble()
        r = g.ground(q("保存"))
        vr = g.verify(r, q("保存"))
        assert vr.outcome == VerifyOutcome.UNVERIFIED, "无验证线索时必须如实判 UNVERIFIED，不冒充成功"

    def test_text_that_was_already_present_is_not_evidence(self):
        g = assemble()
        query = q("保存")
        r = g.ground(query)
        # 「保存」执行前就在节点树里（before.text 有记录）：恒真条件不能当成功证据
        r.verify_spec = VerifySpec(expect={"text_appears": ["保存"]})
        vr = g.verify(r, query)
        assert vr.outcome == VerifyOutcome.UNVERIFIED
        assert "text_appears" not in vr.evidence

    def test_newly_appeared_text_confirms(self):
        g = assemble()
        query = q("保存")
        r = g.ground(query)
        # before.text 只记录了节点文本（保存 / 邮箱 / 取消），OCR 在复检时才看到「提交订单」→ 新出现
        r.verify_spec = VerifySpec(expect={"text_appears": ["提交订单"]})
        vr = g.verify(r, query)
        assert vr.outcome == VerifyOutcome.CONFIRMED
        assert vr.evidence.get("text_appears") is True

    def test_unexpected_marker_redirects_to_replanning(self):
        def payment_ocr(shot, region):
            return [OcrBox("支付失败", BBox(500, 400, 90, 28), 0.95, "l1")]
        g = assemble(ocr_backend=CallableOcrBackend(payment_ocr))
        query = q("保存")
        r = g.ground(query)
        r.verify_spec = VerifySpec(expect={"text_appears": ["支付失败"]})
        vr = g.verify(r, query)
        assert vr.outcome == VerifyOutcome.CHANGED_UNEXPECTEDLY

    def test_visual_diff_detects_layout_change(self):
        g = assemble(screen_source=shot_source("h1"))
        query = q("保存")
        r = g.ground(query)
        g.ctx.screen_source = shot_source("h2")  # 执行后布局变化
        r.candidate.provenance["before"]["layout_hash"] = "h1"
        r.verify_spec = VerifySpec(expect={"visual_diff": True})
        vr = g.verify(r, query)
        assert vr.outcome == VerifyOutcome.CONFIRMED


class TestLoop:

    def test_step_returns_a_decision_and_a_verify_record(self):
        g = assemble()
        loop = GroundingLoop(g, confirm_callback=lambda text, res: True)
        rec = loop.step(q("保存"), action=Action(op="click", trace_id=""))
        # 静态页面：复检拿不到变化证据 → UNVERIFIED → 重新观察而不是直接判成功
        assert rec.decision in ("continue", "replan", "re_observe", "escalate_or_human", "aborted_by_confirmation")
        assert rec.verify_result.outcome == VerifyOutcome.UNVERIFIED
        assert rec.verify_result is not None
        assert rec.llm_calls == 0

    def test_sensitive_action_is_aborted_when_confirmation_declines(self):
        query = GroundingQuery("点击保存", ActionType.CLICK, text_hint="保存", screen_size=SCREEN,
                               app_id="demo-app", metadata={"sensitive": True})
        loop = GroundingLoop(assemble(), confirm_callback=lambda text, res: False)
        rec = loop.step(query)
        assert rec.decision == "aborted_by_confirmation"

    def test_failed_grounding_escalates_instead_of_clicking(self):
        loop = GroundingLoop(assemble())
        rec = loop.step(q("齿轮", app="canvas"))
        assert rec.decision in ("escalate_or_human", "select_from_alternatives")
        assert rec.action_outcome is None


class TestCache:

    def test_snapshot_store_refs_and_staleness(self):
        store = SnapshotStore(ttl_seconds=60)
        nodes = make_nodes()
        cands = [Candidate(id="1", label="保存", text="保存", role="button", bbox=nodes[0].bbox, score=1.0)]
        rec = store.put(nodes, app_id="demo-app", candidates=cands)
        ref = cands[0].ref
        assert ref.startswith("@" + rec.snapshot_id)
        cand, stale = store.resolve(ref)
        assert cand is cands[0] and stale is False
        assert store.is_stale(ref, nodes) is False
        assert store.is_stale(ref, [nodes[0]]) is True, "树结构变化后引用必须判为过期"
        assert store.resolve("@missing:e0") == (None, True)
        store.invalidate()
        assert store.get(rec.snapshot_id) is None

    def test_snapshot_store_bounds_history(self):
        store = SnapshotStore(max_snapshots=2)
        ids = [store.put(make_nodes()).snapshot_id for _ in range(3)]
        assert store.get(ids[0]) is None and store.get(ids[2]) is not None

    def test_layout_cache_roundtrip_and_expiry(self):
        cache = LayoutCache(ttl_seconds=0.05)
        nodes = make_nodes()
        key = LayoutCache.key(q("保存"), nodes, None)
        assert cache.get(key) is None
        cache.put(key, [])
        assert cache.get(key) == []
        time.sleep(0.08)
        assert cache.get(key) is None, "超过 TTL 的布局缓存必须失效"
        cache.put(key, [])
        cache.invalidate()
        assert cache.get(key) is None


class TestRegistry:

    def test_register_channel_and_instantiate(self):
        @register_channel("pytest_lookup", replace=True, capabilities=ChannelCapabilities(
            platforms=["*"], needs_llm=False, supports_ref=False, version="1.0.0"))
        class LookupChannel(PerceptionChannel):
            name = "pytest_lookup"
            version = "1.0.0"

            def available(self, ctx):
                return True, ""

            def observe(self, query, ctx):
                return ObserveResult(candidates=[])

            def score(self, candidate, query):
                return 1.0

        reg = default_registry()
        assert "pytest_lookup" in reg.names()
        assert reg.create("pytest_lookup").name == "pytest_lookup"
        assert reg.capabilities("pytest_lookup").needs_llm is False

    def test_unknown_channel_raises(self):
        with pytest.raises(Exception):
            ChannelRegistry().create("does_not_exist")


class TestTypes:

    def test_bbox_geometry(self):
        b = BBox(10, 20, 100, 50)
        assert (b.x, b.y, b.w, b.h) == (10, 20, 100, 50)
        assert (b.center().x, b.center().y) == (60.0, 45.0)
        assert b.contains(b.center()) and not b.contains(type(b.center())(200, 200))
        assert b.iou(BBox(10, 20, 100, 50)) == pytest.approx(1.0)

    def test_grounding_error_is_structured(self):
        e = GroundingError(code=ErrorCode.BUDGET_EXHAUSTED, message="x", suggestion="y")
        assert e.code == ErrorCode.BUDGET_EXHAUSTED and e.suggestion == "y"
