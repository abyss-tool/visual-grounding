# -*- coding: utf-8 -*-
"""级联 Grounding 核心：按成本从低到高自动选择感知通道。

默认链（可配置、可裁剪、可热切换）::

    L0 热键 / 返回 / 等待         → 无需 grounding，直执
    L1 a11y 精确查询（零 LLM）    → 命中即短路，约大部分动作在此结束
    L1' dom / CDP（浏览器）        → Chrome 摊平 AXGroup 时提前
    L2 ocr 文本框定位（零 LLM）   → 规则消歧；必要时小模型选 ID
    L3 som + 小模型选号           → 把坐标回归变成离散分类
    L4 coordinate 端到端 VLM      → 本地小模型优先、云端最后
    L5 NOT_FOUND / AMBIGUOUS      → 返回错误与建议，不瞎点

升级触发条件区分四类：未找到 / 歧义 / 不可用 / 执行后验证失败（④单独走 loop 重新观察）。
跨通道置信度不可比：只在通道内部归一，用「通道优先级 + 硬阈值」判定，不做统一 softmax。
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any, Dict, List, Optional, Tuple

from .base import (ActionExecutor, DefaultExecutor, GroundingContext, Verifier)
from .cache import LayoutCache, SnapshotStore
from .config import GroundingConfig
from .policy import CascadePolicy
from .registry import ChannelRegistry, default_registry
from .telemetry import Telemetry
from .types import (
    Action, ActionOutcome, Candidate, ChannelAttempt,
    DependencyMissing, ErrorCode, EscalationReason, GroundingError,
    GroundingQuery, GroundingResult, GroundingStatus, ObserveResult, RetryDisposition,
    ResultKind, VerifyOutcome, VerifyResult, VerifySpec, gen_trace_id, now_ms,
)
from .utils import clamp, nodes_hash, short_hash


# L3/L4 之外的自定义通道默认门限
_CUSTOM_THRESHOLD = 0.50
_THRESHOLD_KEY = {
    "a11y": "a11y_min_score",
    "dom": "dom_min_score",
    "ocr": "ocr_min_score",
    "som": "som_min_confidence",
    "coordinate": "vision_min_confidence",
}


class RuleBasedVerifier(Verifier):
    """语义差分 / 文本差分 / 视觉差分三类证据；信号弱一律 UNVERIFIED，不冒充成功。"""
    def __init__(self, telemetry: Optional[Telemetry] = None,
                 snapshots: Optional[SnapshotStore] = None):
        self.telemetry = telemetry
        self.snapshots = snapshots

    def verify(self, result: GroundingResult, spec: VerifySpec,
               ctx: GroundingContext, fresh: bool = True) -> VerifyResult:
        t0 = now_ms()
        query = getattr(ctx, "_verify_query", None)
        cand = result.candidate
        before = dict(cand.provenance.get("before", {})) if cand else {}
        evidence: Dict[str, Any] = {}
        expect = spec.expect or {}

        shot = ctx.capture(query, fresh=fresh) if query else None
        nodes = ctx.snapshot(query, fresh=fresh) if query else []
        after_hash = nodes_hash(nodes)
        after_layout = shot.layout_hash if shot else ""

        # stale ref 检测
        if cand and cand.ref and self.snapshots and nodes:
            if self.snapshots.is_stale(cand.ref, nodes):
                evidence["stale_ref"] = True
                if self.telemetry:
                    self.telemetry.on_stale_ref()

        # ① 语义差分：树结构 / 值 / 选中态
        if before.get("nodes_hash") and after_hash != before["nodes_hash"]:
            evidence["semantic_diff"] = True
        if expect.get("state_changed") or expect.get("value_equals") is not None:
            target = (cand.label or cand.text) if cand else ""
            for n in nodes:
                if target and target not in (n.name or n.value or ""):
                    continue
                if expect.get("state_changed") and n.state.as_dict() != before.get("state", {}):
                    evidence["state_changed"] = True
                if expect.get("value_equals") is not None and str(n.value) == str(expect["value_equals"]):
                    evidence["value_equals"] = True
                break

        # ② 文本差分：优先 OCR 后端，否则退到节点文本
        texts: List[str] = []
        if ctx.ocr_backend is not None and shot is not None:
            try:
                texts = [b.text for b in ctx.ocr_backend.detect(shot, query.region if query else None)]
            except Exception:
                texts = []
        if not texts:
            texts = [n.name for n in nodes if n.name] + [n.value for n in nodes if n.value]
        joined = " ".join(texts)
        before_text = " ".join(before.get("text", []) or [])
        for t in expect.get("text_appears", []) or []:
            # 执行前就已存在的文本不能证明动作生效（静态页面会恒真），要求「新出现」
            if t and t in joined and t not in before_text:
                evidence["text_appears"] = True
        for t in expect.get("text_disappears", []) or []:
            if t and t not in joined and t in " ".join(before.get("text", [])):
                evidence["text_disappears"] = True

        # ③ 视觉差分：只有布局真的变了才算证据。此前把 False 也写进 evidence，
        #    而判定处按「键是否存在」计数，导致截图未变化也会被判 CONFIRMED。
        if expect.get("visual_diff") and before.get("layout_hash") and after_layout:
            if after_layout != before["layout_hash"]:
                evidence["visual_diff"] = True
        if expect.get("url_changed") or expect.get("title_changed"):
            title = shot.metadata.get("window_title", "") if shot else ""
            if title and title != before.get("window_title", ""):
                evidence["title_changed"] = True

        # 意外变化：新对话框 / 错误文案 / 支付页（敏感动作须人工确认）
        unexpected_markers = ("错误", "失败", "error", "支付", "确认付款", "删除确认")
        if any(m in joined for m in unexpected_markers) or any(n.role == "dialog" for n in nodes):
            evidence["unexpected_marker"] = True

        latency = now_ms() - t0
        if evidence.get("unexpected_marker"):
            outcome = VerifyOutcome.CHANGED_UNEXPECTEDLY
            msg = "检测到意外界面变化，交规划层重规划"
        elif evidence.get("stale_ref"):
            outcome = VerifyOutcome.UNVERIFIED
            msg = "ref 已失效（STALE_REF），需重新 snapshot"
        elif not expect:
            outcome = VerifyOutcome.UNVERIFIED
            msg = "未声明验证线索，弱证据如实记录"
        elif any(k in evidence for k in ("semantic_diff", "state_changed", "value_equals",
                                          "text_appears", "text_disappears", "visual_diff",
                                          "title_changed")):
            outcome = VerifyOutcome.CONFIRMED
            msg = "状态按预期改变"
        else:
            outcome = VerifyOutcome.UNVERIFIED
            msg = "验证信号弱：升级到视觉复检或请求人工确认"
        vr = VerifyResult(outcome=outcome, evidence=evidence, latency_ms=latency, message=msg)
        if self.telemetry:
            self.telemetry.on_verify(outcome, channel=result.source_channel, latency_ms=latency)
        return vr


class CascadingGrounding:
    """可插拔视觉 Grounding 模块的主入口。"""
    def __init__(self, ctx: GroundingContext, config: Optional[GroundingConfig] = None,
                 policy: Optional[CascadePolicy] = None,
                 telemetry: Optional[Telemetry] = None,
                 snapshots: Optional[SnapshotStore] = None,
                 layout_cache: Optional[LayoutCache] = None,
                 verifier: Optional[Verifier] = None):
        self.ctx = ctx
        self.config = config or ctx.config
        self.registry: ChannelRegistry = ctx.registry or default_registry()
        self.telemetry = telemetry or ctx.telemetry or Telemetry()
        self.ctx.telemetry = self.telemetry
        self.ctx.registry = self.registry
        self.policy = policy or CascadePolicy(self.config, self.registry, self.telemetry)
        self.snapshots = snapshots or SnapshotStore()
        self.ctx.snapshots = self.snapshots
        self.layout_cache = layout_cache or LayoutCache()
        self.verifier = verifier or RuleBasedVerifier(self.telemetry, self.snapshots)
        self._queries: Dict[str, GroundingQuery] = {}

    @classmethod
    def assemble(cls, *, config: Optional[GroundingConfig] = None,
                 adapter: Any = None, screen_source: Any = None,
                 executor: Any = None, ocr_backend: Any = None,
                 llm_client: Any = None, llm_selector: Any = None,
                 cdp_client: Any = None, confirm_callback: Any = None,
                 registry: Any = None, telemetry: Any = None,
                 verifier: Any = None) -> "CascadingGrounding":
        """一行组装：注册内置通道、注入全部外部能力、返回可用实例。"""
        from .channels import register_builtins
        reg = registry or default_registry()
        register_builtins(reg)
        cfg = config or GroundingConfig().with_preset_profiles()
        tel = telemetry or Telemetry(privacy_log_text=cfg.privacy_log_text)
        ctx = GroundingContext(
            config=cfg, telemetry=tel, registry=reg,
            screen_source=screen_source, adapter=adapter,
            executor=executor or DefaultExecutor(adapter),
            ocr_backend=ocr_backend, llm_client=llm_client,
            llm_selector=llm_selector, cdp_client=cdp_client,
            confirm_callback=confirm_callback,
        )
        return cls(ctx, config=cfg, telemetry=tel, verifier=verifier)

    # ------------------------------------------------------------ 主流程
    def ground(self, query: GroundingQuery) -> GroundingResult:
        t0 = now_ms()
        eff = self.policy.effective(query)
        self.ctx.effective = eff
        self.ctx.reset_pool()
        trace_id = gen_trace_id()
        self._queries[trace_id] = query
        if len(self._queries) > 128:
            self._queries.pop(next(iter(self._queries)))

        if not self.policy.needs_grounding(query.action_type):
            result = GroundingResult(
                status=GroundingStatus.NO_GROUNDING_NEEDED, kind=ResultKind.NONE,
                trace_id=trace_id, needs_grounding=False,
                config_version=eff.config_version, latency_ms=now_ms() - t0,
                verify_hint="直执动作无需定位",
            )
            self.telemetry.on_result(result, query)
            self.policy.record_result(query, result)
            return result

        fresh = not (eff.cache_enabled and query.snapshot_policy == "cache_ok")
        shot = self.ctx.capture(query, fresh=fresh)
        nodes = self.ctx.snapshot(query, fresh=fresh)
        self.ctx.space(query)
        cache_key = LayoutCache.key(query, nodes, shot)
        if not fresh and eff.cache_enabled:
            cached = self.layout_cache.get(cache_key)
            if cached:
                self.ctx.add_candidates(cached)
        self.telemetry.record("grounding_start", trace_id=trace_id,
                              app=short_hash(query.app_id or query.platform),
                              chain=",".join(self.policy.resolve_chain(query, eff)),
                              allow_llm=eff.allow_llm, snapshot_policy=query.snapshot_policy)

        chain = self.policy.resolve_chain(query, eff)
        attempts: List[ChannelAttempt] = []
        warnings: List[str] = []
        total_llm = 0
        best: Optional[Candidate] = None
        best_score = -1.0
        best_channel = ""
        last_reason: Optional[EscalationReason] = None
        ambiguous_pool: List[Candidate] = []

        if not chain:
            return self._failure(query, eff, trace_id, t0, attempts, warnings,
                                 GroundingError(ErrorCode.BUDGET_EXHAUSTED,
                                                "预算/权限裁剪后无可用通道",
                                                RetryDisposition.UNSAFE,
                                                "检查 allow_llm / allow_cloud 与插件可用性"),
                                 EscalationReason.BUDGET_EXHAUSTED)

        for name in chain:
            if now_ms() - t0 > eff.total_latency_budget_ms:
                last_reason = EscalationReason.TIMEOUT
                attempts.append(ChannelAttempt(name, reason=EscalationReason.TIMEOUT,
                                               detail="总延迟预算耗尽"))
                break
            cap = self.registry.capabilities(name)
            if cap.needs_llm and total_llm >= eff.max_llm_calls_per_action:
                attempts.append(ChannelAttempt(name, reason=EscalationReason.BUDGET_EXHAUSTED,
                                               detail="单次动作 LLM 调用预算耗尽"))
                last_reason = EscalationReason.BUDGET_EXHAUSTED
                continue

            try:
                ch = self.registry.create(name, eff.channel_options.get(name, {}))
                ok, why = ch.available(self.ctx)
                if not ok:
                    attempts.append(ChannelAttempt(name, reason=EscalationReason.CHANNEL_UNAVAILABLE,
                                                   detail=why))
                    self.telemetry.on_channel_attempt(name, 0.0, False, "channel_unavailable")
                    last_reason = EscalationReason.CHANNEL_UNAVAILABLE
                    continue
            except DependencyMissing as exc:
                attempts.append(ChannelAttempt(name, reason=EscalationReason.CHANNEL_UNAVAILABLE,
                                               detail=str(exc)))
                last_reason = EscalationReason.CHANNEL_UNAVAILABLE
                continue
            except Exception as exc:
                attempts.append(ChannelAttempt(name, reason=EscalationReason.CHANNEL_UNAVAILABLE,
                                               detail="实例化异常: %s" % exc))
                last_reason = EscalationReason.CHANNEL_UNAVAILABLE
                continue

            obs = self._call_with_timeout(ch.observe, (query, self.ctx), eff.timeout(name))
            if obs is None:
                attempts.append(ChannelAttempt(name, reason=EscalationReason.TIMEOUT,
                                               detail="通道超时 %dms" % eff.timeout(name)))
                last_reason = EscalationReason.TIMEOUT
                continue
            if obs.error:
                attempts.append(ChannelAttempt(name, reason=EscalationReason.CHANNEL_UNAVAILABLE,
                                               detail=obs.error.message))
                warnings.extend(obs.warnings)
                last_reason = EscalationReason.CHANNEL_UNAVAILABLE
                continue
            warnings.extend(obs.warnings)
            total_llm += obs.llm_calls

            cands = [c for c in (obs.candidates or []) if c is not None]
            for c in cands:
                c.score = clamp(ch.score(c, query))
                c.source_channel = c.source_channel or name
                c.provenance.setdefault("channel_version", ch.version)
                c.provenance.setdefault("trace_id", trace_id)
            self.ctx.add_candidates(cands)   # 低分候选也进池，供 SoM / next-best 重试
            if eff.cache_enabled and cands:
                self.layout_cache.put(cache_key, list(self.ctx.candidate_pool))

            eligible, disabled = self._eligible(cands, query)
            attempt = ChannelAttempt(name, ok=True, candidates=len(cands),
                                     llm_calls=obs.llm_calls, latency_ms=obs.latency_ms)
            if not eligible:
                attempt.reason = EscalationReason.DISABLED if disabled else EscalationReason.NO_CANDIDATE
                attempt.detail = "候选不可用" if disabled else "无候选"
                attempts.append(attempt)
                self.telemetry.on_channel_attempt(name, obs.latency_ms, False,
                                                  attempt.reason.value, len(cands), obs.llm_calls)
                last_reason = attempt.reason
                continue

            eligible.sort(key=lambda c: c.score, reverse=True)
            top = eligible[0]
            margin = eff.threshold("ambiguity_margin")
            ambiguous = len(eligible) > 1 and (top.score - eligible[1].score) < margin
            if ambiguous:
                ambiguous_pool = eligible[:5]
                attempt.reason = EscalationReason.AMBIGUOUS
                attempt.detail = "top1 与 top2 分差 < %.2f" % margin
                attempts.append(attempt)
                self.telemetry.on_channel_attempt(name, obs.latency_ms, False,
                                                  "ambiguous", len(cands), obs.llm_calls)
                last_reason = EscalationReason.AMBIGUOUS
                continue

            min_score = eff.threshold(_THRESHOLD_KEY.get(name, "")) if name in _THRESHOLD_KEY \
                else _CUSTOM_THRESHOLD
            if top.score < min_score:
                if top.score > best_score:
                    best, best_score, best_channel = top, top.score, name
                attempt.reason = EscalationReason.LOW_CONFIDENCE
                attempt.detail = "%.2f < %.2f" % (top.score, min_score)
                attempts.append(attempt)
                self.telemetry.on_channel_attempt(name, obs.latency_ms, False,
                                                  "low_confidence", len(cands), obs.llm_calls)
                last_reason = EscalationReason.LOW_CONFIDENCE
                continue

            attempt.hit = True
            attempts.append(attempt)
            self.telemetry.on_channel_attempt(name, obs.latency_ms, True, "hit",
                                              len(cands), obs.llm_calls)
            return self._success(query, eff, trace_id, t0, attempts, warnings,
                                 top, eligible[1:5], name, ch, total_llm, shot, nodes)

        # ---------------- 链用尽：不瞎点 ----------------
        if best is not None and eff.allow_best_effort:
            r = self._success(query, eff, trace_id, t0, attempts, warnings,
                              best, [], best_channel, None, total_llm, shot, nodes)
            r.warnings.append("best_effort：低于通道门限，结果需人工复核")
            return r
        if ambiguous_pool:
            return self._failure(query, eff, trace_id, t0, attempts, warnings,
                                 GroundingError(ErrorCode.AMBIGUOUS_TARGET,
                                                "多个同分候选，无法安全消歧",
                                                RetryDisposition.UNSAFE,
                                                "补充位置/序号提示，或由上层从 alternatives 选择"),
                                 EscalationReason.AMBIGUOUS, ambiguous_pool)
        code = ErrorCode.LOW_CONFIDENCE if last_reason is EscalationReason.LOW_CONFIDENCE \
            else ErrorCode.NO_CANDIDATE
        retry = (RetryDisposition.SAFE if last_reason in
                 (EscalationReason.NO_CANDIDATE, EscalationReason.TIMEOUT,
                  EscalationReason.CHANNEL_UNAVAILABLE) else RetryDisposition.UNSAFE)
        return self._failure(query, eff, trace_id, t0, attempts, warnings,
                             GroundingError(code, "级联结束仍未获得可靠定位", retry,
                                            "重新截图并 fresh 观察；检查应用画像与通道阈值；必要时转人工"),
                             last_reason or EscalationReason.NO_CANDIDATE,
                             [c for c in self.ctx.candidate_pool if c.center()][:5])

    # ------------------------------------------------------------ 结果构造
    def _success(self, query, eff, trace_id, t0, attempts, warnings,
                 top: Candidate, alternatives: List[Candidate], name: str,
                 ch: Any, total_llm: int, shot: Any, nodes: List[Any]) -> GroundingResult:
        center = top.center()
        point = self.ctx.coordinate_space.to_screen(center) if center else None
        bbox = top.bbox
        kind = (ResultKind.ELEMENT_REF if top.ref else
                ResultKind.POINT if bbox is None else ResultKind.BBOX)
        before = {
            "state": top.state.as_dict(),
            "nodes_hash": nodes_hash(nodes),
            "layout_hash": shot.layout_hash if shot else "",
            "text": [n.name for n in nodes if n.name][:50],
            "window_title": shot.metadata.get("window_title", "") if shot else "",
        }
        top.provenance["before"] = copy.deepcopy(before)
        result = GroundingResult(
            status=GroundingStatus.FOUND, kind=kind, candidate=top,
            alternatives=list(alternatives), bbox=bbox, point=point,
            confidence=top.score, source_channel=name,
            channel_version=ch.version if ch else "",
            latency_ms=now_ms() - t0, llm_calls=total_llm, trace_id=trace_id,
            warnings=list(warnings), channel_trace=list(attempts),
            config_version=eff.config_version, needs_grounding=True,
        )
        if ch is not None:
            result.verify_spec = ch.verification_for(result, self.ctx)
        else:
            result.verify_spec = VerifySpec(hint="观察执行后界面变化", prefer_channel=name)
        result.verify_hint = result.verify_spec.hint
        self.telemetry.on_result(result, query)
        self.policy.record_result(query, result)
        self.policy.shadow(query, "hit", {"channel": name, "llm_calls": total_llm})
        return result

    def _failure(self, query, eff, trace_id, t0, attempts, warnings,
                 error: GroundingError, reason: Optional[EscalationReason],
                 alternatives: Optional[List[Candidate]] = None) -> GroundingResult:
        result = GroundingResult(
            status=GroundingStatus.NOT_FOUND, kind=ResultKind.NONE,
            alternatives=list(alternatives or []), confidence=0.0,
            error=error, escalation_reason=reason,
            verify_spec=VerifySpec(hint="", prefer_channel=""),
            latency_ms=now_ms() - t0, trace_id=trace_id,
            warnings=list(warnings), channel_trace=list(attempts),
            config_version=eff.config_version, needs_grounding=True,
        )
        self.telemetry.on_result(result, query)
        self.policy.record_result(query, result)
        return result

    # ------------------------------------------------------------ 校验与执行
    def verify(self, result: GroundingResult, query: Optional[GroundingQuery] = None,
               fresh: bool = True) -> VerifyResult:
        q = query or self._queries.get(result.trace_id)
        self.ctx._verify_query = q      # type: ignore[attr-defined]
        spec = result.verify_spec or VerifySpec()
        return self.verifier.verify(result, spec, self.ctx, fresh=fresh)

    def execute(self, result: GroundingResult, action: Action,
                query: Optional[GroundingQuery] = None) -> ActionOutcome:
        """执行前复检 ref；原生动作优先（由 DefaultExecutor 处理）。"""
        cand = result.candidate
        if cand and cand.ref and self.snapshots:
            q = query or self._queries.get(result.trace_id)
            nodes = self.ctx.snapshot(q, fresh=True) if q else []
            if nodes and self.snapshots.is_stale(cand.ref, nodes):
                self.telemetry.on_stale_ref()
                return ActionOutcome(False, message="STALE_REF：界面已变化，需重新 snapshot",
                                     error=ErrorCode.STALE_REF)
        executor: ActionExecutor = self.ctx.executor or DefaultExecutor(self.ctx.adapter)
        return executor.execute(result, action, self.ctx)

    def telemetry_report(self) -> Dict[str, Any]:
        return self.telemetry.snapshot()

    # ------------------------------------------------------------ 内部工具
    @staticmethod
    def _call_with_timeout(fn, args: Tuple, timeout_ms: int) -> Optional[ObserveResult]:
        ex = ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(fn, *args)
        try:
            return fut.result(timeout=max(0.05, timeout_ms / 1000.0))
        except FuturesTimeout:
            return None
        except Exception as exc:
            return ObserveResult(error=GroundingError(
                ErrorCode.CHANNEL_UNAVAILABLE, "通道 observe 异常: %s" % exc,
                RetryDisposition.SAFE, "检查插件实现与平台权限"))
        finally:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                ex.shutdown(wait=False)

    @staticmethod
    def _eligible(cands: List[Candidate], query: GroundingQuery) -> Tuple[List[Candidate], int]:
        eligible: List[Candidate] = []
        disabled = 0
        for c in cands:
            if c.center() is None:
                continue
            if not c.state.is_actionable():
                disabled += 1
                continue
            if c.bbox is not None and not c.bbox.intersects_region(query.region):
                continue
            if query.region is not None and c.bbox is not None and not query.region.contains(c.center()):
                continue
            eligible.append(c)
        return eligible, disabled
