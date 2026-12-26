# -*- coding: utf-8 -*-
"""执行闭环：observe → ground → act → verify（对应 Roubao「截图→分析→操作→再截图」）。

本模块把闭环里的「分析」一步从「永远调 VLM」改成「按通道成本分级」，并保留
Roubao 的 ActionReflector 语义：执行后必须重新观察，弱证据判 UNVERIFIED 而非成功。

关键区分（Tactile / Ghost OS）：
* ①②③ 未找到 / 歧义 / 不可用 → grounding 层升级通道；
* ④ 执行后验证失败 → 重新 observe 再 ground，**不原样重放同一次点击**。
敏感动作（支付、删除、发送）执行前强制确认回调，沿用 Roubao 支付页自动中止思路。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional

from .base import ActionExecutor, DefaultExecutor
from .cascade import CascadingGrounding
from .types import (
    Action, ErrorCode, GroundingQuery, GroundingResult,
    GroundingStatus, RetryDisposition, StepRecord, VerifyOutcome,
)


class GroundingLoop:
    def __init__(self, grounding: CascadingGrounding,
                 executor: Optional[ActionExecutor] = None,
                 confirm_callback: Any = None,
                 max_steps: int = 50, auto_retry: bool = True):
        self.grounding = grounding
        self.ctx = grounding.ctx
        self.executor = executor or self.ctx.executor or DefaultExecutor(self.ctx.adapter)
        self.ctx.executor = self.executor
        self.confirm = confirm_callback or self.ctx.confirm_callback
        self.max_steps = max_steps
        self.auto_retry = auto_retry
        self.history: List[StepRecord] = []

    def step(self, query: GroundingQuery, action: Optional[Action] = None,
             sensitive: Optional[bool] = None) -> StepRecord:
        if len(self.history) >= self.max_steps:
            raise RuntimeError("达到 max_steps=%d，停止执行" % self.max_steps)
        is_sensitive = bool(sensitive if sensitive is not None
                            else query.metadata.get("sensitive", False))
        result = self.grounding.ground(query)
        act = action or Action(
            op=query.action_type.value,
            args=dict(query.metadata.get("action_args", {})),
            trace_id=result.trace_id, sensitive=is_sensitive,
        )
        record = StepRecord(step=len(self.history) + 1,
                            instruction=query.instruction, result=result,
                            llm_calls=result.llm_calls)

        # L0：无需 grounding 的动作直执
        if result.status is GroundingStatus.NO_GROUNDING_NEEDED:
            outcome = self.executor.execute_direct(act, self.ctx)
            record.action_outcome = outcome
            record.decision = "continue" if outcome.success else "replan"
            return self._finish(record, query, result)

        # grounding 失败：仅 disposition.retry=safe 时允许「重新观察后重试」
        if not result.ok:
            err = result.error
            if (self.auto_retry and err is not None
                    and err.retry is RetryDisposition.SAFE):
                retried = self._re_observe(query, result)
                self.grounding.telemetry.on_retry(retried.ok)
                if retried.ok:
                    record.result, result = retried, retried
                    record.llm_calls = retried.llm_calls
                    act.trace_id = result.trace_id
                else:
                    record.decision = "escalate_or_human"
                    return self._finish(record, query, result)
            else:
                record.decision = ("select_from_alternatives"
                                   if result.alternatives else "escalate_or_human")
                return self._finish(record, query, result)

        # 敏感动作人工确认
        if is_sensitive and self.confirm is not None:
            try:
                if not self.confirm(query.instruction, result):
                    record.decision = "aborted_by_confirmation"
                    return self._finish(record, query, result)
            except Exception as exc:
                record.decision = "aborted_by_confirmation_error"
                result.warnings.append("确认回调异常: %s" % exc)
                return self._finish(record, query, result)

        # 执行
        outcome = self.grounding.execute(result, act, query)
        record.action_outcome = outcome
        if not outcome.success:
            if outcome.error is ErrorCode.STALE_REF:
                record.decision = "re_observe"
                return self._finish(record, query, result)
            record.decision = ("retry_or_replan" if (result.error and
                               result.error.retry is RetryDisposition.SAFE)
                               else "replan")
            return self._finish(record, query, result)

        # ④ 执行后复检：必须 fresh 观察
        vr = self.grounding.verify(result, query, fresh=True)
        record.verify_result = vr
        if vr.outcome is VerifyOutcome.CONFIRMED:
            record.decision = "continue"
            self.grounding.policy.mark_verified(query, result)
        elif vr.outcome is VerifyOutcome.UNVERIFIED:
            record.decision = "re_observe"     # 重新截图 + next-best，不原样重放
        elif vr.outcome is VerifyOutcome.CHANGED_UNEXPECTEDLY:
            record.decision = "replan"
        else:
            record.decision = "retry_or_replan"
        return self._finish(record, query, result)

    def run(self, steps: List[Dict[str, Any]]) -> List[StepRecord]:
        """steps: [{"query": GroundingQuery, "action": Action, "sensitive": bool}, ...]"""
        for item in steps:
            query = item["query"]
            rec = self.step(query, action=item.get("action"),
                            sensitive=item.get("sensitive"))
            if rec.decision in ("replan", "aborted_by_confirmation",
                                "aborted_by_confirmation_error", "escalate_or_human"):
                break
        return list(self.history)

    # ------------------------------------------------------------ 内部
    def _re_observe(self, query: GroundingQuery,
                    result: GroundingResult) -> GroundingResult:
        self.ctx.invalidate_screenshot(query.screen_id)
        if self.ctx.snapshots is not None:
            self.ctx.snapshots.invalidate(query.screen_id)
        self.ctx.candidate_pool.clear()
        # 把上一轮次优候选留在池里，供 SoM / 重试利用，而不是原样重放同一点击
        for c in result.alternatives:
            self.ctx.candidate_pool.append(c.clone(score=max(c.score, 0.4)))
        fresh_query = replace(query, snapshot_policy="fresh")
        return self.grounding.ground(fresh_query)

    def _finish(self, record: StepRecord, query: GroundingQuery,
                result: GroundingResult) -> StepRecord:
        self.grounding.telemetry.record(
            "loop_step", step=record.step, decision=record.decision,
            status=result.status.value, source_channel=result.source_channel,
            llm_calls=result.llm_calls, trace_id=result.trace_id)
        self.history.append(record)
        return record
