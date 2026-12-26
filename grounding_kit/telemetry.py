# -*- coding: utf-8 -*-
"""遥测：通道分布 × 免 LLM 比例 × 升级原因 × 复检通过率的四维面板。

隐私约束：事件只记录通道、耗时、命中与否与应用标识的短哈希，
**禁止**写入元素文本、截图、指令原文（默认脱敏，见 utils.sanitize）。

「约 80% 动作免 LLM」在这里是待实测的验收目标，不是对外承诺的数字。
主报分母为「需 grounding 的动作」，另报「全动作」口径，避免被热键/wait 虚高。
"""
from __future__ import annotations

import json

import threading
from collections import Counter, defaultdict
from typing import Any, Dict, List

from .types import GroundingQuery, GroundingResult, VerifyOutcome
from .utils import sanitize, short_hash


class Telemetry:
    def __init__(self, enabled: bool = True, max_events: int = 5000,
                 privacy_log_text: bool = False):
        self.enabled = enabled
        self._max_events = max_events
        self._privacy_log_text = privacy_log_text
        self._events: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        # 计数器
        self.total_actions = 0
        self.grounding_actions = 0
        self.llm_free_grounding = 0
        self.llm_free_all = 0
        self.llm_calls_total = 0
        self.tokens_in_total = 0
        self.tokens_out_total = 0
        self.verify_total = 0
        self.verify_pass = 0
        self.verify_unverified = 0
        self.verify_unexpected = 0
        self.stale_ref = 0
        self.retry_total = 0
        self.retry_success = 0
        self.channel_unavailable = 0
        self.channel_attempts: Counter = Counter()
        self.channel_hits: Counter = Counter()
        self.escalation_reasons: Counter = Counter()
        self.channel_latency: Dict[str, List[float]] = defaultdict(list)

    def record(self, event_type: str, **fields: Any) -> None:
        if not self.enabled:
            return
        event = {"type": event_type, "ts": __import__("time").time()}
        event.update(fields)
        event = sanitize(event, allow_text=self._privacy_log_text)
        with self._lock:
            self._events.append(event)
            if len(self._events) > self._max_events:
                self._events = self._events[-self._max_events:]

    # ------------------------------------------------------------ 结果汇总
    def on_result(self, result: GroundingResult, query: GroundingQuery) -> None:
        if not self.enabled:
            return
        app = short_hash(query.app_id or query.platform or "unknown")
        self.total_actions += 1
        self.llm_calls_total += result.llm_calls
        if result.llm_calls == 0:
            self.llm_free_all += 1
        if result.needs_grounding:
            self.grounding_actions += 1
            if result.llm_calls == 0:
                self.llm_free_grounding += 1
        for a in result.channel_trace:
            self.channel_attempts[a.channel] += 1
            self.channel_latency[a.channel].append(a.latency_ms)
            if a.hit:
                self.channel_hits[a.channel] += 1
            if a.reason:
                self.escalation_reasons[a.reason.value] += 1
            if a.reason and a.reason.value == "channel_unavailable":
                self.channel_unavailable += 1
            if a.reason and a.reason.value == "verify_failed":
                self.verify_total += 0  # verify 单独计
        self.record("grounding_result", status=result.status.value,
                    source_channel=result.source_channel, llm_calls=result.llm_calls,
                    latency_ms=round(result.latency_ms, 2), app=app,
                    needs_grounding=result.needs_grounding,
                    escalation=result.escalation_reason.value if result.escalation_reason else "",
                    trace_id=result.trace_id)

    def on_channel_attempt(self, channel: str, latency_ms: float, ok: bool,
                           reason: str = "", candidates: int = 0, llm_calls: int = 0) -> None:
        self.record("channel_attempt", channel=channel, ok=ok, reason=reason,
                    latency_ms=round(latency_ms, 2), candidates=candidates, llm_calls=llm_calls)

    def on_llm_call(self, channel: str, model: str, tokens_in: int, tokens_out: int,
                    latency_ms: float) -> None:
        self.tokens_in_total += tokens_in
        self.tokens_out_total += tokens_out
        self.record("llm_call", channel=channel, model=model,
                    input_tokens=tokens_in, output_tokens=tokens_out,
                    latency_ms=round(latency_ms, 2))

    def on_verify(self, outcome: VerifyOutcome, channel: str = "", latency_ms: float = 0.0) -> None:
        self.verify_total += 1
        if outcome is VerifyOutcome.CONFIRMED:
            self.verify_pass += 1
        elif outcome is VerifyOutcome.UNVERIFIED:
            self.verify_unverified += 1
        elif outcome is VerifyOutcome.CHANGED_UNEXPECTEDLY:
            self.verify_unexpected += 1
        self.record("verify", outcome=outcome.value, channel=channel,
                    latency_ms=round(latency_ms, 2))

    def on_stale_ref(self) -> None:
        self.stale_ref += 1
        self.record("stale_ref")

    def on_retry(self, success: bool) -> None:
        self.retry_total += 1
        if success:
            self.retry_success += 1
        self.record("retry", success=success)

    # ------------------------------------------------------------ 指标面板
    @staticmethod
    def _rate(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    @staticmethod
    def _p(vals: List[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, int(round(q * (len(s) - 1))))
        return round(s[idx], 2)

    def snapshot(self) -> Dict[str, Any]:
        latency_all = [v for vals in self.channel_latency.values() for v in vals]
        return {
            "llm_free_rate_grounding": self._rate(self.llm_free_grounding, self.grounding_actions),
            "llm_free_rate_all_actions": self._rate(self.llm_free_all, self.total_actions),
            "target_llm_free_rate": 0.80,   # 待实测的验收目标，非承诺值
            "actions": {
                "total": self.total_actions,
                "needs_grounding": self.grounding_actions,
                "llm_free_grounding": self.llm_free_grounding,
                "llm_calls_total": self.llm_calls_total,
            },
            "tokens": {"in": self.tokens_in_total, "out": self.tokens_out_total},
            "channel_hit_rate": {k: self._rate(v, self.channel_attempts[k])
                                 for k, v in self.channel_hits.items()},
            "channel_attempts": dict(self.channel_attempts),
            "escalation_reasons": dict(self.escalation_reasons),
            "verify": {
                "total": self.verify_total,
                "pass_rate": self._rate(self.verify_pass, self.verify_total),
                "unverified_rate": self._rate(self.verify_unverified, self.verify_total),
                "unexpected_change_rate": self._rate(self.verify_unexpected, self.verify_total),
            },
            "latency_ms": {
                "p50": self._p(latency_all, 0.5), "p95": self._p(latency_all, 0.95),
                "by_channel": {k: {"p50": self._p(v, 0.5), "p95": self._p(v, 0.95)}
                               for k, v in self.channel_latency.items()},
            },
            "stale_ref_rate": self._rate(self.stale_ref, max(1, self.grounding_actions)),
            "retry": {"total": self.retry_total,
                      "success_rate": self._rate(self.retry_success, self.retry_total)},
            "channel_unavailable_rate": self._rate(self.channel_unavailable,
                                                   max(1, sum(self.channel_attempts.values()))),
        }

    def events(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._events[-limit:])

    def export_jsonl(self, path: str) -> None:
        with self._lock:
            rows = list(self._events)
        with open(path, "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
