# -*- coding: utf-8 -*-
"""级联配置：全局默认 + 平台覆盖 + 应用覆盖 + 单次 query 覆盖，共四级。

配置与实现分离：路由顺序、阈值、超时、预算全部来自这里，可按应用包名/域名热切换。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from .types import ActionType, GroundingQuery


DEFAULT_CHANNEL_ORDER: List[str] = [
    "a11y",       # L1 无障碍树 / 精确 role+name 查询，零 LLM
    "dom",        # L1' 浏览器 CDP / DOM（Chrome 把网页摊平成 AXGroup 时提前）
    "ocr",        # L2 OCR 文本框定位，规则消歧，必要时小模型选 ID
    "som",        # L3 Set-of-Marks / OmniParser + 小模型选号（回归→分类）
    "coordinate", # L4 端到端 VLM 坐标，本地小模型优先、云端最后
]

# 无需 grounding 的动作：热键、返回、等待、结束（按动作类型路由，而非逐级试探）
NO_GROUNDING_ACTIONS = {ActionType.HOTKEY, ActionType.BACK, ActionType.WAIT, ActionType.DONE}

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "a11y_min_score": 0.75,          # 精确匹配 1.0 / 包含 0.8 / 模糊 0.6（被拒）
    "dom_min_score": 0.75,
    "ocr_min_score": 0.80,
    "ocr_min_recognition": 0.60,     # 识别分数门限
    "ocr_min_text_similarity": 0.80, # 文本相似度门限
    "som_min_confidence": 0.50,
    "vision_min_confidence": 0.50,   # 与 Ghost OS 的 0.5 门限一致：宁可失败不点歪
    "ambiguity_margin": 0.10,        # top1 - top2 < margin 判歧义
}

DEFAULT_TIMEOUTS_MS: Dict[str, int] = {
    "a11y": 500,
    "dom": 800,
    "ocr": 1500,
    "som": 4000,
    "coordinate": 5000,
}


@dataclass
class PolicyOverride:
    """平台级 / 应用级覆盖。例：Chrome 把 dom 提前；画布类应用直接跳到视觉通道。"""
    channel_order: Optional[List[str]] = None
    thresholds: Dict[str, float] = field(default_factory=dict)
    timeouts_ms: Dict[str, int] = field(default_factory=dict)
    allow_llm: Optional[bool] = None
    allow_cloud: Optional[bool] = None
    note: str = ""


@dataclass
class EffectiveConfig:
    """一次 grounding 请求最终生效的不可变配置快照。"""
    channel_order: List[str] = field(default_factory=lambda: list(DEFAULT_CHANNEL_ORDER))
    thresholds: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    timeouts_ms: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIMEOUTS_MS))
    max_escalations: int = 4
    allow_llm: bool = True
    allow_cloud: bool = False
    max_llm_calls_per_action: int = 1
    total_latency_budget_ms: int = 12000
    allow_best_effort: bool = False   # False：低置信一律不瞎点
    cache_enabled: bool = True
    shadow_mode: bool = False         # 记录「若升级会怎样」，不影响线上决策
    verify_timeout_ms: int = 1500
    stale_ref_policy: str = "force_fresh"  # force_fresh | reject
    retry_policy: str = "safe_only"        # 仅 disposition.retry=safe 才自动重试
    privacy_log_text: bool = False        # 遥测禁止记录元素文本与截图
    channel_options: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    adaptive_routing: bool = True
    config_version: str = "0.1.0"
    platform: str = ""
    app_id: str = ""

    def threshold(self, key: str) -> float:
        return float(self.thresholds.get(key, 0.5))

    def timeout(self, channel: str) -> int:
        return int(self.timeouts_ms.get(channel, 2000))

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroundingConfig:
    channel_order: List[str] = field(default_factory=lambda: list(DEFAULT_CHANNEL_ORDER))
    thresholds: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    timeouts_ms: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIMEOUTS_MS))
    max_escalations: int = 4
    allow_llm: bool = True
    allow_cloud: bool = False
    max_llm_calls_per_action: int = 1
    total_latency_budget_ms: int = 12000
    allow_best_effort: bool = False
    cache_enabled: bool = True
    shadow_mode: bool = False
    verify_timeout_ms: int = 1500
    stale_ref_policy: str = "force_fresh"
    retry_policy: str = "safe_only"
    privacy_log_text: bool = False
    channel_options: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    adaptive_routing: bool = True
    config_version: str = "0.1.0"
    platform_overrides: Dict[str, PolicyOverride] = field(default_factory=dict)
    app_overrides: Dict[str, PolicyOverride] = field(default_factory=dict)

    # 预置画像：依据「分层收益与应用语义质量强相关」的公开结论
    def with_preset_profiles(self) -> "GroundingConfig":
        self.platform_overrides.setdefault(
            "ios", PolicyOverride(
                channel_order=["ocr", "som", "coordinate"],
                note="iOS 第三方 Agent 无稳定 a11y 入口，默认视觉/OCR 为主"))
        self.app_overrides.setdefault(
            "chrome", PolicyOverride(
                channel_order=["dom", "a11y", "ocr", "som", "coordinate"],
                note="Chrome 网页常被摊平成 AXGroup，把 CDP/DOM 提到 L1 之前"))
        self.app_overrides.setdefault(
            "canvas", PolicyOverride(
                channel_order=["som", "coordinate"],
                note="画布/设计/地图类应用跳过必然失败的 a11y/OCR"))
        return self

    def effective(self, query: GroundingQuery) -> EffectiveConfig:
        """按 全局 → 平台 → 应用 → 单次 query 的顺序合并。"""
        eff = EffectiveConfig(
            channel_order=list(self.channel_order),
            thresholds=dict(self.thresholds),
            timeouts_ms=dict(self.timeouts_ms),
            max_escalations=self.max_escalations,
            allow_llm=self.allow_llm,
            allow_cloud=self.allow_cloud,
            max_llm_calls_per_action=self.max_llm_calls_per_action,
            total_latency_budget_ms=self.total_latency_budget_ms,
            allow_best_effort=self.allow_best_effort,
            cache_enabled=self.cache_enabled,
            shadow_mode=self.shadow_mode,
            verify_timeout_ms=self.verify_timeout_ms,
            stale_ref_policy=self.stale_ref_policy,
            retry_policy=self.retry_policy,
            privacy_log_text=self.privacy_log_text,
            channel_options=copy.deepcopy(self.channel_options),
            adaptive_routing=self.adaptive_routing,
            config_version=self.config_version,
            platform=query.platform,
            app_id=query.app_id,
        )
        for ov in (self.platform_overrides.get(query.platform),
                   self.app_overrides.get(query.app_id)):
            if ov is None:
                continue
            if ov.channel_order is not None:
                eff.channel_order = list(ov.channel_order)
            eff.thresholds.update(ov.thresholds)
            eff.timeouts_ms.update(ov.timeouts_ms)
            if ov.allow_llm is not None:
                eff.allow_llm = ov.allow_llm
            if ov.allow_cloud is not None:
                eff.allow_cloud = ov.allow_cloud
        # 单次 query 覆盖
        if query.allow_llm is not None:
            eff.allow_llm = query.allow_llm
        if query.allow_cloud is not None:
            eff.allow_cloud = query.allow_cloud
        if query.max_latency_ms is not None:
            eff.total_latency_budget_ms = query.max_latency_ms
        if query.max_llm_calls is not None:
            eff.max_llm_calls_per_action = query.max_llm_calls
        return eff
