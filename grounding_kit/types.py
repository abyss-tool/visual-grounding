# -*- coding: utf-8 -*-
"""统一数据模型。

设计要点（见 docs/DESIGN.md）：
* 结果同时容纳「语义元素引用」与「纯坐标点」两种形态；
* 每个候选带来源、状态、可执行动作与 provenance，支持回放与失败归因；
* 坐标一律先归一到统一 screen-point 契约，避免换通道后点偏。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------- 枚举

class CostTier(str, Enum):
    FREE = "free"                 # 零模型、零网络
    LOCAL_MODEL = "local_model"   # 本地小模型 / sidecar
    CLOUD_MODEL = "cloud_model"   # 云端模型


class ActionType(str, Enum):
    CLICK = "click"
    TYPE = "type"
    SCROLL = "scroll"
    DRAG = "drag"
    SELECT = "select"
    LONG_PRESS = "long_press"
    HOTKEY = "hotkey"
    BACK = "back"
    WAIT = "wait"
    DONE = "done"


class GroundingStatus(str, Enum):
    FOUND = "FOUND"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_FOUND = "NOT_FOUND"
    ERROR = "ERROR"
    NO_GROUNDING_NEEDED = "NO_GROUNDING_NEEDED"


class ResultKind(str, Enum):
    ELEMENT_REF = "ELEMENT_REF"
    BBOX = "BBOX"
    POINT = "POINT"
    NONE = "NONE"


class EscalationReason(str, Enum):
    NO_CANDIDATE = "no_candidate"              # ① 未找到
    AMBIGUOUS = "ambiguous"                    # ② 歧义
    DISABLED = "disabled"                      # ③ 不可用（禁用 / 离屏 / 遮挡）
    LOW_CONFIDENCE = "low_confidence"
    VERIFY_FAILED = "verify_failed"            # ④ 执行后验证失败（单独处理）
    TIMEOUT = "timeout"
    CHANNEL_UNAVAILABLE = "channel_unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ErrorCode(str, Enum):
    NO_CANDIDATE = "NO_CANDIDATE"
    AMBIGUOUS_TARGET = "AMBIGUOUS_TARGET"
    STALE_REF = "STALE_REF"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    CHANNEL_UNAVAILABLE = "CHANNEL_UNAVAILABLE"
    VERIFY_FAILED = "VERIFY_FAILED"
    TIMEOUT = "TIMEOUT"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    DEPENDENCY_MISSING = "DEPENDENCY_MISSING"
    INVALID_OUTPUT = "INVALID_OUTPUT"


class RetryDisposition(str, Enum):
    SAFE = "safe"
    UNSAFE = "unsafe"
    UNKNOWN = "unknown"


class VerifyOutcome(str, Enum):
    CONFIRMED = "CONFIRMED"
    CHANGED_UNEXPECTEDLY = "CHANGED_UNEXPECTEDLY"
    UNVERIFIED = "UNVERIFIED"       # 证据弱：如实记录，绝不假装成功
    VERIFY_FAILED = "VERIFY_FAILED"


# ---------------------------------------------------------------- 几何与坐标

@dataclass
class Point:
    x: float = 0.0
    y: float = 0.0

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)

    def to_1000(self, width: float, height: float) -> Tuple[int, int]:
        """转成 UI-TARS 风格 0..1000 归一化坐标。"""
        if width <= 0 or height <= 0:
            return (0, 0)
        return (int(round(self.x / width * 1000)), int(round(self.y / height * 1000)))

    @classmethod
    def from_1000(cls, nx: float, ny: float, width: float, height: float) -> "Point":
        return cls(x=nx / 1000.0 * width, y=ny / 1000.0 * height)

    def scale(self, factor: float) -> "Point":
        return Point(self.x * factor, self.y * factor)

    def offset(self, dx: float, dy: float) -> "Point":
        return Point(self.x + dx, self.y + dy)


@dataclass
class BBox:
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0

    def center(self) -> Point:
        return Point(self.x + self.w / 2.0, self.y + self.h / 2.0)

    def is_valid(self) -> bool:
        return self.w > 0 and self.h > 0

    def contains(self, p: Point) -> bool:
        return self.x <= p.x <= self.x + self.w and self.y <= p.y <= self.y + self.h

    def intersects_region(self, region: Optional["BBox"]) -> bool:
        if region is None:
            return True
        return not (self.x + self.w < region.x or region.x + region.w < self.x
                    or self.y + self.h < region.y or region.y + region.h < self.y)

    def iou(self, other: "BBox") -> float:
        if not self.is_valid() or not other.is_valid():
            return 0.0
        x1, y1 = max(self.x, other.x), max(self.y, other.y)
        x2, y2 = min(self.x + self.w, other.x + other.w), min(self.y + self.h, other.y + other.h)
        iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
        inter = iw * ih
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0

    def scale(self, factor: float) -> "BBox":
        return BBox(self.x * factor, self.y * factor, self.w * factor, self.h * factor)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


@dataclass
class CoordinateSpace:
    """统一 screen-point 契约：DPI / Retina / 窗口原点 / 安全区都在这里折算。"""
    origin: str = "screen"                 # screen | window
    scale_factor: float = 1.0
    dpi_aware: bool = True
    display_id: int = 0
    safe_area: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # left, top, right, bottom
    screen_size: Tuple[float, float] = (0.0, 0.0)
    window_origin: Point = field(default_factory=Point)

    def to_screen(self, p: Point) -> Point:
        if self.origin == "window":
            p = p.offset(self.window_origin.x, self.window_origin.y)
        return p.scale(self.scale_factor)

    def screen_size_px(self) -> Tuple[float, float]:
        w, h = self.screen_size
        return (w * self.scale_factor, h * self.scale_factor)

    def describe(self) -> Dict[str, Any]:
        return {
            "origin": self.origin, "scale_factor": self.scale_factor,
            "dpi_aware": self.dpi_aware, "display_id": self.display_id,
            "safe_area": list(self.safe_area), "screen_size": list(self.screen_size),
        }


# ---------------------------------------------------------------- 界面元素

@dataclass
class ElementState:
    enabled: bool = True
    focused: bool = False
    selected: bool = False
    offscreen: bool = False
    occluded: bool = False
    readonly: bool = False

    def is_actionable(self) -> bool:
        return self.enabled and not self.offscreen and not self.occluded

    def as_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled, "focused": self.focused,
            "selected": self.selected, "offscreen": self.offscreen,
            "occluded": self.occluded, "readonly": self.readonly,
        }


@dataclass
class ElementNode:
    """跨 AX / UIA / AT-SPI / Android / ARIA 归一化后的节点。"""
    id: str
    role: str = ""                       # button / textfield / checkbox / link / canvas / ...
    name: str = ""
    value: str = ""
    state: ElementState = field(default_factory=ElementState)
    bbox: Optional[BBox] = None
    actions: List[str] = field(default_factory=list)   # native_press / set_value / focus / click
    platform_raw: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    parent: Optional[str] = None
    completeness: float = 1.0             # 树质量先验：低则降权 a11y 通道

    def is_interactive(self) -> bool:
        return bool(self.actions) or self.role in {
            "button", "textfield", "checkbox", "radio", "link", "menuitem",
            "combobox", "slider", "tab", "option", "switch",
        }


@dataclass
class Candidate:
    """统一候选集元素：带来源、状态、几何、可执行动作与 provenance。"""
    id: str
    label: str = ""
    text: str = ""
    role: str = ""
    bbox: Optional[BBox] = None
    point: Optional[Point] = None
    score: float = 0.0                    # 通道内归一到 0..1，仅作门限，不跨通道 softmax
    state: ElementState = field(default_factory=ElementState)
    affordances: List[str] = field(default_factory=lambda: ["click"])
    source_channel: str = ""
    ref: Optional[str] = None            # 绑定 snapshot_id，失效即 STALE_REF
    snapshot_id: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)

    def center(self) -> Optional[Point]:
        if self.point is not None:
            return self.point
        if self.bbox is not None and self.bbox.is_valid():
            return self.bbox.center()
        return None

    def is_actionable(self) -> bool:
        return self.state.is_actionable()

    def clone(self, **changes: Any) -> "Candidate":
        import copy
        c = copy.deepcopy(self)
        for k, v in changes.items():
            setattr(c, k, v)
        return c


@dataclass
class Screenshot:
    data: Any = None                     # bytes / PIL Image / ndarray，由适配器决定
    width: int = 0
    height: int = 0
    screen_id: str = "default"
    taken_at: float = field(default_factory=time.time)
    layout_hash: str = ""
    scale_factor: float = 1.0
    window_origin: Point = field(default_factory=Point)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OcrBox:
    text: str
    bbox: BBox
    score: float = 1.0
    line_id: str = ""


@dataclass
class LLMResponse:
    text: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- 查询与结果

@dataclass
class GroundingQuery:
    instruction: str
    action_type: ActionType = ActionType.CLICK
    role_hint: str = ""
    text_hint: str = ""
    region: Optional[BBox] = None        # 活动区域裁剪，SoM 标注密度控制也靠它
    screen_id: str = "default"
    screen_size: Tuple[float, float] = (0.0, 0.0)
    snapshot_policy: str = "fresh"      # fresh | cache_ok
    allow_llm: Optional[bool] = None    # 单次覆盖；None 表示沿用配置
    allow_cloud: Optional[bool] = None
    max_latency_ms: Optional[int] = None
    max_llm_calls: Optional[int] = None
    app_id: str = ""
    platform: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChannelCapabilities:
    platforms: List[str] = field(default_factory=lambda: ["*"])
    actions: List[ActionType] = field(default_factory=lambda: list(ActionType))
    cost_tier: CostTier = CostTier.FREE
    needs_llm: bool = False
    needs_network: bool = False
    supports_ref: bool = False
    supports_native_action: bool = False
    version: str = "0.1.0"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "platforms": list(self.platforms),
            "actions": [a.value for a in self.actions],
            "cost_tier": self.cost_tier.value, "needs_llm": self.needs_llm,
            "needs_network": self.needs_network, "supports_ref": self.supports_ref,
            "supports_native_action": self.supports_native_action, "version": self.version,
        }


@dataclass
class ObserveResult:
    candidates: List[Candidate] = field(default_factory=list)
    latency_ms: float = 0.0
    llm_calls: int = 0
    warnings: List[str] = field(default_factory=list)
    error: Optional["GroundingError"] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifySpec:
    """执行后应观察的变化；验证信号弱时如实记录，不冒充成功。"""
    expect: Dict[str, Any] = field(default_factory=dict)
    hint: str = ""
    prefer_channel: str = ""


@dataclass
class VerifyResult:
    outcome: VerifyOutcome = VerifyOutcome.UNVERIFIED
    evidence: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    message: str = ""


@dataclass
class GroundingError:
    code: ErrorCode
    message: str
    retry: RetryDisposition = RetryDisposition.UNKNOWN
    suggestion: str = ""
    channel: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"code": self.code.value, "message": self.message,
                "disposition": {"retry": self.retry.value}, "suggestion": self.suggestion,
                "channel": self.channel}


@dataclass
class ChannelAttempt:
    channel: str
    ok: bool = False
    hit: bool = False
    reason: Optional[EscalationReason] = None
    latency_ms: float = 0.0
    candidates: int = 0
    llm_calls: int = 0
    detail: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "channel": self.channel, "ok": self.ok, "hit": self.hit,
            "reason": self.reason.value if self.reason else None,
            "latency_ms": round(self.latency_ms, 2), "candidates": self.candidates,
            "llm_calls": self.llm_calls, "detail": self.detail,
        }


@dataclass
class GroundingResult:
    status: GroundingStatus = GroundingStatus.NOT_FOUND
    kind: ResultKind = ResultKind.NONE
    candidate: Optional[Candidate] = None
    alternatives: List[Candidate] = field(default_factory=list)
    bbox: Optional[BBox] = None
    point: Optional[Point] = None
    confidence: float = 0.0
    source_channel: str = ""
    channel_version: str = ""
    verify_spec: Optional[VerifySpec] = None
    verify_hint: str = ""
    latency_ms: float = 0.0
    llm_calls: int = 0
    trace_id: str = ""
    escalation_reason: Optional[EscalationReason] = None
    error: Optional[GroundingError] = None
    warnings: List[str] = field(default_factory=list)
    channel_trace: List[ChannelAttempt] = field(default_factory=list)
    config_version: str = ""
    needs_grounding: bool = True

    @property
    def ok(self) -> bool:
        return self.status is GroundingStatus.FOUND

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value, "kind": self.kind.value,
            "ref": self.candidate.ref if self.candidate else None,
            "snapshot_id": self.candidate.snapshot_id if self.candidate else None,
            "bbox": self.bbox.as_tuple() if self.bbox else None,
            "point": self.point.as_tuple() if self.point else None,
            "confidence": round(self.confidence, 4),
            "source_channel": self.source_channel,
            "channel_version": self.channel_version,
            "alternatives": [c.id for c in self.alternatives],
            "verify_hint": self.verify_hint,
            "latency_ms": round(self.latency_ms, 2), "llm_calls": self.llm_calls,
            "trace_id": self.trace_id,
            "escalation_reason": self.escalation_reason.value if self.escalation_reason else None,
            "error": self.error.as_dict() if self.error else None,
            "warnings": list(self.warnings),
            "channel_trace": [a.as_dict() for a in self.channel_trace],
        }


@dataclass
class Action:
    op: str = "click"
    args: Dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""
    sensitive: bool = False


@dataclass
class ActionOutcome:
    success: bool = False
    native_used: bool = False
    message: str = ""
    error: Optional[ErrorCode] = None


@dataclass
class StepRecord:
    step: int
    instruction: str
    result: GroundingResult
    action_outcome: Optional[ActionOutcome] = None
    verify_result: Optional[VerifyResult] = None
    decision: str = ""
    llm_calls: int = 0


# ---------------------------------------------------------------- 异常与工具

class DependencyMissing(RuntimeError):
    """可选依赖缺失 / 权限未授予 / 端点未配置。级联会跳过该通道而不是整体崩掉。"""
    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


def gen_trace_id() -> str:
    return "gr-" + uuid.uuid4().hex[:16]


def now_ms() -> float:
    return time.time() * 1000.0
