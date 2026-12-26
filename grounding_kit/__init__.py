# -*- coding: utf-8 -*-
"""grounding-kit：可插拔的视觉 Grounding 模块。

让 GUI Agent 按当前场景自动选择感知通道，而不是每次都用最贵的多模态推理「看」屏幕。
默认级联：a11y（零 LLM）→ dom/CDP → ocr（零 LLM）→ som → coordinate → 明确失败。
"""
from .base import (
    ActionExecutor, CallableExecutor, DefaultExecutor, GroundingContext,
    InMemoryScreenSource, PerceptionChannel, ScreenSource, Verifier,
)
from .cache import LayoutCache, SnapshotStore
from .cascade import CascadingGrounding, RuleBasedVerifier
from .config import DEFAULT_CHANNEL_ORDER, EffectiveConfig, GroundingConfig, PolicyOverride
from .loop import GroundingLoop
from .policy import AppProfile, CascadePolicy
from .registry import (
    ChannelRegistry, build_chain, default_registry, register_channel, register_factory,
)
from .telemetry import Telemetry
from .adapters import (
    AdapterCapabilities, AndroidUIAutomatorAdapter, BrowserCDPAdapter,
    CallableLLMClient, CallableOcrBackend, EasyOcrBackend, LinuxATSPIAdapter,
    LLMClient, LocalSidecarClient, MacAXAdapter, NullLLMClient, OcrBackend,
    OpenAICompatibleClient, PaddleOcrBackend, PlatformAdapter,
    StaticNodesAdapter, TesseractOcrBackend, WindowsUIAAdapter, auto_adapter,
)
from .types import (
    Action, ActionOutcome, ActionType, BBox, Candidate, ChannelAttempt,
    ChannelCapabilities, CoordinateSpace, CostTier, DependencyMissing,
    ElementNode, ElementState, ErrorCode, EscalationReason, GroundingError,
    GroundingQuery, GroundingResult, GroundingStatus, LLMResponse, ObserveResult,
    OcrBox, Point, ResultKind, RetryDisposition, Screenshot, StepRecord,
    VerifyOutcome, VerifyResult, VerifySpec,
)

__version__ = "0.1.0"

__all__ = [
    "CascadingGrounding", "GroundingLoop", "RuleBasedVerifier", "GroundingContext",
    "GroundingConfig", "EffectiveConfig", "PolicyOverride", "DEFAULT_CHANNEL_ORDER",
    "CascadePolicy", "AppProfile", "Telemetry", "SnapshotStore", "LayoutCache",
    "ChannelRegistry", "register_channel", "register_factory", "default_registry",
    "build_chain", "PerceptionChannel", "ScreenSource", "InMemoryScreenSource",
    "ActionExecutor", "DefaultExecutor", "CallableExecutor", "Verifier",
    "GroundingQuery", "GroundingResult", "GroundingStatus", "GroundingError",
    "ResultKind", "ErrorCode", "EscalationReason", "RetryDisposition",
    "ActionType", "CostTier", "VerifyOutcome", "VerifyResult", "VerifySpec",
    "Action", "ActionOutcome", "StepRecord", "ObserveResult", "ChannelAttempt",
    "ChannelCapabilities", "CoordinateSpace", "Candidate", "ElementNode",
    "ElementState", "BBox", "Point", "Screenshot", "OcrBox", "LLMResponse",
    "DependencyMissing",
    "PlatformAdapter", "AdapterCapabilities", "StaticNodesAdapter",
    "WindowsUIAAdapter", "MacAXAdapter", "LinuxATSPIAdapter",
    "AndroidUIAutomatorAdapter", "BrowserCDPAdapter", "auto_adapter",
    "OcrBackend", "CallableOcrBackend", "TesseractOcrBackend",
    "PaddleOcrBackend", "EasyOcrBackend",
    "LLMClient", "OpenAICompatibleClient", "LocalSidecarClient",
    "CallableLLMClient", "NullLLMClient",
]
