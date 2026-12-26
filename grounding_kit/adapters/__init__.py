# -*- coding: utf-8 -*-
"""可替换适配器：平台无障碍树、OCR 引擎、模型客户端。"""
from .platform import (
    AdapterCapabilities, AndroidUIAutomatorAdapter, BrowserCDPAdapter,
    LinuxATSPIAdapter, MacAXAdapter, PlatformAdapter, StaticNodesAdapter,
    WindowsUIAAdapter, auto_adapter,
)
from .ocr_backend import (
    CallableOcrBackend, EasyOcrBackend, OcrBackend, PaddleOcrBackend,
    TesseractOcrBackend,
)
from .llm_client import (
    CallableLLMClient, LLMClient, LocalSidecarClient, NullLLMClient,
    OpenAICompatibleClient,
)

__all__ = [
    "AdapterCapabilities", "PlatformAdapter", "StaticNodesAdapter",
    "WindowsUIAAdapter", "MacAXAdapter", "LinuxATSPIAdapter",
    "AndroidUIAutomatorAdapter", "BrowserCDPAdapter", "auto_adapter",
    "OcrBackend", "CallableOcrBackend", "TesseractOcrBackend",
    "PaddleOcrBackend", "EasyOcrBackend",
    "LLMClient", "OpenAICompatibleClient", "LocalSidecarClient",
    "CallableLLMClient", "NullLLMClient",
]
