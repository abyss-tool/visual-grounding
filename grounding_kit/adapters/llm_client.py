# -*- coding: utf-8 -*-
"""模型客户端适配层：核心零第三方依赖（urllib 即可），支持本地 sidecar 与云端。

重模型建议放在独立进程 / sidecar，主进程只持 HTTP 客户端与超时熔断；
适配器不共享全局状态，每次调用独立构造消息（Agent-S 每次清空历史的同款约束）。
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from ..types import LLMResponse, now_ms


def _image_data_url(image: Any) -> Optional[str]:
    """把 bytes / PIL Image 编码成 data URL；无法编码则跳过该图。"""
    if image is None:
        return None
    if isinstance(image, (bytes, bytearray)):
        return "data:image/png;base64," + base64.b64encode(bytes(image)).decode("ascii")
    if hasattr(image, "save"):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return None


class LLMClient(ABC):
    name = "base"
    model = ""

    @abstractmethod
    def available(self) -> Tuple[bool, str]: ...

    @abstractmethod
    def complete(self, prompt: str, images: Optional[List[Any]] = None,
                 expect_json: bool = False,
                 timeout_ms: Optional[int] = None) -> LLMResponse: ...


class OpenAICompatibleClient(LLMClient):
    """OpenAI 兼容 /chat/completions：本地 vLLM、Ollama、LM Studio、sidecar 或云端均可。"""
    name = "openai_compatible"

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model: str = "qwen2.5-vl-7b", timeout_ms: int = 4000,
                 temperature: float = 0.0, extra_headers: Optional[Dict[str, str]] = None,
                 supports_json_format: bool = True):
        self.base_url = (base_url or os.environ.get("GROUNDING_LLM_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.environ.get("GROUNDING_LLM_API_KEY") or ""
        self.model = model or os.environ.get("GROUNDING_LLM_MODEL") or "qwen2.5-vl-7b"
        self.timeout_ms = timeout_ms
        self.temperature = temperature
        self.extra_headers = dict(extra_headers or {})
        self.supports_json_format = supports_json_format

    def available(self) -> Tuple[bool, str]:
        if not self.base_url:
            return False, "未配置 GROUNDING_LLM_BASE_URL（本地 sidecar 或云端端点）"
        return True, ""

    def complete(self, prompt: str, images: Optional[List[Any]] = None,
                 expect_json: bool = False,
                 timeout_ms: Optional[int] = None) -> LLMResponse:
        ok, why = self.available()
        if not ok:
            raise RuntimeError(why)
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in (images or []):
            url = _image_data_url(img)
            if url:
                content.append({"type": "image_url", "image_url": {"url": url}})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        headers.update(self.extra_headers)
        url = self.base_url + "/chat/completions"
        timeout = (timeout_ms or self.timeout_ms) / 1000.0
        t0 = now_ms()

        def post(with_format: bool) -> Dict[str, Any]:
            body = dict(payload)
            if expect_json and with_format and self.supports_json_format:
                body["response_format"] = {"type": "json_object"}
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = post(True)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 415) and expect_json and self.supports_json_format:
                data = post(False)     # 部分本地 sidecar 不支持 response_format
            else:
                raise
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "") or ""
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text if isinstance(text, str) else json.dumps(text, ensure_ascii=False),
            model=data.get("model", self.model),
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_ms=now_ms() - t0,
            raw={"id": data.get("id", "")},
        )


class LocalSidecarClient(OpenAICompatibleClient):
    """本地小模型 sidecar（Ghost OS 的 ShowUI-2B 即此形态）。"""
    name = "local_sidecar"

    def __init__(self, base_url: str = "http://127.0.0.1:9876/v1",
                 model: str = "ShowUI-2B", **kwargs: Any):
        kwargs.setdefault("timeout_ms", 5000)
        super().__init__(base_url=base_url, model=model, **kwargs)


class CallableLLMClient(LLMClient):
    """注入式客户端：fn(prompt, images, expect_json, timeout_ms) -> str | dict | LLMResponse。"""
    name = "callable"

    def __init__(self, fn: Any, model: str = "injected", enabled: bool = True):
        self._fn = fn
        self.model = model
        self._enabled = enabled

    def available(self) -> Tuple[bool, str]:
        return (True, "") if self._enabled else (False, "CallableLLMClient 被禁用")

    def complete(self, prompt: str, images: Optional[List[Any]] = None,
                 expect_json: bool = False,
                 timeout_ms: Optional[int] = None) -> LLMResponse:
        t0 = now_ms()
        result = self._fn(prompt, images or [], expect_json, timeout_ms)
        if isinstance(result, LLMResponse):
            return result
        if isinstance(result, dict):
            text = json.dumps(result, ensure_ascii=False)
        else:
            text = str(result)
        return LLMResponse(text=text, model=self.model, latency_ms=now_ms() - t0)


class NullLLMClient(LLMClient):
    """allow_llm=false 时注入；声明不可用，级联自动裁剪模型通道。"""
    name = "null"

    def available(self) -> Tuple[bool, str]:
        return False, "纯确定性模式：模型通道已禁用"

    def complete(self, prompt: str, images: Optional[List[Any]] = None,
                 expect_json: bool = False,
                 timeout_ms: Optional[int] = None) -> LLMResponse:
        raise RuntimeError("NullLLMClient 不可调用")
