# -*- coding: utf-8 -*-
"""OCR 后端适配层：PaddleOCR / Tesseract / EasyOCR 可热替换，均惰性导入。

输出统一为 OcrBox(text, bbox, score, line_id)；缺依赖时 available() 返回 False，
级联把 OcrChannel 标为 CHANNEL_UNAVAILABLE 并继续下一级，不会整体崩掉。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, List, Optional, Tuple

from ..types import BBox, OcrBox, Screenshot


def _pil_image(shot: Screenshot) -> Any:
    from PIL import Image
    import io
    if isinstance(shot.data, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(shot.data))).convert("RGB")
    if hasattr(shot.data, "convert"):
        return shot.data.convert("RGB")
    raise ValueError("截图数据既不是 PNG bytes 也不是 PIL Image")


def _crop(shot: Screenshot, region: Optional[BBox]) -> Tuple[Any, float, float]:
    img = _pil_image(shot)
    if region is None:
        return img, 0.0, 0.0
    box = (int(region.x), int(region.y), int(region.x + region.w), int(region.y + region.h))
    return img.crop(box), float(region.x), float(region.y)


class OcrBackend(ABC):
    name = "base"

    @abstractmethod
    def available(self) -> Tuple[bool, str]: ...

    @abstractmethod
    def detect(self, shot: Screenshot, region: Optional[BBox] = None) -> List[OcrBox]: ...


class CallableOcrBackend(OcrBackend):
    """注入式后端：fn(shot, region) -> List[OcrBox]，用于测试与自定义引擎。"""
    name = "callable"

    def __init__(self, fn: Callable[[Screenshot, Optional[BBox]], List[OcrBox]],
                 enabled: bool = True):
        self._fn = fn
        self._enabled = enabled

    def available(self) -> Tuple[bool, str]:
        return (True, "") if self._enabled else (False, "CallableOcrBackend 被禁用")

    def detect(self, shot: Screenshot, region: Optional[BBox] = None) -> List[OcrBox]:
        return list(self._fn(shot, region) or [])


class TesseractOcrBackend(OcrBackend):
    """pytesseract 词级框（Agent-S / OSWorldACI 同款思路）。"""
    name = "tesseract"

    def __init__(self, lang: str = "chi_sim+eng"):
        self.lang = lang

    def available(self) -> Tuple[bool, str]:
        try:
            import pytesseract  # noqa: F401
            from PIL import Image  # noqa: F401
            return True, ""
        except Exception as exc:
            return False, "需要 pip install pytesseract pillow 及 tesseract 二进制（%s）" % exc

    def detect(self, shot: Screenshot, region: Optional[BBox] = None) -> List[OcrBox]:
        import pytesseract
        img, ox, oy = _crop(shot, region)
        data = pytesseract.image_to_data(img, lang=self.lang,
                                         output_type=pytesseract.Output.DICT)
        out: List[OcrBox] = []
        n = len(data.get("text", []))
        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i]) / 100.0
            except Exception:
                conf = 0.0
            if conf <= 0:
                continue
            bbox = BBox(float(data["left"][i]) + ox, float(data["top"][i]) + oy,
                        float(data["width"][i]), float(data["height"][i]))
            line_id = "%s-%s-%s" % (data["block_num"][i], data["par_num"][i],
                                    data["line_num"][i])
            out.append(OcrBox(text=text, bbox=bbox, score=conf, line_id=line_id))
        return out


class PaddleOcrBackend(OcrBackend):
    """PaddleOCR：中文与密集文本表现好，需本地推理。"""
    name = "paddleocr"

    def __init__(self, lang: str = "ch", use_angle_cls: bool = True):
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._engine: Any = None

    def _load(self) -> Any:
        if self._engine is None:
            from paddleocr import PaddleOCR
            self._engine = PaddleOCR(use_angle_cls=self.use_angle_cls, lang=self.lang)
        return self._engine

    def available(self) -> Tuple[bool, str]:
        try:
            self._load()
            return True, ""
        except Exception as exc:
            return False, "需要 pip install paddleocr paddlepaddle（%s）" % exc

    def detect(self, shot: Screenshot, region: Optional[BBox] = None) -> List[OcrBox]:
        import numpy as np
        img, ox, oy = _crop(shot, region)
        result = self._load().ocr(np.array(img))
        items = result[0] if result and isinstance(result, list) else []
        out: List[OcrBox] = []
        for i, item in enumerate(items or []):
            try:
                poly, (text, score) = item[0], item[1]
                xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                bbox = BBox(min(xs) + ox, min(ys) + oy, max(xs) - min(xs), max(ys) - min(ys))
                out.append(OcrBox(text=str(text), bbox=bbox, score=float(score),
                                  line_id="paddle-%d" % i))
            except Exception:
                continue
        return out


class EasyOcrBackend(OcrBackend):
    name = "easyocr"

    def __init__(self, languages: Optional[List[str]] = None, gpu: bool = False):
        self.languages = languages or ["ch_sim", "en"]
        self.gpu = gpu
        self._reader: Any = None

    def _load(self) -> Any:
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
        return self._reader

    def available(self) -> Tuple[bool, str]:
        try:
            self._load()
            return True, ""
        except Exception as exc:
            return False, "需要 pip install easyocr（%s）" % exc

    def detect(self, shot: Screenshot, region: Optional[BBox] = None) -> List[OcrBox]:
        import numpy as np
        img, ox, oy = _crop(shot, region)
        out: List[OcrBox] = []
        for i, (poly, text, score) in enumerate(self._load().readtext(np.array(img))):
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            out.append(OcrBox(
                text=str(text), score=float(score),
                bbox=BBox(min(xs) + ox, min(ys) + oy, max(xs) - min(xs), max(ys) - min(ys)),
                line_id="easy-%d" % i))
        return out
