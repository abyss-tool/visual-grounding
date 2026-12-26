# -*- coding: utf-8 -*-
"""通用工具：角色归一、文本匹配、几何、哈希、JSON 安全解析、日志脱敏。"""
from __future__ import annotations

import hashlib
import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional

from .types import BBox, Candidate, ElementNode, Point

# 各平台原始角色 → 统一 taxonomy
ROLE_MAP: Dict[str, str] = {
    # Windows UIA
    "button": "button", "edit": "textfield", "checkbox": "checkbox",
    "radiobutton": "radio", "hyperlink": "link", "menuitem": "menuitem",
    "combobox": "combobox", "slider": "slider", "tabitem": "tab",
    "listitem": "item", "text": "text", "image": "image",
    "pane": "pane", "window": "window", "document": "document",
    "custom": "unknown", "group": "group",
    # macOS AX
    "axbutton": "button", "axtextfield": "textfield", "axtextarea": "textfield",
    "axcheckbox": "checkbox", "axstatictext": "text", "axlink": "link",
    "axmenuitem": "menuitem", "axgroup": "group", "aximage": "image",
    "axwindow": "window", "axwebarea": "webarea", "axscrollarea": "scrollarea",
    # Linux AT-SPI
    "push button": "button", "entry": "textfield", "check box": "checkbox",
    "radio button": "radio", "menu item": "menuitem", "page tab": "tab",
    "combo box": "combobox", "label": "text", "section": "group",
    # Android uiautomator
    "android.widget.button": "button", "android.widget.edittext": "textfield",
    "android.widget.textview": "text", "android.widget.checkbox": "checkbox",
    "android.widget.imagebutton": "imagebutton", "android.widget.imageview": "image",
    "android.widget.linearlayout": "group", "android.widget.framelayout": "group",
    # ARIA / CDP
    "textbox": "textfield", "listbox": "list", "option": "option",
    "menuitemcheckbox": "checkbox", "switch": "switch", "canvas": "canvas",
    "generic": "unknown", "heading": "heading", "dialog": "dialog",
}

INTERACTIVE_ROLES = {
    "button", "textfield", "checkbox", "radio", "link", "menuitem", "combobox",
    "slider", "tab", "option", "switch", "imagebutton", "list", "listitem",
}


def normalize_role(raw: str) -> str:
    if not raw:
        return "unknown"
    key = str(raw).strip().lower()
    if key in ROLE_MAP:
        return ROLE_MAP[key]
    if key.startswith("ax"):
        return ROLE_MAP.get(key, "unknown")
    return key


def text_similarity(a: str, b: str) -> float:
    """0..1：子串命中优先，其次 token 覆盖率，再退到编辑距离相似度。"""
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    if not a or not b:
        return 0.0
    if a == b or b == a:
        return 1.0
    if a in b or b in a:
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        return 0.85 + 0.15 * (len(shorter) / max(1, len(longer)))
    ta, tb = set(re.findall(r"[\w\u4e00-\u9fff]+", a)), set(re.findall(r"[\w\u4e00-\u9fff]+", b))
    if ta and tb:
        jaccard = len(ta & tb) / len(ta | tb)
        if jaccard > 0:
            return 0.5 + 0.4 * jaccard
    return SequenceMatcher(None, a, b).ratio() * 0.6


def exact_match_score(query_text: str, label: str) -> float:
    """精确 1.0 / 包含 0.8 / 模糊 0.6 档位；低于阈值会被级联拒绝。"""
    sim = text_similarity(query_text, label)
    if sim >= 0.99:
        return 1.0
    ql, ll = (query_text or "").lower(), (label or "").lower()
    if ql and ll and (ql in ll or ll in ql):
        return 0.8
    if sim >= 0.6:
        return 0.6
    return sim


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def point_in(p: Point, b: Optional[BBox]) -> bool:
    return bool(b and b.contains(p))


def dedupe_candidates(candidates: Iterable[Candidate]) -> List[Candidate]:
    """跨源合并：同位置同标签只留一个（Tactile：只有支持同一目标假设才合并）。"""
    out: List[Candidate] = []
    for c in candidates:
        dup = False
        for o in out:
            same_place = (c.bbox and o.bbox and c.bbox.iou(o.bbox) > 0.7)
            same_text = text_similarity(c.label or c.text, o.label or o.text) > 0.9
            if same_place and same_text:
                # 保留证据更丰富者，并把来源写进 provenance
                o.provenance.setdefault("merged_from", []).append(c.source_channel)
                dup = True
                break
        if not dup:
            out.append(c)
    return out


def layout_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8", errors="ignore"))
        h.update(b"\x1f")
    return h.hexdigest()[:16]


def nodes_hash(nodes: List[ElementNode]) -> str:
    sig = [(n.id, n.role, n.name, n.state.as_dict(),
            n.bbox.as_tuple() if n.bbox else None) for n in nodes]
    return layout_hash(sig)


def short_hash(text: str) -> str:
    """遥测脱敏：应用标识只存短哈希，不记录元素文本与截图。"""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:10]


def safe_json(text: str) -> Optional[Any]:
    """模型输出 schema 校验的第一步：尽力提取 JSON，失败返回 None。"""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.M).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}|\[[\s\S]*\]", cleaned)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def parse_mark_id(text: str, max_id: int) -> Optional[int]:
    """解析 SoM / UI-TARS 风格的数字输出；非数字、越界一律判无效。"""
    data = safe_json(text)
    if isinstance(data, dict):
        for key in ("mark_id", "id", "index", "point", "answer"):
            if key in data:
                v = data[key]
                if isinstance(v, (int, float)):
                    return int(v) if 1 <= int(v) <= max_id else None
                if isinstance(v, str):
                    text = v
                    break
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(text))
    for n in nums:
        v = int(float(n))
        if 1 <= v <= max_id:
            return v
    return None


def parse_point_1000(text: str) -> Optional[Point]:
    """解析 UI-TARS 风格 0..1000 归一化坐标，越界直接判 LOW_CONFIDENCE。"""
    data = safe_json(text)
    if isinstance(data, dict):
        for key in ("point", "coordinate", "position"):
            if key in data and isinstance(data[key], (list, tuple)) and len(data[key]) >= 2:
                vals = data[key][:2]
                try:
                    return _valid_1000(float(vals[0]), float(vals[1]))
                except Exception:
                    return None
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(text or ""))
    if len(nums) >= 2:
        try:
            return _valid_1000(float(nums[0]), float(nums[1]))
        except Exception:
            return None
    return None


def _valid_1000(x: float, y: float) -> Optional[Point]:
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return Point(x=x, y=y)


def sanitize(event: Dict[str, Any], allow_text: bool = False) -> Dict[str, Any]:
    """遥测事件脱敏：禁止写入元素文本、截图、指令原文。"""
    blocked = {"instruction", "text", "label", "screenshot", "image", "raw_image",
               "name", "value", "prompt"}
    out = {}
    for k, v in event.items():
        if k in blocked and not allow_text:
            continue
        if isinstance(v, (str, int, float, bool, type(None))):
            out[k] = v
        elif isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if isinstance(vv, (str, int, float, bool, type(None)))}
        elif isinstance(v, (list, tuple)):
            out[k] = [x for x in v if isinstance(x, (str, int, float, bool, type(None)))][:20]
    return out


def ordinal_hint(instruction: str) -> Optional[str]:
    """空间消歧提示：第一个 / 最后一个 / 最左 / 最右 / 最上 / 最下。"""
    s = instruction or ""
    table = [
        (("第一个", "首个", "first", "最左", "leftmost", "最上", "topmost"), "first"),
        (("最后一个", "最后一个", "last", "最右", "rightmost", "最下", "bottommost"), "last"),
    ]
    for keys, val in table:
        if any(k in s for k in keys):
            return val
    return None


def spatial_rank(candidates: List[Candidate], hint: str) -> List[Candidate]:
    if hint == "first":
        return sorted(candidates, key=lambda c: (c.center().y if c.center() else 0,
                                                 c.center().x if c.center() else 0))
    if hint == "last":
        return sorted(candidates, key=lambda c: (-(c.center().y if c.center() else 0),
                                                 -(c.center().x if c.center() else 0)))
    return candidates
